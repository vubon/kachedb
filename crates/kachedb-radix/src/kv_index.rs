//! Full-key `(engine_scheme, tokens)` RCU Radix Index for Tier 2 / Tier 3 KV-Cache manifests (§3.2, §3.3).
//!
//! Fixes legacy `chunk[0]` collisions, destructive variable-chunk re-parenting, and internal-gap
//! traversal by:
//! - Indexing child edges in an `AHashMap<KvEdgeKey, Arc<KvRadixNode<M>>>` keyed on the exact
//!   `(engine_scheme, tokens)` tuple (preserving divergent siblings that share `tokens[0]` AND
//!   variable-length sibling chunks `[0..8]` vs `[0..16]` without invalidating parent-digest chains).
//! - Supporting $O(1)$ parent-pointer insertion (`upsert_child` / `upsert_child_with_guard` under
//!   Lock Level 1 `writer_lock` — zero $O(D^2)$ path copies even at `128K` tokens / `8,192` blocks!).
//! - Cloning the scope root before traversal so readers can walk shared nodes without holding
//!   the scope map lock or copying the tree.
//! - Stopping prefix lookups immediately at the first missing, `Empty`, or non-ready node,
//!   allowing `KVCOMMIT` to repopulate an `Empty` manifest in place, and pruning empty leaves
//!   bottom-up to reclaim radix metadata budget (`kv-metadata-max-mb`).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};

use ahash::AHashMap;
use parking_lot::{Mutex, MutexGuard, RwLock};
use smallvec::SmallVec;

use crate::node::{TOKENS_PER_BLOCK, TokenBlock};

/// Canonical edge key `(engine_scheme, tokens)` preventing divergent sibling drops (§3.2).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct KvEdgeKey {
    pub engine_scheme: u8,
    pub tokens: TokenBlock,
}

impl KvEdgeKey {
    #[inline]
    pub fn new(engine_scheme: u8, tokens: &[u32]) -> Self {
        Self {
            engine_scheme,
            tokens: TokenBlock::from_slice(tokens),
        }
    }

    #[inline]
    pub fn empty() -> Self {
        Self {
            engine_scheme: 0,
            tokens: TokenBlock::new(),
        }
    }
}

/// Exclusive Lock Level 1 writer guard for [`KvRadixIndex`] (`§3.3`).
pub struct KvRadixWriteGuard<'a> {
    _guard: MutexGuard<'a, ()>,
}

struct KvRadixChildren<M> {
    edges: AHashMap<KvEdgeKey, Arc<KvRadixNode<M>>>,
    // Counts by edge length, kept in order. Fixed-width trees use the inline entry.
    lengths: SmallVec<[(usize, usize); 1]>,
}

impl<M> Default for KvRadixChildren<M> {
    fn default() -> Self {
        Self {
            edges: AHashMap::new(),
            lengths: SmallVec::new(),
        }
    }
}

impl<M> KvRadixChildren<M> {
    fn insert(&mut self, key: KvEdgeKey, node: Arc<KvRadixNode<M>>) {
        let len = key.tokens.len();
        match self.lengths.binary_search_by_key(&len, |(len, _)| *len) {
            Ok(index) => self.lengths[index].1 += 1,
            Err(index) => self.lengths.insert(index, (len, 1)),
        }
        self.edges.insert(key, node);
    }

    fn remove(&mut self, key: &KvEdgeKey) -> Option<Arc<KvRadixNode<M>>> {
        let index = self
            .lengths
            .binary_search_by_key(&key.tokens.len(), |(len, _)| *len)
            .ok()?;
        // Leave both indexes intact if the length entry is missing or invalid.
        let remaining = self.lengths[index].1.checked_sub(1)?;
        let removed = self.edges.remove(key)?;
        self.lengths[index].1 = remaining;
        if remaining == 0 {
            self.lengths.remove(index);
            if self.lengths.len() <= self.lengths.capacity() / 4 {
                self.lengths.shrink_to_fit();
            }
        }
        Some(removed)
    }
}

/// One topology node in a scoped KV-cache radix tree.
pub struct KvRadixNode<M> {
    scope_key: Option<[u8; 32]>,
    pub engine_scheme: u8,
    pub edge_key: KvEdgeKey,
    pub parent: Weak<KvRadixNode<M>>,
    pub tokens: RwLock<TokenBlock>,
    pub logical_key_digest: RwLock<Option<[u8; 32]>>,
    pub manifest: RwLock<Option<M>>,
    children: RwLock<KvRadixChildren<M>>,
}

impl<M: std::fmt::Debug> std::fmt::Debug for KvRadixNode<M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KvRadixNode")
            .field("engine_scheme", &self.engine_scheme)
            .field("tokens", &*self.tokens.read())
            .field("logical_key_digest", &*self.logical_key_digest.read())
            .field("child_count", &self.children.read().edges.len())
            .finish()
    }
}

impl<M> KvRadixNode<M> {
    pub fn root() -> Arc<Self> {
        Self::new_root(None)
    }

    fn new_root(scope_key: Option<[u8; 32]>) -> Arc<Self> {
        Arc::new(Self {
            scope_key,
            engine_scheme: 0,
            edge_key: KvEdgeKey::empty(),
            parent: Weak::new(),
            tokens: RwLock::new(TokenBlock::new()),
            logical_key_digest: RwLock::new(None),
            manifest: RwLock::new(None),
            children: RwLock::default(),
        })
    }

    pub fn new_child(
        parent: &Arc<Self>,
        edge_key: KvEdgeKey,
        digest: Option<[u8; 32]>,
        manifest: Option<M>,
    ) -> Arc<Self> {
        let tokens = edge_key.tokens.clone();
        let engine_scheme = edge_key.engine_scheme;
        Arc::new(Self {
            scope_key: None,
            engine_scheme,
            edge_key,
            parent: Arc::downgrade(parent),
            tokens: RwLock::new(tokens),
            logical_key_digest: RwLock::new(digest),
            manifest: RwLock::new(manifest),
            children: RwLock::default(),
        })
    }

    #[inline]
    pub fn has_children(&self) -> bool {
        !self.children.read().edges.is_empty()
    }
}

/// Result of a contiguous ready-prefix lookup in [`KvRadixIndex`].
#[derive(Debug, Clone)]
pub struct KvRadixPrefixMatch<M> {
    pub matched_tokens: usize,
    pub digests: Vec<[u8; 32]>,
    pub manifests: Vec<M>,
}

/// Radix index partitioned by model/config/rank `scope_key` (`[u8; 32]`).
///
/// Lock Level 1 (`writer_lock`) serializes structural topology mutations, while readers load
/// and release the scope map before traversing child `Arc<KvRadixNode<M>>` edges.
pub struct KvRadixIndex<M> {
    writer_lock: Mutex<()>,
    scopes: RwLock<AHashMap<[u8; 32], Arc<KvRadixNode<M>>>>,
    topology_nodes: AtomicUsize,
    topology_bytes: AtomicU64,
}

impl<M: Clone + Send + Sync + 'static> Default for KvRadixIndex<M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M: Clone + Send + Sync + 'static> KvRadixIndex<M> {
    /// Creates an empty [`KvRadixIndex`].
    pub fn new() -> Self {
        Self {
            writer_lock: Mutex::new(()),
            scopes: RwLock::new(AHashMap::new()),
            topology_nodes: AtomicUsize::new(0),
            topology_bytes: AtomicU64::new(0),
        }
    }

    /// Acquires Lock Level 1 (`writer_lock`) so callers (`KVCOMMIT`) can serialize radix topology
    /// insertion strictly before Lock Level 2 (`ManifestShard`, §3.3).
    #[inline]
    pub fn lock_writer(&self) -> KvRadixWriteGuard<'_> {
        KvRadixWriteGuard {
            _guard: self.writer_lock.lock(),
        }
    }

    /// Returns total allocated topology nodes across all scopes (excluding virtual roots).
    #[inline]
    pub fn topology_node_count(&self) -> usize {
        self.topology_nodes.load(Ordering::Relaxed)
    }

    /// Returns total estimated byte footprint of live topology nodes across all scopes.
    #[inline]
    pub fn topology_bytes(&self) -> u64 {
        self.topology_bytes.load(Ordering::Relaxed)
    }

    /// Estimates memory footprint of a newly inserted topology node (`KVCOMMIT` metadata budget).
    #[inline]
    pub const fn bytes_per_topology_node(token_len: usize) -> usize {
        bytes_per_topology_node::<M>(token_len)
    }

    pub const fn bytes_per_scope_root() -> usize {
        std::mem::size_of::<KvRadixNode<M>>()
            + std::mem::size_of::<[u8; 32]>()
            + std::mem::size_of::<Arc<KvRadixNode<M>>>()
            + 32
    }

    /// Returns the incremental topology cost while the caller excludes other writers.
    pub fn child_insertion_bytes(
        &self,
        _guard: &KvRadixWriteGuard<'_>,
        scope_key: [u8; 32],
        parent: Option<&Arc<KvRadixNode<M>>>,
        engine_scheme: u8,
        tokens: &[u32],
    ) -> usize {
        let parent = parent
            .cloned()
            .or_else(|| self.scopes.read().get(&scope_key).cloned());
        let root_bytes = if parent.is_none() {
            Self::bytes_per_scope_root()
        } else {
            0
        };
        let needs_edge = !tokens.is_empty()
            && parent.is_none_or(|parent| {
                !parent
                    .children
                    .read()
                    .edges
                    .contains_key(&KvEdgeKey::new(engine_scheme, tokens))
            });
        root_bytes
            + if needs_edge {
                Self::bytes_per_topology_node(tokens.len())
            } else {
                0
            }
    }

    fn get_or_create_scope_root_locked(&self, scope_key: [u8; 32]) -> (Arc<KvRadixNode<M>>, usize) {
        let mut scopes = self.scopes.write();
        if let Some(root) = scopes.get(&scope_key) {
            return (Arc::clone(root), 0);
        }
        let root = KvRadixNode::new_root(Some(scope_key));
        scopes.insert(scope_key, Arc::clone(&root));
        (root, Self::bytes_per_scope_root())
    }

    /// $O(1)$ child insertion / `Empty` repopulation using a caller-held Lock Level 1 guard (`§3.3`).
    ///
    /// Returns `(target_node, added_nodes, added_metadata_bytes)`.
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_child_with_guard(
        &self,
        _guard: &KvRadixWriteGuard<'_>,
        scope_key: [u8; 32],
        parent: Option<&Arc<KvRadixNode<M>>>,
        engine_scheme: u8,
        tokens: &[u32],
        digest: [u8; 32],
        manifest: M,
    ) -> (Arc<KvRadixNode<M>>, usize, usize) {
        let (base_node, mut added_bytes) = match parent {
            Some(p) => (Arc::clone(p), 0),
            None => self.get_or_create_scope_root_locked(scope_key),
        };
        let mut added_nodes = 0usize;
        let target = upsert_exact_edge(
            &base_node,
            engine_scheme,
            tokens,
            Some(digest),
            &mut added_nodes,
            &mut added_bytes,
        );
        *target.logical_key_digest.write() = Some(digest);
        *target.manifest.write() = Some(manifest);
        if added_nodes > 0 {
            self.topology_nodes
                .fetch_add(added_nodes, Ordering::Relaxed);
        }
        if added_bytes > 0 {
            self.topology_bytes
                .fetch_add(added_bytes as u64, Ordering::Relaxed);
        }
        (target, added_nodes, added_bytes)
    }

    /// $O(1)$ child insertion / `Empty` repopulation directly beneath `parent` (`None` = scope root).
    pub fn upsert_child(
        &self,
        scope_key: [u8; 32],
        parent: Option<&Arc<KvRadixNode<M>>>,
        engine_scheme: u8,
        tokens: &[u32],
        digest: [u8; 32],
        manifest: M,
    ) -> (Arc<KvRadixNode<M>>, usize, usize) {
        let guard = self.lock_writer();
        self.upsert_child_with_guard(
            &guard,
            scope_key,
            parent,
            engine_scheme,
            tokens,
            digest,
            manifest,
        )
    }

    /// Upserts a chain of token chunks `steps = &[(chunk_tokens, chunk_digest), ...]` under
    /// `scope_key`, setting `leaf_manifest` on the final step (and repopulating any `Empty` node
    /// in place without destructively splitting sibling chunk edges).
    pub fn upsert_chain(
        &self,
        scope_key: [u8; 32],
        engine_scheme: u8,
        steps: &[(&[u32], [u8; 32])],
        leaf_manifest: M,
    ) -> (usize, usize) {
        if steps.is_empty() {
            return (0, 0);
        }
        let _guard = self.lock_writer();
        let (mut cur, mut added_bytes) = self.get_or_create_scope_root_locked(scope_key);
        let mut added_nodes = 0usize;

        for (idx, &(step_tokens, step_digest)) in steps.iter().enumerate() {
            let is_leaf = idx + 1 == steps.len();
            cur = upsert_exact_edge(
                &cur,
                engine_scheme,
                step_tokens,
                Some(step_digest),
                &mut added_nodes,
                &mut added_bytes,
            );
            if is_leaf {
                *cur.logical_key_digest.write() = Some(step_digest);
                *cur.manifest.write() = Some(leaf_manifest.clone());
            } else if cur.logical_key_digest.read().is_none() {
                *cur.logical_key_digest.write() = Some(step_digest);
            }
        }
        if added_nodes > 0 {
            self.topology_nodes
                .fetch_add(added_nodes, Ordering::Relaxed);
        }
        if added_bytes > 0 {
            self.topology_bytes
                .fetch_add(added_bytes as u64, Ordering::Relaxed);
        }
        (added_nodes, added_bytes)
    }

    /// Clears `node`'s manifest to `None` (`Empty` topology node) if its current `logical_key_digest`
    /// matches `expected_digest`, preserving all child edges and descendant manifests (§3.2, §3.4).
    pub fn clear_node_manifest_if_digest(
        &self,
        node: &Arc<KvRadixNode<M>>,
        expected_digest: [u8; 32],
    ) -> bool {
        if *node.logical_key_digest.read() == Some(expected_digest) {
            *node.manifest.write() = None;
            true
        } else {
            false
        }
    }

    /// Clears `node`'s manifest (when matching `expected_digest`) AND prunes any resulting empty
    /// leaf chain bottom-up under Lock Level 1, returning the reclaimed topology byte count (`§3.3`).
    pub fn clear_and_prune_node(
        &self,
        node: &Arc<KvRadixNode<M>>,
        expected_digest: [u8; 32],
    ) -> u64 {
        let guard = self.lock_writer();
        let matches = *node.logical_key_digest.read() == Some(expected_digest);
        self.clear_and_prune_node_with_guard(&guard, node, |_| matches)
    }

    /// Clears only the manifest selected by the caller while holding the radix writer lock.
    pub fn clear_and_prune_node_with_guard(
        &self,
        guard: &KvRadixWriteGuard<'_>,
        node: &Arc<KvRadixNode<M>>,
        matches: impl FnOnce(&M) -> bool,
    ) -> u64 {
        self.clear_manifest_with_guard(guard, node, matches);
        self.prune_empty_chain_locked(Arc::clone(node), usize::MAX)
            .0
    }

    /// Clears the selected manifest and leaves topology pruning to the caller.
    pub fn clear_manifest_with_guard(
        &self,
        _guard: &KvRadixWriteGuard<'_>,
        node: &Arc<KvRadixNode<M>>,
        matches: impl FnOnce(&M) -> bool,
    ) {
        let mut manifest = node.manifest.write();
        if manifest.as_ref().is_some_and(matches) {
            *manifest = None;
        }
    }

    /// Prunes a bounded part of an empty path and returns the next ancestor, if any.
    pub fn prune_retired_path(
        &self,
        node: Arc<KvRadixNode<M>>,
        limit: usize,
    ) -> (u64, Option<Arc<KvRadixNode<M>>>) {
        let _guard = self.lock_writer();
        self.prune_empty_chain_locked(node, limit)
    }

    fn prune_empty_chain_locked(
        &self,
        mut cur: Arc<KvRadixNode<M>>,
        limit: usize,
    ) -> (u64, Option<Arc<KvRadixNode<M>>>) {
        let mut freed_bytes = 0u64;
        let mut freed_nodes = 0usize;

        while freed_nodes < limit && !cur.edge_key.tokens.is_empty() {
            if cur.manifest.read().is_some() || cur.has_children() {
                break;
            }
            let Some(parent) = cur.parent.upgrade() else {
                break;
            };
            let removed = {
                let mut parent_children = parent.children.write();
                if cur.manifest.read().is_none() && !cur.has_children() {
                    parent_children
                        .edges
                        .get(&cur.edge_key)
                        .is_some_and(|existing| Arc::ptr_eq(existing, &cur))
                        .then(|| parent_children.remove(&cur.edge_key))
                        .flatten()
                } else {
                    None
                }
            };
            if removed.is_some() {
                freed_nodes += 1;
                freed_bytes += bytes_per_topology_node::<M>(cur.edge_key.tokens.len()) as u64;
                cur = parent;
            } else {
                break;
            }
        }

        let continuation = (freed_nodes == limit).then(|| Arc::clone(&cur));
        if continuation.is_none()
            && let Some(scope_key) = cur.scope_key
            && cur.manifest.read().is_none()
            && !cur.has_children()
        {
            let mut scopes = self.scopes.write();
            if scopes
                .get(&scope_key)
                .is_some_and(|root| Arc::ptr_eq(root, &cur))
            {
                scopes.remove(&scope_key);
                freed_bytes += Self::bytes_per_scope_root() as u64;
            }
        }
        if freed_nodes > 0 {
            self.topology_nodes
                .fetch_sub(freed_nodes, Ordering::Relaxed);
        }
        if freed_bytes > 0 {
            self.topology_bytes
                .fetch_sub(freed_bytes, Ordering::Relaxed);
        }
        (freed_bytes, continuation)
    }

    /// Clears a node's manifest by path to `None` (`Empty` topology node) if its current
    /// `logical_key_digest` matches `expected_digest`.
    pub fn clear_manifest_to_empty(
        &self,
        scope_key: [u8; 32],
        engine_scheme: u8,
        chain_tokens: &[&[u32]],
        expected_digest: [u8; 32],
    ) -> bool {
        let Some(mut cur) = self.scopes.read().get(&scope_key).cloned() else {
            return false;
        };
        for &step in chain_tokens {
            let exact_key = KvEdgeKey::new(engine_scheme, step);
            let Some(child) = cur.children.read().edges.get(&exact_key).cloned() else {
                return false;
            };
            cur = child;
        }
        self.clear_node_manifest_if_digest(&cur, expected_digest)
    }

    /// Finds the longest contiguous ready chain for `tokens`, preferring `block_size`
    /// edges when two chains reach the same token position (§3.2). Alternate
    /// edge lengths are probed only after the preferred branch falls short.
    pub fn lookup_ready_prefix<F>(
        &self,
        scope_key: [u8; 32],
        engine_scheme: u8,
        tokens: &[u32],
        block_size: usize,
        mut is_ready: F,
    ) -> KvRadixPrefixMatch<M>
    where
        F: FnMut(&M) -> bool,
    {
        let mut out = KvRadixPrefixMatch {
            matched_tokens: 0,
            digests: Vec::new(),
            manifests: Vec::new(),
        };
        if tokens.is_empty() || block_size == 0 {
            return out;
        }

        let Some(root) = self.scopes.read().get(&scope_key).cloned() else {
            return out;
        };

        enum Visit<M> {
            Node(Arc<KvRadixNode<M>>),
            AlternateEdges(Arc<KvRadixNode<M>>),
        }

        let mut path: Vec<(usize, [u8; 32], M)> = Vec::new();
        let mut best_path = Vec::new();
        let mut pending = vec![(0, 0, Visit::Node(root))];
        while let Some((depth, pos, visit)) = pending.pop() {
            let node = match visit {
                Visit::Node(node) => node,
                Visit::AlternateEdges(parent) => {
                    let remaining = &tokens[pos..];
                    let preferred_len = block_size.min(remaining.len());
                    let children = parent.children.read();
                    for &(len, _) in children
                        .lengths
                        .iter()
                        .take_while(|(len, _)| *len <= remaining.len())
                    {
                        if len != preferred_len {
                            let edge = KvEdgeKey::new(engine_scheme, &remaining[..len]);
                            if let Some(child) = children.edges.get(&edge) {
                                pending.push((depth, pos + len, Visit::Node(Arc::clone(child))));
                            }
                        }
                    }
                    continue;
                }
            };

            // Save a branch before returning to its parent. Trim the path before
            // touching a sibling so a result always follows one parent chain.
            if path.len() > depth
                && let Some((end, ..)) = path.last()
                && *end > out.matched_tokens
            {
                out.matched_tokens = *end;
                best_path.clone_from(&path);
            }
            path.truncate(depth);
            if pos != 0 {
                let (Some(manifest), Some(digest)) = (
                    node.manifest.read().clone(),
                    *node.logical_key_digest.read(),
                ) else {
                    continue;
                };
                if !is_ready(&manifest) {
                    continue;
                }
                path.push((pos, digest, manifest));
            }
            if pos == tokens.len() {
                break;
            }

            let remaining = &tokens[pos..];
            let preferred_len = block_size.min(remaining.len());
            let children = node.children.read();
            let preferred = children
                .edges
                .get(&KvEdgeKey::new(engine_scheme, &remaining[..preferred_len]));
            if children.lengths.len() > usize::from(preferred.is_some()) {
                pending.push((path.len(), pos, Visit::AlternateEdges(Arc::clone(&node))));
            }
            if let Some(child) = preferred {
                pending.push((
                    path.len(),
                    pos + preferred_len,
                    Visit::Node(Arc::clone(child)),
                ));
            }
        }

        if let Some((end, ..)) = path.last()
            && *end > out.matched_tokens
        {
            out.matched_tokens = *end;
            best_path = path;
        }
        (out.digests, out.manifests) = best_path
            .into_iter()
            .map(|(_, digest, manifest)| (digest, manifest))
            .unzip();
        out
    }
}

/// Computes `verified_tokens = min_rank(contiguous_ready_tokens)` across TP/PP ranks (§3.2).
#[inline]
pub fn trim_multi_rank_tokens(per_rank_ready_tokens: &[usize]) -> usize {
    per_rank_ready_tokens.iter().copied().min().unwrap_or(0)
}

#[inline]
const fn bytes_per_topology_node<M>(token_len: usize) -> usize {
    let heap_token_bytes = if token_len > TOKENS_PER_BLOCK {
        // The parent edge, child edge and child token block each own a copy.
        3 * token_len * std::mem::size_of::<u32>()
    } else {
        0
    };
    std::mem::size_of::<KvRadixNode<M>>()
        + std::mem::size_of::<KvEdgeKey>()
        + std::mem::size_of::<Arc<KvRadixNode<M>>>()
        + 32 + 2 * std::mem::size_of::<(usize, usize)>() // child's share of the parent's edge-length index
        + heap_token_bytes
}

fn upsert_exact_edge<M>(
    parent: &Arc<KvRadixNode<M>>,
    engine_scheme: u8,
    tokens: &[u32],
    step_digest: Option<[u8; 32]>,
    added_nodes: &mut usize,
    added_bytes: &mut usize,
) -> Arc<KvRadixNode<M>> {
    if tokens.is_empty() {
        return Arc::clone(parent);
    }
    let exact_key = KvEdgeKey::new(engine_scheme, tokens);
    if let Some(existing) = parent.children.read().edges.get(&exact_key).cloned() {
        return existing;
    }
    let mut children = parent.children.write();
    if let Some(existing) = children.edges.get(&exact_key).cloned() {
        return existing;
    }
    let new_node = KvRadixNode::new_child(parent, exact_key.clone(), step_digest, None);
    *added_nodes += 1;
    *added_bytes += bytes_per_topology_node::<M>(tokens.len());
    children.insert(exact_key, Arc::clone(&new_node));
    new_node
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn removing_an_unindexed_edge_leaves_it_unchanged() {
        let key = KvEdgeKey::new(1, &[1, 2]);
        let mut children = KvRadixChildren::<u64>::default();
        let child = KvRadixNode::root();
        children.edges.insert(key.clone(), Arc::clone(&child));

        assert!(children.remove(&key).is_none());
        assert!(Arc::ptr_eq(&child, &children.edges[&key]));

        children.lengths.push((2, 0));
        assert!(children.remove(&key).is_none());
        assert_eq!(children.lengths.as_slice(), &[(2, 0)]);
        assert!(Arc::ptr_eq(&child, &children.edges[&key]));
    }

    #[test]
    fn empty_scope_roots_are_charged_and_reclaimed() {
        let index = KvRadixIndex::<u64>::new();
        let node_bytes = KvRadixIndex::<u64>::bytes_per_topology_node(2);
        let root_bytes = KvRadixIndex::<u64>::bytes_per_scope_root();

        for scope in (0..128).map(|id| [id; 32]) {
            let (first, _, first_charge) = index.upsert_child(scope, None, 1, &[1, 2], [1; 32], 1);
            let (second, _, second_charge) =
                index.upsert_child(scope, None, 1, &[3, 4], [2; 32], 2);
            assert_eq!(first_charge, node_bytes + root_bytes);
            assert_eq!(second_charge, node_bytes);
            let guard = index.lock_writer();
            assert_eq!(
                index.clear_and_prune_node_with_guard(&guard, &first, |_| true),
                node_bytes as u64
            );
            assert_eq!(index.scopes.read().len(), 1);
            assert_eq!(
                index.clear_and_prune_node_with_guard(&guard, &second, |_| true),
                first_charge as u64
            );
            assert!(index.scopes.read().is_empty());
            assert_eq!(index.topology_bytes(), 0);
        }
    }

    #[test]
    fn stale_cleanup_preserves_replacement_with_the_same_digest() {
        let idx = KvRadixIndex::new();
        let scope = [1; 32];
        let digest = [2; 32];
        let (old_node, _, _) = idx.upsert_child(scope, None, 1, &[3, 4], digest, 1);
        let (new_node, _, _) = idx.upsert_child(scope, None, 1, &[3, 4], digest, 2);
        assert!(Arc::ptr_eq(&old_node, &new_node));

        let guard = idx.lock_writer();
        assert_eq!(
            idx.clear_and_prune_node_with_guard(&guard, &old_node, |generation| *generation == 1),
            0
        );
        assert_eq!(
            idx.lookup_ready_prefix(scope, 1, &[3, 4], 2, |_| true)
                .manifests,
            [2]
        );
    }

    #[test]
    fn divergent_siblings_with_identical_first_token_preserve_both_branches() {
        let idx = KvRadixIndex::<u64>::new();
        let scope = [0xAAu8; 32];
        let b0: Vec<u32> = (0..16).collect();
        let mut b1_left: Vec<u32> = (16..32).collect();
        let mut b1_right = b1_left.clone();
        b1_right[1] = 9999;

        let d0 = [0x01u8; 32];
        let d_left = [0x02u8; 32];
        let d_right = [0x03u8; 32];

        let (n0, _, _) = idx.upsert_child(scope, None, 1, &b0, d0, 100);
        idx.upsert_child(scope, Some(&n0), 1, &b1_left, d_left, 200);
        idx.upsert_child(scope, Some(&n0), 1, &b1_right, d_right, 300);

        assert_eq!(idx.topology_node_count(), 3);

        let full_left: Vec<u32> = b0.iter().chain(b1_left.iter()).copied().collect();
        let full_right: Vec<u32> = b0.iter().chain(b1_right.iter()).copied().collect();

        let hit_left = idx.lookup_ready_prefix(scope, 1, &full_left, 16, |_| true);
        assert_eq!(hit_left.matched_tokens, 32);
        assert_eq!(hit_left.manifests, vec![100, 200]);

        let hit_right = idx.lookup_ready_prefix(scope, 1, &full_right, 16, |_| true);
        assert_eq!(hit_right.matched_tokens, 32);
        assert_eq!(hit_right.manifests, vec![100, 300]);

        b1_left[5] = 4242;
        let query_miss: Vec<u32> = b0.iter().chain(b1_left.iter()).copied().collect();
        let hit_partial = idx.lookup_ready_prefix(scope, 1, &query_miss, 16, |_| true);
        assert_eq!(hit_partial.matched_tokens, 16);
        assert_eq!(hit_partial.manifests, vec![100]);
    }

    #[test]
    fn internal_empty_node_stops_lookup_repopulates_and_prunes_empty_leaves() {
        let idx = KvRadixIndex::<(u64, bool)>::new();
        let scope = [0xBBu8; 32];
        let b0: Vec<u32> = (0..16).collect();
        let b1: Vec<u32> = (16..32).collect();
        let d0 = [0x10u8; 32];
        let d1 = [0x11u8; 32];

        let (n0, _, _) = idx.upsert_child(scope, None, 1, &b0, d0, (1, true));
        let (n1, _, _) = idx.upsert_child(scope, Some(&n0), 1, &b1, d1, (2, true));
        assert!(idx.topology_bytes() > 0);

        let full: Vec<u32> = (0..32).collect();
        assert_eq!(
            idx.lookup_ready_prefix(scope, 1, &full, 16, |m| m.1)
                .matched_tokens,
            32
        );

        assert!(idx.clear_node_manifest_if_digest(&n0, d0));
        let stopped = idx.lookup_ready_prefix(scope, 1, &full, 16, |m| m.1);
        assert_eq!(stopped.matched_tokens, 0);
        assert!(stopped.manifests.is_empty());

        let (_, added_nodes, _) = idx.upsert_child(scope, None, 1, &b0, d0, (3, true));
        assert_eq!(added_nodes, 0);
        let restored = idx.lookup_ready_prefix(scope, 1, &full, 16, |m| m.1);
        assert_eq!(restored.matched_tokens, 32);
        assert_eq!(restored.manifests, vec![(3, true), (2, true)]);

        // Clear parent (`n0`), then prune leaf (`n1`) -> cascades bottom-up to reclaim both nodes!
        assert_eq!(idx.clear_and_prune_node(&n0, d0), 0);
        assert_eq!(idx.topology_node_count(), 2);
        let freed = idx.clear_and_prune_node(&n1, d1);
        assert!(freed > 0);
        assert_eq!(idx.topology_node_count(), 0);
        assert_eq!(idx.topology_bytes(), 0);
    }

    #[test]
    fn shorter_sibling_can_lead_to_the_longest_ready_chain() {
        let index = KvRadixIndex::new();
        let scope = [1; 32];
        let exact = [2; 32];
        let short = [3; 32];
        let tail = [4; 32];
        index.upsert_child(scope, None, 1, &[1, 2], exact, 1);
        let (parent, _, _) = index.upsert_child(scope, None, 1, &[1], short, 2);
        index.upsert_child(scope, Some(&parent), 1, &[2, 3], tail, 3);

        let full = index.lookup_ready_prefix(scope, 1, &[1, 2, 3, 4], 2, |_| true);
        assert_eq!(full.matched_tokens, 3);
        assert_eq!(full.digests, [short, tail]);
        let fallback = index.lookup_ready_prefix(scope, 1, &[1, 2, 3], 2, |id| *id != 3);
        assert_eq!(fallback.matched_tokens, 2);
        assert_eq!(fallback.digests, [exact]);
    }

    #[test]
    fn a_full_preferred_chain_skips_alternate_readiness_checks() {
        let index = KvRadixIndex::new();
        let scope = [1; 32];
        let tokens: Vec<_> = (0..24).collect();
        for len in 1..16 {
            index.upsert_child(scope, None, 1, &tokens[..len], [len as u8; 32], len);
        }
        let (preferred, _, _) = index.upsert_child(scope, None, 1, &tokens[..16], [16; 32], 100);
        index.upsert_child(scope, Some(&preferred), 1, &tokens[16..], [17; 32], 101);

        let mut checked = Vec::new();
        let result = index.lookup_ready_prefix(scope, 1, &tokens, 16, |manifest| {
            checked.push(*manifest);
            true
        });
        assert_eq!(result.matched_tokens, tokens.len());
        assert_eq!(result.manifests, [100, 101]);
        assert_eq!(checked, [100, 101]);
    }

    #[test]
    fn variable_chunk_siblings_never_produce_invalid_parent_chains_or_hide_full_blocks() {
        let idx = KvRadixIndex::<u64>::new();
        let scope = [0xCCu8; 32];
        let full16: Vec<u32> = (0..16).collect();
        let short8 = &full16[..8];
        let d16 = [0x21u8; 32];
        let d8 = [0x22u8; 32];

        let (n16, _, _) = idx.upsert_child(scope, None, 1, &full16, d16, 160);
        let (n8, _, _) = idx.upsert_child(scope, None, 1, short8, d8, 80);

        // Querying 16-token prefix at block_size=16 returns ONLY `[d16]` (never invalid `[d8, d16]`).
        let hit16 = idx.lookup_ready_prefix(scope, 1, &full16, 16, |_| true);
        assert_eq!(hit16.matched_tokens, 16);
        assert_eq!(hit16.digests, vec![d16]);
        assert_eq!(hit16.manifests, vec![160]);

        // Clearing `d8` (`Empty`) must NEVER hide the live `d16` sibling!
        assert!(idx.clear_node_manifest_if_digest(&n8, d8));
        let hit16_after = idx.lookup_ready_prefix(scope, 1, &full16, 16, |_| true);
        assert_eq!(hit16_after.matched_tokens, 16);
        assert_eq!(hit16_after.digests, vec![d16]);

        // Re-populating `d8` and clearing `d16` falls back cleanly to the 8-token `d8` prefix!
        idx.upsert_child(scope, None, 1, short8, d8, 80);
        assert!(idx.clear_node_manifest_if_digest(&n16, d16));
        let hit8 = idx.lookup_ready_prefix(scope, 1, &full16, 16, |_| true);
        assert_eq!(hit8.matched_tokens, 8);
        assert_eq!(hit8.digests, vec![d8]);
        assert_eq!(hit8.manifests, vec![80]);

        assert_eq!(trim_multi_rank_tokens(&[64, 48, 64, 32]), 32);
        assert_eq!(trim_multi_rank_tokens(&[]), 0);
    }
}

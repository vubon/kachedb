//! Namespace cutoff and retirement.
//!
//! ## Lock order
//!
//! Arrows show nested acquisitions from outermost to innermost. A lock released
//! before the next acquisition is described separately.
//!
//! | Path | Order and lock boundaries |
//! | --- | --- |
//! | `KVHELLO` | `sessions` → `namespaces.states` for a new session, or `sessions` → session mutex for an existing one. Registration charges metadata atomically. Other session lookups release `sessions` before locking the session. |
//! | `KVALLOC` | Claim the operation under the session mutex and release it. Run any pressure reclamation before taking `ns.active` → lease table → class allocator. Release those locks before recording the reply. |
//! | `KVLEASE` | Claim the operation, then take `ns.active` and briefly read the manifest shard. Release the shard before entry states (ascending `entry_id`) → lease table. Release the namespace gate before recording the reply. |
//! | `KVCOMMIT` | Pin writes under the lease table and validate CRCs outside it. Publication holds `ns.active` → radix writer (v1 only) → manifest shard. Under the shard, take the lease table for final validation, then the session mutex to accept publication or cancellation. Under the same lease-table guard, take allocator and clock-ring locks separately. Updating the manifest indexes takes `gc_order` → generation index under the shard. Release the gate and radix writer before finalizing replaced entries or recording the reply. |
//! | Replay and `KVRECOVER` | Use the session mutex for the operation record and the lease table for live holds in separate scopes. The namespace gate is unnecessary for operations that refer to holds already issued. |
//! | Namespace `INFO` and invalidation | Clone the state under `namespaces.states` and release the registry before `ns.active` → generation index. Invalidation releases the old generation index before taking the retirement queue lock, while still holding the gate. |
//! | Namespace retirement | The sweeper serializes a pass. Release the retirement queue after taking a job, and release the generation index after copying a candidate. Unlink by identity under radix writer (v1 only) → shard → `gc_order`. Mark entries and prune radix paths in separate steps. Release the generation index before returning to the queue. |
//! | Metadata admission | Reserve metadata atomically. On failure, release the gate and radix writer before trying namespace retirement, then ordinary GC. Ordinary GC takes metadata cursor → radix writer → shard → `gc_order`. It inspects entry state and removes generation-index rows under the shard. |
//! | Maintenance tick | Complete the namespace retirement pass before old NVMe epoch detachment, reserve refill, and watermark spills. Clock scans release their ring locks before locking entries. No namespace gate is needed for tier reclamation. |
//! | NVMe completion and reopen | Completion takes entry state → backend read guard → allocator when publishing RAM. It uses the atomic namespace generation and drops detached resources after unlocking. Reopen uses the NVMe store's own synchronization without holding namespace or entry locks. |

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use kachedb_radix::KvRadixNode;
use parking_lot::{Mutex, RwLock};

use crate::manifest::{BlockManifest, ManifestKey, ManifestMetadataCharge};
use crate::metrics::KvMetrics;
use crate::orchestrator::{
    KvCoordinatorInner, KvError, PeerCreds, validate_kv_namespace, validate_kv_session_id,
};
use crate::tier_coordinator::DetachedResources;

const RETIREMENT_STEPS: usize = 64;

#[derive(Debug)]
pub struct NamespaceInfo {
    pub boot_epoch_id: u64,
    pub boot_token: String,
    pub generation: u64,
    pub manifest_count: usize,
    pub logical_payload_bytes: u64,
}

#[derive(Debug)]
pub struct NamespaceInvalidation {
    pub boot_epoch_id: u64,
    pub previous_generation: u64,
    pub new_generation: u64,
}

#[derive(Debug, Default)]
struct GenerationIndex {
    rows: BTreeMap<u64, (ManifestKey, u64)>,
    logical_payload_bytes: u64,
    retired: bool,
}

#[derive(Debug)]
pub(crate) struct NamespaceGeneration {
    pub(crate) id: u64,
    index: Mutex<GenerationIndex>,
    _charge: ManifestMetadataCharge,
}

impl NamespaceGeneration {
    pub(crate) fn insert(&self, id: u64, key: ManifestKey, payload_bytes: u64) {
        let mut index = self.index.lock();
        index.rows.insert(id, (key, payload_bytes));
        index.logical_payload_bytes += payload_bytes;
    }

    pub(crate) fn remove(&self, id: u64, metrics: &KvMetrics) {
        let mut index = self.index.lock();
        if let Some((_, bytes)) = index.rows.remove(&id) {
            index.logical_payload_bytes -= bytes;
            if index.retired {
                metrics.namespace_retirement_pending.fetch_sub_sat(1);
            }
        }
    }
}

#[derive(Debug)]
pub(crate) struct NamespaceState {
    id: usize,
    generation: AtomicU64,
    pub(crate) active: RwLock<Arc<NamespaceGeneration>>,
    _charge: ManifestMetadataCharge,
}

impl NamespaceState {
    pub(crate) fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn set_empty_generation_for_test(&self, id: u64) {
        let mut active = self.active.write();
        let record = Arc::get_mut(&mut active).expect("empty generation has a single owner");
        assert!(record.index.get_mut().rows.is_empty());
        record.id = id;
        self.generation.store(id, Ordering::Release);
    }
}

type ManifestNode = KvRadixNode<Arc<BlockManifest>>;
type AgeKey = (u64, usize, u64);

#[derive(Debug)]
struct RetiringManifest {
    manifest: Arc<BlockManifest>,
    next_group: usize,
    prune: Option<Arc<ManifestNode>>,
}

#[derive(Debug)]
struct RetiredGeneration {
    generation: Arc<NamespaceGeneration>,
    age_key: AgeKey,
    current: Option<RetiringManifest>,
}

#[derive(Default)]
struct RetirementQueue {
    ready: VecDeque<usize>,
    // Keep the entry while its front job is checked out by the sweeper.
    // An invalidation then appends to the same queue without duplicating a wake.
    jobs: HashMap<usize, VecDeque<RetiredGeneration>>,
    ages: BTreeSet<AgeKey>,
}

#[derive(Default)]
pub(crate) struct Namespaces {
    states: RwLock<HashMap<String, Arc<NamespaceState>>>,
    retirement: Mutex<RetirementQueue>,
    sweeper: Mutex<()>,
    boot_token: Option<String>,
}

impl Namespaces {
    pub(crate) fn new(boot_epoch_id: u64) -> Self {
        let mut nonce = [0u8; 16];
        let boot_token = getrandom::fill(&mut nonce).ok().map(|()| {
            let mut token = format!("{boot_epoch_id}.");
            for byte in nonce {
                let _ = write!(token, "{byte:02x}");
            }
            token
        });
        if boot_token.is_none() {
            log::warn!("KV namespace administration disabled because boot entropy is unavailable");
        }
        Self {
            boot_token,
            ..Self::default()
        }
    }

    pub(crate) fn get(&self, name: &str) -> Option<Arc<NamespaceState>> {
        self.states.read().get(name).cloned()
    }

    #[cfg(test)]
    pub(crate) fn pause_retirement_for_test(&self) -> impl Drop + '_ {
        self.sweeper.lock()
    }
}

impl KvCoordinatorInner {
    pub(crate) fn register_namespace(&self, name: &str) -> Result<Arc<NamespaceState>, KvError> {
        let mut states = self.namespaces.states.write();
        if let Some(state) = states.get(name) {
            return Ok(Arc::clone(state));
        }
        let id = states.len();
        if id >= self.cfg.max_namespaces {
            return Err(KvError::NamespaceLimitExceeded);
        }
        let charge = self.reserve_namespace_metadata(
            (std::mem::size_of::<NamespaceState>() + name.len() + 64) as u64,
        )?;
        let active = self.new_namespace_generation(1)?;
        let state = Arc::new(NamespaceState {
            id,
            generation: AtomicU64::new(1),
            active: RwLock::new(active),
            _charge: charge,
        });
        states.insert(name.to_owned(), Arc::clone(&state));
        Ok(state)
    }

    fn reserve_namespace_metadata(&self, bytes: u64) -> Result<ManifestMetadataCharge, KvError> {
        if !self
            .metrics
            .metadata_bytes
            .try_reserve_up_to(bytes, self.cfg.metadata_max_bytes)
        {
            self.metrics.metadata_admission_drops.fetch_add(1);
            return Err(KvError::MetadataExhausted);
        }
        Ok(ManifestMetadataCharge {
            metrics: Arc::clone(&self.metrics),
            bytes,
        })
    }

    fn new_namespace_generation(&self, id: u64) -> Result<Arc<NamespaceGeneration>, KvError> {
        let charge = self.reserve_namespace_metadata(
            (std::mem::size_of::<NamespaceGeneration>()
                + std::mem::size_of::<RetiredGeneration>()
                + 64) as u64,
        )?;
        Ok(Arc::new(NamespaceGeneration {
            id,
            index: Mutex::default(),
            _charge: charge,
        }))
    }

    pub fn kv_namespace_info(&self, name: &str) -> Result<NamespaceInfo, KvError> {
        let arena = self.require_arena_mgr()?;
        let boot_token = self
            .namespaces
            .boot_token
            .clone()
            .ok_or(KvError::Disabled)?;
        validate_kv_namespace(name)?;
        let ns = self
            .namespaces
            .get(name)
            .ok_or(KvError::NamespaceNotFound)?;
        let active = ns.active.read();
        let index = active.index.lock();
        Ok(NamespaceInfo {
            boot_epoch_id: arena.boot_epoch_id(),
            boot_token,
            generation: active.id,
            manifest_count: index.rows.len(),
            logical_payload_bytes: index.logical_payload_bytes,
        })
    }

    pub fn kv_namespace_invalidate(
        &self,
        peer: PeerCreds,
        name: &str,
        expected_boot: &str,
        expected_generation: u64,
        request_id: &str,
    ) -> Result<NamespaceInvalidation, KvError> {
        let mut observed = None;
        let result = (|| {
            validate_kv_namespace(name)?;
            validate_kv_session_id(request_id)?;
            if expected_generation == 0 || !valid_boot_token(expected_boot) {
                return Err(KvError::InvalidKey);
            }
            let arena = self.require_arena_mgr()?;
            let boot_token = self
                .namespaces
                .boot_token
                .as_deref()
                .ok_or(KvError::Disabled)?;
            let ns = self
                .namespaces
                .get(name)
                .ok_or(KvError::NamespaceNotFound)?;
            let mut active = ns.active.write();
            observed = Some(active.id);
            if boot_token != expected_boot || active.id != expected_generation {
                self.metrics.namespace_conflicts.fetch_add(1);
                return Err(KvError::NamespaceConflict);
            }
            let new_id = active
                .id
                .checked_add(1)
                .ok_or(KvError::NamespaceGenerationExhausted)?;
            let next = self.new_namespace_generation(new_id)?;
            let previous = std::mem::replace(&mut *active, next);
            ns.generation.store(new_id, Ordering::Release);

            let mut index = previous.index.lock();
            index.retired = true;
            let pending = index.rows.len();
            if pending != 0 {
                self.metrics
                    .namespace_retirement_pending
                    .fetch_add(pending as u64);
            }
            drop(index);

            if pending != 0 {
                let age_key = (self.now_mono_ms(), ns.id, previous.id);
                let mut queue = self.namespaces.retirement.lock();
                if !queue.jobs.contains_key(&ns.id) {
                    queue.ready.push_back(ns.id);
                }
                queue
                    .jobs
                    .entry(ns.id)
                    .or_default()
                    .push_back(RetiredGeneration {
                        generation: previous,
                        age_key,
                        current: None,
                    });
                queue.ages.insert(age_key);
                self.metrics.namespace_retirement_wakes.fetch_add(1);
            }
            drop(active);
            if pending != 0 {
                self.notify_coordinator();
            }
            self.metrics.namespace_invalidations.fetch_add(1);
            Ok(NamespaceInvalidation {
                boot_epoch_id: arena.boot_epoch_id(),
                previous_generation: expected_generation,
                new_generation: new_id,
            })
        })();

        audit_namespace_invalidation(peer, name, request_id, observed, &result);
        result
    }

    pub(crate) fn append_namespace_metrics(&self, info: &mut String) {
        let registered = self.namespaces.states.read().len();
        let age = self
            .namespaces
            .retirement
            .lock()
            .ages
            .first()
            .map_or(0, |(start, _, _)| self.now_mono_ms().saturating_sub(*start));
        if self.arena_mgr.is_none() || self.namespaces.boot_token.is_some() {
            info.push_str("kv_namespace_invalidation:1\r\n");
        }
        let fields = [
            ("kv_namespaces_registered", registered as u64),
            ("kv_max_namespaces", self.cfg.max_namespaces as u64),
            (
                "kv_namespace_invalidations_total",
                self.metrics.namespace_invalidations.load(),
            ),
            (
                "kv_namespace_conflicts_total",
                self.metrics.namespace_conflicts.load(),
            ),
            (
                "kv_namespace_stale_commits_total",
                self.metrics.namespace_stale_commits.load(),
            ),
            (
                "kv_namespace_retirement_wakes_total",
                self.metrics.namespace_retirement_wakes.load(),
            ),
            (
                "kv_namespace_retirement_pending_manifests",
                self.metrics.namespace_retirement_pending.load(),
            ),
            ("kv_namespace_retirement_oldest_ms", age),
            (
                "kv_namespace_retired_ram_bytes_total",
                self.metrics.namespace_retired_ram_bytes.load(),
            ),
            (
                "kv_namespace_retired_nvme_bytes_total",
                self.metrics.namespace_retired_nvme_bytes.load(),
            ),
        ];
        for (key, value) in fields {
            let _ = write!(info, "{key}:{value}\r\n");
        }
    }

    pub(crate) fn run_namespace_retirement_tick(&self) -> bool {
        let Some(_sweep) = self.namespaces.sweeper.try_lock() else {
            return false;
        };
        let (ns_id, mut job) = {
            let mut queue = self.namespaces.retirement.lock();
            let Some(ns_id) = queue.ready.pop_front() else {
                return false;
            };
            let Some(job) = queue.jobs.get_mut(&ns_id).and_then(VecDeque::pop_front) else {
                return false;
            };
            (ns_id, job)
        };
        for _ in 0..RETIREMENT_STEPS {
            if !self.retire_namespace_step(&mut job) {
                break;
            }
        }
        let finished = job.current.is_none() && job.generation.index.lock().rows.is_empty();
        let mut queue = self.namespaces.retirement.lock();
        if finished {
            queue.ages.remove(&job.age_key);
        } else {
            queue.jobs.entry(ns_id).or_default().push_front(job);
        }
        if queue.jobs.get(&ns_id).is_some_and(|jobs| !jobs.is_empty()) {
            queue.ready.push_back(ns_id);
        } else {
            queue.jobs.remove(&ns_id);
        }
        !queue.ready.is_empty()
    }

    fn retire_namespace_step(&self, job: &mut RetiredGeneration) -> bool {
        if let Some(current) = &mut job.current {
            if let Some(entry) = current.manifest.entries.get(current.next_group) {
                let mut detached = DetachedResources::default();
                {
                    let mut state = entry.state.lock();
                    state.superseded = true;
                    self.try_finalize_if_retired_into(entry, &mut state, &mut detached);
                }
                detached.reclaim(self);
                current.next_group += 1;
            } else if let Some(node) = current.prune.take() {
                let (bytes, next) = self.radix_index.prune_retired_path(node, 1);
                self.metrics.metadata_bytes.fetch_sub_sat(bytes);
                current.prune = next;
            } else {
                job.generation
                    .remove(current.manifest.manifest_gen, &self.metrics);
                job.current = None;
            }
            return true;
        }

        let candidate = job
            .generation
            .index
            .lock()
            .rows
            .first_key_value()
            .map(|(&id, (key, _))| (id, key.clone()));
        let Some((id, key)) = candidate else {
            return false;
        };
        let guard = (key.key_version == 1).then(|| self.radix_index.lock_writer());
        let shard = &self.shards[key.shard_index()];
        let manifest = {
            let mut map = shard.map.write();
            if map
                .get(&key)
                .is_some_and(|manifest| manifest.manifest_gen == id)
            {
                shard.gc_order.lock().remove(&id);
                map.remove(&key)
            } else {
                None
            }
        };
        if let Some(manifest) = manifest {
            manifest.superseded.store(true, Ordering::Release);
            let prune = manifest.radix_node.lock().upgrade();
            if let (Some(guard), Some(node)) = (&guard, &prune) {
                self.radix_index
                    .clear_manifest_with_guard(guard, node, |current| {
                        Arc::ptr_eq(current, &manifest)
                    });
            }
            job.current = Some(RetiringManifest {
                manifest,
                next_group: 0,
                prune,
            });
        } else {
            job.generation.remove(id, &self.metrics);
        }
        true
    }
}

/// Logs a parsed namespace mutation that the Unix control queue could not admit.
pub fn audit_namespace_invalidation_rejection(
    peer: PeerCreds,
    namespace: &[u8],
    request_id: &[u8],
    error: KvError,
) {
    audit_namespace_invalidation(
        peer,
        std::str::from_utf8(namespace).unwrap_or(""),
        std::str::from_utf8(request_id).unwrap_or(""),
        None,
        &Err(error),
    );
}

fn audit_namespace_invalidation(
    peer: PeerCreds,
    name: &str,
    request_id: &str,
    observed: Option<u64>,
    result: &Result<NamespaceInvalidation, KvError>,
) {
    let (outcome, new, error) = match result {
        Ok(reply) => ("applied", reply.new_generation.to_string(), "none"),
        Err(err) => ("rejected", "none".to_owned(), err.code()),
    };
    let old = observed.map_or_else(|| "none".to_owned(), |value| value.to_string());
    let name = if validate_kv_namespace(name).is_ok() {
        name
    } else {
        "<invalid>"
    };
    let request_id = if validate_kv_session_id(request_id).is_ok() {
        request_id
    } else {
        "none"
    };
    log::info!(
        "event=kv_namespace_invalidate outcome={outcome} namespace={name:?} peer_uid={} peer_pid={} old_generation={old} new_generation={new} request_id={request_id:?} error={error}",
        peer.uid,
        peer.pid,
    );
}

fn valid_boot_token(token: &str) -> bool {
    token.split_once('.').is_some_and(|(epoch, nonce)| {
        !epoch.is_empty()
            && epoch.len() <= 20
            && epoch.bytes().all(|byte| byte.is_ascii_digit())
            && epoch.parse::<u64>().is_ok()
            && nonce.len() == 32
            && nonce
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    })
}

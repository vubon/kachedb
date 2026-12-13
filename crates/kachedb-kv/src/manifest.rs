//! Sharded `BlockManifest`, single-owner `BlockLocation`, and per-layer-group `BlockEntry` storage (`C-04`, §3.3).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use ahash::AHashMap;
use kachedb_nvme::NvmeSlotHandle;
use kachedb_proto_tensor::{LogicalBlockKey, SglangOpaqueKey};
use kachedb_radix::KvRadixNode;
use kachedb_shm::{KvSlabClass, RamSlotRef};
use parking_lot::{Mutex, RwLock};
use smallvec::SmallVec;

use crate::metrics::KvMetrics;
use crate::namespace::{NamespaceGeneration, NamespaceState};

/// Number of lock-striped manifest shards (`infrastructure-specification.md`).
pub const NUM_MANIFEST_SHARDS: usize = 64;

/// Composite lookup key for a published [`BlockManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ManifestKey {
    pub namespace: String,
    pub namespace_generation: u64,
    pub key_version: u8,
    pub key_digest: [u8; 32],
}

impl ManifestKey {
    pub fn shard_index(&self) -> usize {
        // Use high-entropy BLAKE3 digest bytes directly for uniform shard striping.
        (self.key_digest[0] as usize) & (NUM_MANIFEST_SHARDS - 1)
    }
}

/// Advisory per-logical-block tier status reported by `KVSTATUS` (`C-03`, §3.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvBlockTierStatus {
    Ram,
    Promoting,
    Nvme,
    Miss,
}

impl KvBlockTierStatus {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ram => "RAM",
            Self::Promoting => "PROMOTING",
            Self::Nvme => "NVME",
            Self::Miss => "MISS",
        }
    }
}

/// Summary tier residency state for a single physical layer group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TierState {
    Ram,
    Spilling,
    Nvme,
    Promoting,
    Empty,
}

/// Single-owner Tier 2 `/dev/shm` slot handle installed inside [`BlockLocation`] (`§3.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RamSlotHandle {
    pub slot_ref: RamSlotRef,
    pub slab_class: KvSlabClass,
    pub generation: u64,
    pub payload_bytes: u32,
    pub crc32: u32,
}

/// Single-owner residency enum for one physical layer group (`C-04`, §3.3).
///
/// Published residency belongs exclusively to [`BlockEntry`], while uncommitted destination
/// slots during `Spilling` / `Promoting` belong exclusively to the in-flight ticket.
#[derive(Debug)]
pub enum BlockLocation {
    Empty,
    Ram(RamSlotHandle),
    /// An invalid source frame retained only for outstanding physical read holds.
    InvalidRam(RamSlotHandle),
    Spilling {
        ram: RamSlotHandle,
        op_id: u64,
        cancelled: bool,
    },
    Nvme(Arc<NvmeSlotHandle>),
    Promoting {
        nvme: Arc<NvmeSlotHandle>,
        op_id: u64,
    },
}

impl BlockLocation {
    #[inline]
    pub const fn tier_state(&self) -> TierState {
        match self {
            Self::Ram(_) => TierState::Ram,
            Self::Spilling { .. } => TierState::Spilling,
            Self::Nvme(_) => TierState::Nvme,
            Self::Promoting { .. } => TierState::Promoting,
            Self::Empty | Self::InvalidRam(_) => TierState::Empty,
        }
    }

    #[inline]
    pub const fn is_ram_or_spilling(&self) -> bool {
        matches!(self, Self::Ram(_) | Self::Spilling { .. })
    }
}

/// Mutable residency and hold state protected by [`BlockEntry::state`] (Lock Level 4).
#[derive(Debug)]
pub struct BlockEntryState {
    pub location: BlockLocation,
    pub in_flight_op_id: Option<u64>,
    /// `true` after a Tier 3 -> Tier 2 promotion publishes until the first `KVLEASE` hits it (§3.8).
    pub unleased_promotion: bool,
    pub superseded: bool,
    pub retired_finalized: bool,
    /// Active and quarantined read `lease_id`s currently pinning this entry's RAM slot.
    pub hold_ids: SmallVec<[u64; 4]>,
}

impl BlockEntryState {
    #[inline]
    pub const fn tier_state(&self) -> TierState {
        self.location.tier_state()
    }

    /// Returns the resident `RamSlotHandle` if immediately leaseable (`Ram` or `Spilling`).
    #[inline]
    pub const fn peek_leaseable_ram(&self) -> Option<RamSlotHandle> {
        match self.location {
            BlockLocation::Ram(ram) | BlockLocation::Spilling { ram, .. } => Some(ram),
            _ => None,
        }
    }

    /// Marks any in-flight `Spilling` operation as cancelled on a mid-spill reader hit (§3.4)
    /// and returns the pinned `RamSlotHandle`.
    #[inline]
    pub fn lease_ram_cancelling_spill(&mut self) -> Option<(RamSlotHandle, bool)> {
        let was_unleased_promo = if self.unleased_promotion {
            self.unleased_promotion = false;
            true
        } else {
            false
        };
        match self.location {
            BlockLocation::Ram(ram) => Some((ram, was_unleased_promo)),
            BlockLocation::Spilling {
                ram,
                ref mut cancelled,
                ..
            } => {
                *cancelled = true;
                Some((ram, was_unleased_promo))
            }
            _ => None,
        }
    }
}

/// Single-owner residency state and hold list for one physical layer group within a [`BlockManifest`].
#[derive(Debug)]
pub struct BlockEntry {
    /// Globally unique ascending lock-ordering key `(manifest_gen, layer_group_id)`.
    pub entry_id: (u64, u16),
    pub manifest_gen: u64,
    pub group_key_digest: [u8; 32],
    pub layer_group_id: u16,
    pub slab_class: KvSlabClass,
    pub payload_bytes: u32,
    pub(crate) namespace: Arc<NamespaceState>,
    pub(crate) namespace_generation: u64,
    /// Monotonic access timestamp updated on commit, promotion, and `KVLEASE` (§3.3).
    pub last_accessed_ns: AtomicU64,
    /// Second-chance Clock-LRU reference bit cleared on cursor scan and set on hit (§3.4).
    pub clock_ref: AtomicBool,
    /// `true` once this entry has been registered in `KvCoordinatorInner::nvme_ring` (§3.3).
    pub ever_in_nvme_ring: AtomicBool,
    pub(crate) _metadata_charge: Arc<ManifestMetadataCharge>,
    pub state: Mutex<BlockEntryState>,
}

impl BlockEntry {
    pub(crate) fn namespace_retired(&self) -> bool {
        self.namespace_generation != self.namespace.generation()
    }

    #[inline]
    pub fn touch(&self, now_ns: u64) {
        self.last_accessed_ns.store(now_ns, Ordering::Relaxed);
        self.clock_ref.store(true, Ordering::Relaxed);
    }
}

/// Pre-decoded canonical manifest metadata for O(1) `KVLEASE` validation.
#[derive(Debug, Clone)]
pub enum ParsedManifestMeta {
    V1(Box<LogicalBlockKey>),
    V2(Box<SglangOpaqueKey>),
}

/// Shared by the manifest and group entries so snapshots, read holds and I/O
/// tickets keep their metadata charged independently of backing slot retirement.
#[derive(Debug)]
pub(crate) struct ManifestMetadataCharge {
    pub(crate) metrics: Arc<KvMetrics>,
    pub(crate) bytes: u64,
}

impl Drop for ManifestMetadataCharge {
    fn drop(&mut self) {
        self.metrics.metadata_bytes.fetch_sub_sat(self.bytes);
    }
}

/// Atomic multi-group publication record binding all `0..G-1` layer groups under one `manifest_gen`.
#[derive(Debug)]
pub struct BlockManifest {
    pub manifest_gen: u64,
    pub namespace: String,
    pub(crate) namespace_generation: Arc<NamespaceGeneration>,
    pub key_version: u8,
    pub key_digest: [u8; 32],
    pub expected_groups: u16,
    pub parsed_meta: ParsedManifestMeta,
    pub entries: Vec<Arc<BlockEntry>>,
    pub superseded: AtomicBool,
    pub total_metadata_bytes: u64,
    pub(crate) _metadata_charge: Arc<ManifestMetadataCharge>,
    /// Linked topology node in `KvRadixIndex` for `key_version == 1` (`$O(1)$` child insertion & `Empty` clear).
    pub radix_node: Mutex<Weak<KvRadixNode<Arc<BlockManifest>>>>,
}

impl BlockManifest {
    /// Charges the retained decoded key, manifest, map key and group entries.
    pub fn compute_metadata_bytes(
        namespace: &str,
        key: &ParsedManifestMeta,
        expected_groups: u16,
    ) -> u64 {
        let key_bytes = match key {
            ParsedManifestMeta::V1(key) => {
                std::mem::size_of::<LogicalBlockKey>()
                    + key.namespace.capacity()
                    + key.model_id.capacity()
                    + key.weights_revision.capacity()
                    + key.adapter_id.capacity()
                    + key.adapter_revision.capacity()
                    + key.tokens.capacity() * std::mem::size_of::<u32>()
            }
            ParsedManifestMeta::V2(key) => {
                std::mem::size_of::<SglangOpaqueKey>()
                    + key.namespace.capacity()
                    + key.model_id.capacity()
                    + key.weights_revision.capacity()
                    + key.adapter_id.capacity()
                    + key.adapter_revision.capacity()
                    + key.sglang_page_hash.capacity()
            }
        };
        let entries_bytes = usize::from(expected_groups)
            * (std::mem::size_of::<BlockEntry>() + std::mem::size_of::<Arc<BlockEntry>>() + 32);
        (std::mem::size_of::<Self>()
            + 3 * std::mem::size_of::<ManifestKey>()
            + 4 * namespace.len()
            + 64 // Both ordered index rows and tree overhead.
            + std::mem::size_of::<ManifestMetadataCharge>() + 2 * std::mem::size_of::<usize>()
            + key_bytes
            + entries_bytes) as u64
    }

    /// Returns `true` when every `BlockEntry` in this manifest is `Empty`, unheld, and has no in-flight I/O.
    pub fn is_empty_and_unheld(&self) -> bool {
        for entry in &self.entries {
            let st = entry.state.lock();
            if !matches!(st.location, BlockLocation::Empty)
                || !st.hold_ids.is_empty()
                || st.in_flight_op_id.is_some()
            {
                return false;
            }
        }
        true
    }

    /// Returns `true` when this manifest is unlinked from `KvRadixIndex` (`V2`) or is a childless
    /// radix leaf (`V1`), making it safe for leaf-only synchronous metadata GC (`§3.3`).
    pub fn is_radix_leaf_or_unlinked(&self) -> bool {
        match self.radix_node.lock().upgrade() {
            None => true,
            Some(ref rnode) => !rnode.has_children(),
        }
    }

    /// Returns `true` when this manifest is non-superseded and every group is immediately leaseable in Tier 2 RAM.
    pub fn is_all_ram_live(&self) -> bool {
        if self.superseded.load(Ordering::Acquire) {
            return false;
        }
        for entry in &self.entries {
            let st = entry.state.lock();
            if st.superseded || !st.location.is_ram_or_spilling() {
                return false;
            }
        }
        true
    }
}

/// Computes the 32-byte BLAKE3 radix scope key isolating distinct `(namespace, model, weights,
/// adapter, exec_config, geometry, tp_rank/world, pp_rank/world)` topologies (§3.2).
pub fn compute_v1_radix_scope_key(key: &LogicalBlockKey) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"KVRADIX1\0");
    h.update(&(key.namespace.len() as u32).to_le_bytes());
    h.update(key.namespace.as_bytes());
    h.update(&[key.engine_scheme as u8]);
    h.update(&(key.model_id.len() as u32).to_le_bytes());
    h.update(key.model_id.as_bytes());
    h.update(&(key.weights_revision.len() as u32).to_le_bytes());
    h.update(key.weights_revision.as_bytes());
    h.update(&(key.adapter_id.len() as u32).to_le_bytes());
    h.update(key.adapter_id.as_bytes());
    h.update(&(key.adapter_revision.len() as u32).to_le_bytes());
    h.update(key.adapter_revision.as_bytes());
    h.update(&key.exec_config_digest);
    h.update(&key.multimodal_hash);
    h.update(&[key.dtype as u8, key.kv_layout as u8]);
    h.update(&key.num_layers.to_le_bytes());
    h.update(&key.num_heads.to_le_bytes());
    h.update(&key.head_dim.to_le_bytes());
    h.update(&key.block_size.to_le_bytes());
    h.update(&key.tp_rank.to_le_bytes());
    h.update(&key.tp_world_size.to_le_bytes());
    h.update(&key.pp_rank.to_le_bytes());
    h.update(&key.pp_world_size.to_le_bytes());
    *h.finalize().as_bytes()
}

pub(crate) fn generation_radix_scope(base: [u8; 32], generation: u64) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"KVRADIXGEN\0");
    h.update(&base);
    h.update(&generation.to_le_bytes());
    *h.finalize().as_bytes()
}

/// One lock-striped manifest shard (Lock Level 2).
#[derive(Default)]
pub struct ManifestShard {
    pub map: RwLock<AHashMap<ManifestKey, Arc<BlockManifest>>>,
    /// Ordered cursor for bounded metadata GC. Access under the same shard map lock.
    pub(crate) gc_order: Mutex<BTreeMap<u64, ManifestKey>>,
}

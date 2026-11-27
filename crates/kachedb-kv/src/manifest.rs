//! Sharded `BlockManifest` and per-layer-group `BlockEntry` storage (`FR2.1`–`FR2.3`).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize};

use ahash::AHashMap;
use kachedb_proto_tensor::{LogicalBlockKey, SglangOpaqueKey};
use kachedb_shm::RamSlotRef;
use parking_lot::{Mutex, RwLock};
use smallvec::SmallVec;

/// Number of lock-striped manifest shards (`infrastructure-specification.md`).
pub const NUM_MANIFEST_SHARDS: usize = 64;

/// Composite lookup key for a published [`BlockManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ManifestKey {
    pub namespace: String,
    pub key_version: u8,
    pub key_digest: [u8; 32],
}

impl ManifestKey {
    pub fn shard_index(&self) -> usize {
        // Use high-entropy BLAKE3 digest bytes directly for uniform shard striping.
        (self.key_digest[0] as usize) & (NUM_MANIFEST_SHARDS - 1)
    }
}

/// Tier residency state for a single physical layer group in Milestone 0 (`U1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TierState {
    Ram,
    Empty,
}

/// Mutable residency and hold state protected by [`BlockEntry::state`] (Lock Level 4).
#[derive(Debug)]
pub struct BlockEntryState {
    pub tier_state: TierState,
    pub published_slot_ref: Option<RamSlotRef>,
    pub slot_generation: u64,
    pub payload_bytes: u32,
    pub crc32: u32,
    pub superseded: bool,
    pub retired_finalized: bool,
    /// Active and quarantined read `lease_id`s currently pinning this entry's slot.
    pub hold_ids: SmallVec<[u64; 4]>,
}

/// Single-owner residency state and hold list for one physical layer group within a [`BlockManifest`].
#[derive(Debug)]
pub struct BlockEntry {
    /// Globally unique ascending lock-ordering key `(manifest_gen, layer_group_id)`.
    pub entry_id: (u64, u16),
    pub manifest_gen: u64,
    pub group_key_digest: [u8; 32],
    pub layer_group_id: u16,
    /// Shared countdown of unfinalized entries for this manifest; when the last superseded entry
    /// finalizes (`fetch_sub(1) == 1`), `manifest_metadata_bytes` is released from `metadata_bytes`.
    pub manifest_unfinalized_entries: Arc<AtomicUsize>,
    /// Total metadata bytes charged for this entry's owning manifest (`NFR2.1`).
    pub manifest_metadata_bytes: u64,
    pub state: Mutex<BlockEntryState>,
}

/// Pre-decoded canonical manifest metadata for O(1) `KVLEASE` validation.
#[derive(Debug, Clone)]
pub enum ParsedManifestMeta {
    V1(Box<LogicalBlockKey>),
    V2(Box<SglangOpaqueKey>),
}

/// Atomic multi-group publication record binding all `0..G-1` layer groups under one `manifest_gen`.
#[derive(Debug)]
pub struct BlockManifest {
    pub manifest_gen: u64,
    pub namespace: String,
    pub key_version: u8,
    pub key_digest: [u8; 32],
    pub expected_groups: u16,
    pub parsed_meta: ParsedManifestMeta,
    pub entries: Vec<Arc<BlockEntry>>,
    pub superseded: AtomicBool,
    pub total_metadata_bytes: u64,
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
            + std::mem::size_of::<ManifestKey>()
            + 2 * namespace.len()
            + key_bytes
            + entries_bytes) as u64
    }

    /// Returns `true` when every `BlockEntry` in this manifest is `Empty` with zero holds.
    pub fn is_empty_and_unheld(&self) -> bool {
        for entry in &self.entries {
            let st = entry.state.lock();
            if st.tier_state != TierState::Empty || !st.hold_ids.is_empty() {
                return false;
            }
        }
        true
    }
}

/// One lock-striped manifest shard (Lock Level 2).
#[derive(Default)]
pub struct ManifestShard {
    pub map: RwLock<AHashMap<ManifestKey, Arc<BlockManifest>>>,
}

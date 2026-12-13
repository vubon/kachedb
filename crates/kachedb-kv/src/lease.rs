//! Per-lease physical slot holds (`(lease_id, holder_session_id)`) and origin-op tracking (`BR1.4`, `BR3.2`).

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use kachedb_shm::{KvSlabClass, RamSlotRef};
use smallvec::SmallVec;

use crate::manifest::BlockEntry;
use crate::session::{
    AllocSlotReply, HandoffLeaseReply, OP_TERMINAL_CACHE_CAP, ReadGroupLeaseReply,
};

/// Kind of physical slot hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeaseKind {
    Write,
    Read,
}

/// Lease liveness/quarantine status (`BR1.4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuarantineState {
    Active,
    Quarantined,
}

/// Individual per-lease physical hold on a `RamSlot` keyed logically by `(lease_id, holder_session_id)`.
#[derive(Debug, Clone)]
pub struct SlotLease {
    pub lease_id: u64,
    /// Current owning worker session (`to_worker_session_id` after `KVHANDOFF`).
    pub holder_session_id: String,
    /// Current holder's `client_op_id` (`KVHANDOFF`'s `client_op_id` after handoff, or original op_id).
    pub holder_client_op_id: u64,
    /// Session that originally created this lease (`KVALLOC` / `KVLEASE`).
    pub origin_session_id: String,
    /// Original `client_op_id` that created this lease.
    pub origin_client_op_id: u64,
    /// `true` once transferred via `KVHANDOFF`.
    pub handed_off: bool,
    pub namespace: String,
    pub namespace_generation: u64,
    pub slot_ref: RamSlotRef,
    pub slot_generation: u64,
    pub slab_class: KvSlabClass,
    pub lease_kind: LeaseKind,
    pub manifest_gen: Option<u64>,
    pub logical_idx: Option<usize>,
    pub layer_group_id: Option<u16>,
    pub payload_bytes: u32,
    pub crc32: u32,
    /// Target `BlockEntry` for `Read` leases (enables lock-order-safe two-phase release/sweep).
    pub entry: Option<Arc<BlockEntry>>,
    pub expires_at_mono_ms: u64,
    pub quarantine_state: QuarantineState,
}

impl SlotLease {
    pub(crate) fn alloc_reply(&self, now: u64) -> AllocSlotReply {
        AllocSlotReply {
            boot_epoch_id: self.slot_ref.boot_epoch_id,
            arena_id: self.slot_ref.arena_id,
            slot_idx: self.slot_ref.slot_index,
            generation: self.slot_generation,
            lease_id: self.lease_id,
            lease_ttl_ms: self.expires_at_mono_ms.saturating_sub(now),
        }
    }

    pub(crate) fn read_group_reply(&self) -> ReadGroupLeaseReply {
        ReadGroupLeaseReply {
            read_lease_id: self.lease_id,
            arena_id: self.slot_ref.arena_id,
            slot_idx: self.slot_ref.slot_index,
            generation: self.slot_generation,
            layer_group_id: self.layer_group_id.unwrap_or_default(),
            payload_bytes: self.payload_bytes,
            crc32: self.crc32,
        }
    }

    pub(crate) fn handoff_reply(&self, now: u64) -> HandoffLeaseReply {
        HandoffLeaseReply {
            read_lease_id: self.lease_id,
            arena_id: self.slot_ref.arena_id,
            slot_idx: self.slot_ref.slot_index,
            generation: self.slot_generation,
            layer_group_id: self.layer_group_id.unwrap_or_default(),
            payload_bytes: self.payload_bytes,
            crc32: self.crc32,
            remaining_ttl_ms: self.expires_at_mono_ms.saturating_sub(now),
        }
    }
}

/// Centralized lease registry (Lock Level 5 — strictly AFTER ascending `BlockEntry` locks).
#[derive(Default)]
pub struct LeaseTable {
    pub leases: HashMap<u64, SlotLease>,
    /// A committing worker may be reading these slots outside the lease-table lock.
    pub(crate) write_validation_pins: HashSet<u64>,
    /// Independent index `(holder_session_id, holder_client_op_id) -> lease_ids` so `KVRECOVER`
    /// and `KVRELEASE_OP` remain accurate even after `op_table` terminal cache eviction (`> 1,024` ops).
    pub by_holder_op: HashMap<(String, u64), SmallVec<[u64; 4]>>,
    /// Bounded per-origin-session tracking of `origin_client_op_id`s transferred via `KVHANDOFF`
    /// (capped at `OP_TERMINAL_CACHE_CAP` per live session and purged on session death — `NFR2.1`).
    pub handed_off_origins: HashMap<String, BTreeSet<u64>>,
    /// Per-physical-slot count of currently quarantined leases so `tier2_quarantined_bytes`
    /// charges each physical `RamSlot` at most once even when overlapping read leases expire (`C-07`).
    pub quarantined_slot_refs: HashMap<RamSlotRef, u32>,
}

impl LeaseTable {
    pub(crate) fn replay_lease(
        &self,
        id: u64,
        session_id: &str,
        op_id: u64,
        kind: LeaseKind,
        now: u64,
    ) -> Option<&SlotLease> {
        self.leases.get(&id).filter(|lease| {
            lease.holder_session_id == session_id
                && lease.holder_client_op_id == op_id
                && lease.lease_kind == kind
                && lease.quarantine_state == QuarantineState::Active
                && now < lease.expires_at_mono_ms
        })
    }

    pub fn len(&self) -> usize {
        self.leases.len()
    }

    pub fn is_empty(&self) -> bool {
        self.leases.is_empty()
    }

    pub fn insert(&mut self, lease: SlotLease) {
        let key = (lease.holder_session_id.clone(), lease.holder_client_op_id);
        let id = lease.lease_id;
        if lease.quarantine_state == QuarantineState::Quarantined {
            *self
                .quarantined_slot_refs
                .entry(lease.slot_ref)
                .or_insert(0) += 1;
        }
        self.by_holder_op.entry(key).or_default().push(id);
        self.leases.insert(id, lease);
    }

    /// Transitions `lease_id` from `Active` to `Quarantined`.
    ///
    /// Returns `Some((became_first_quarantined_on_slot, slot_ref, slab_class, lease_kind))`
    /// when the lease transitioned from `Active -> Quarantined`, or `None` if missing or
    /// already quarantined.
    pub fn mark_lease_quarantined(
        &mut self,
        lease_id: u64,
    ) -> Option<(bool, RamSlotRef, KvSlabClass, LeaseKind)> {
        let lease = self.leases.get_mut(&lease_id)?;
        if lease.quarantine_state == QuarantineState::Quarantined {
            return None;
        }
        lease.quarantine_state = QuarantineState::Quarantined;
        let slot_ref = lease.slot_ref;
        let slab_class = lease.slab_class;
        let lease_kind = lease.lease_kind;
        let entry = self.quarantined_slot_refs.entry(slot_ref).or_insert(0);
        let first_on_slot = *entry == 0;
        *entry += 1;
        Some((first_on_slot, slot_ref, slab_class, lease_kind))
    }

    /// Removes `lease_id` and returns `(lease, released_last_quarantine_on_slot)`.
    pub fn remove_with_quarantine_release(&mut self, lease_id: u64) -> Option<(SlotLease, bool)> {
        let lease = self.leases.remove(&lease_id)?;
        let key = (lease.holder_session_id.clone(), lease.holder_client_op_id);
        if let Some(ids) = self.by_holder_op.get_mut(&key) {
            if let Some(pos) = ids.iter().position(|&id| id == lease_id) {
                ids.swap_remove(pos);
            }
            if ids.is_empty() {
                self.by_holder_op.remove(&key);
            }
        }
        let mut released_last_quarantine = false;
        if lease.quarantine_state == QuarantineState::Quarantined
            && let Some(cnt) = self.quarantined_slot_refs.get_mut(&lease.slot_ref)
        {
            *cnt = cnt.saturating_sub(1);
            if *cnt == 0 {
                self.quarantined_slot_refs.remove(&lease.slot_ref);
                released_last_quarantine = true;
            }
        }
        Some((lease, released_last_quarantine))
    }

    pub fn remove(&mut self, lease_id: u64) -> Option<SlotLease> {
        self.remove_with_quarantine_release(lease_id)
            .map(|(l, _)| l)
    }

    /// Atomically rebinds `lease_id` from `from_session` to `(to_session, to_client_op_id)`
    /// while preserving `lease_id` and recording `(origin_session, origin_client_op_id)` as handed off.
    pub fn rebind_holder(
        &mut self,
        lease_id: u64,
        to_session_id: &str,
        to_client_op_id: u64,
    ) -> Option<&SlotLease> {
        let (old_holder, old_op, origin_session, origin_op) = {
            let l = self.leases.get(&lease_id)?;
            (
                l.holder_session_id.clone(),
                l.holder_client_op_id,
                l.origin_session_id.clone(),
                l.origin_client_op_id,
            )
        };

        let old_key = (old_holder, old_op);
        if let Some(ids) = self.by_holder_op.get_mut(&old_key) {
            if let Some(pos) = ids.iter().position(|&id| id == lease_id) {
                ids.swap_remove(pos);
            }
            if ids.is_empty() {
                self.by_holder_op.remove(&old_key);
            }
        }

        let new_key = (to_session_id.to_string(), to_client_op_id);
        self.by_holder_op.entry(new_key).or_default().push(lease_id);
        let origin_set = self.handed_off_origins.entry(origin_session).or_default();
        origin_set.insert(origin_op);
        while origin_set.len() > OP_TERMINAL_CACHE_CAP {
            origin_set.pop_first();
        }

        let lease = self.leases.get_mut(&lease_id)?;
        lease.holder_session_id = to_session_id.to_string();
        lease.holder_client_op_id = to_client_op_id;
        lease.handed_off = true;
        Some(lease)
    }

    /// Returns `true` if `(origin_session_id, origin_client_op_id)` was transferred via `KVHANDOFF`.
    pub fn was_origin_handed_off(&self, session_id: &str, client_op_id: u64) -> bool {
        self.handed_off_origins
            .get(session_id)
            .is_some_and(|ops| ops.contains(&client_op_id))
    }

    /// Purges bounded origin-handoff history for a dead session (`NFR2.1`).
    pub fn purge_session(&mut self, session_id: &str) {
        self.handed_off_origins.remove(session_id);
    }

    /// Returns all lease IDs currently held by `(holder_session_id, holder_client_op_id)`.
    pub fn lease_ids_for_holder_op(&self, session_id: &str, client_op_id: u64) -> Vec<u64> {
        self.by_holder_op
            .get(&(session_id.to_string(), client_op_id))
            .map(|v| v.to_vec())
            .unwrap_or_default()
    }
}

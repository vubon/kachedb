//! Tier 2 ↔ Tier 3 single-owner state machine, Clock-LRU eviction, watermark spiller,
//! promotion reserve refill, `KVPREFETCH`, `KVSTATUS`, and `KVADMIN NVME REOPEN` (`C-04`, §3.3–§3.8).

use std::sync::atomic::Ordering;
use std::sync::{Arc, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use ahash::AHashMap;
use kachedb_nvme::{
    AlignedRamSliceMut, AlignedRamSliceRef, NvmeError, NvmeIoErrorKind, NvmeIoFailure,
    NvmeOperationalMode, NvmeReopenError, NvmeSlotHandle, NvmeSubmitError, PromoteCompletion,
    SpillCompletion,
};
use kachedb_shm::{KvArenaError, KvSlabClass, RamSlotRef, SlotAllocationState};
use parking_lot::Mutex;
use smallvec::SmallVec;

use crate::manifest::{
    BlockEntry, BlockEntryState, BlockLocation, BlockManifest, KvBlockTierStatus, ManifestKey,
    NUM_MANIFEST_SHARDS, RamSlotHandle,
};
use crate::orchestrator::{
    KvCoordinatorInner, KvError, MAX_KV_BATCH_ITEMS, PeerCreds, validate_kv_namespace,
};

/// Number of entries inspected per cursor-advancing Clock-LRU scan batch (§3.4).
pub const CLOCK_SCAN_BATCH_K: usize = 64;
/// Number of entries inspected per old-epoch retirement sweep tick (§3.4, `K = 128`).
pub const OLD_EPOCH_SWEEP_BATCH_K: usize = 128;
/// Background coordinator periodic poll interval when idle.
const COORDINATOR_IDLE_POLL: Duration = Duration::from_millis(50);

/// 5-element batch outcome returned by `KVPREFETCH` (`C-03`, §3.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PrefetchReply {
    pub queued: usize,
    pub already_ram: usize,
    pub deduped: usize,
    pub missing: usize,
    pub rejected: usize,
}

/// Uncommitted Tier 2 RAM destination slot owned by an in-flight promotion job (`C-04`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct PromoTicket {
    pub ram_slot_ref: RamSlotRef,
    pub slab_class: KvSlabClass,
    pub ram_dst_gen: u64,
}

/// Collector for detached RAM and NVMe handles that MUST be freed/dropped strictly OUTSIDE
/// `entry.state`, `backend_state`, `lease_table`, and `shard.map` lock scopes (`C-04`, §3.4).
#[derive(Default)]
pub(crate) struct DetachedResources {
    pub ram_published: SmallVec<[RamSlotHandle; 4]>,
    pub ram_writing: SmallVec<[(RamSlotRef, KvSlabClass); 4]>,
    pub nvme_arcs: SmallVec<[Arc<NvmeSlotHandle>; 4]>,
    pub nvme_raw: SmallVec<[NvmeSlotHandle; 4]>,
    retired_clock_entries: SmallVec<[(KvSlabClass, (u64, u16)); 4]>,
    pub backend_tripped: bool,
}

impl DetachedResources {
    /// Releases all detached RAM slots to their owning `ClassSlotAllocator` and drops all
    /// detached `NvmeSlotHandle` / `Arc<NvmeSlotHandle>` values with **zero** entry/backend locks held.
    pub fn reclaim(mut self, inner: &KvCoordinatorInner) {
        for (class, id) in self.retired_clock_entries.drain(..) {
            inner.untrack_clock_entry(class, id);
        }
        if let Some(ref mgr) = inner.arena_mgr {
            for ram in self.ram_published.drain(..) {
                if let Some(arena) = mgr.arena(ram.slot_ref.arena_id) {
                    let _ = arena
                        .allocator
                        .lock()
                        .free_retired_published_slot(ram.slot_ref.slot_index);
                }
            }
            for (slot_ref, _class) in self.ram_writing.drain(..) {
                if let Some(arena) = mgr.arena(slot_ref.arena_id) {
                    let _ = arena.allocator.lock().free_slot(slot_ref.slot_index);
                }
            }
        }
        // Drop NVMe handles strictly outside all locks (`NvmeBackendEpoch::drop` -> `epoch_reaper`).
        drop(self.nvme_raw);
        drop(self.nvme_arcs);

        if self.backend_tripped {
            inner.sync_nvme_reserve_and_retirement();
        }
    }
}

/// Per-class / NVMe Clock-LRU ring with a persistent advancing cursor (`§3.3`, `§3.4`).
///
/// Decoupled from radix `child_count` so internal nodes with live RAM descendants remain
/// evictable/spillable without pinning Tier 2 or Tier 3 capacity.
#[derive(Default)]
pub(crate) struct ClassClockRing {
    entries: Vec<((u64, u16), Weak<BlockEntry>)>,
    positions: AHashMap<(u64, u16), usize>,
    cursor: usize,
}

impl ClassClockRing {
    pub fn push(&mut self, entry: &Arc<BlockEntry>) {
        if self.positions.contains_key(&entry.entry_id) {
            return;
        }
        self.positions.insert(entry.entry_id, self.entries.len());
        self.entries.push((entry.entry_id, Arc::downgrade(entry)));
    }

    fn remove(&mut self, id: (u64, u16)) {
        if let Some(index) = self.positions.remove(&id) {
            self.entries.swap_remove(index);
            if let Some((moved_id, _)) = self.entries.get(index) {
                self.positions.insert(*moved_id, index);
            }
            if self.cursor >= self.entries.len() {
                self.cursor = 0;
            }
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Collects up to `max_k` live `Arc<BlockEntry>` candidates starting at `self.cursor`,
    /// compacting dead `Weak` entries in-place and advancing `self.cursor` across pinned heads.
    pub fn next_batch(&mut self, max_k: usize) -> Vec<Arc<BlockEntry>> {
        let mut out = Vec::with_capacity(max_k.min(self.entries.len()));
        if self.entries.is_empty() || max_k == 0 {
            self.cursor = 0;
            return out;
        }

        let mut inspected_live = 0usize;
        let mut visited = 0usize;
        let initial_len = self.entries.len();

        while !self.entries.is_empty() && inspected_live < max_k && visited < initial_len {
            if self.cursor >= self.entries.len() {
                self.cursor = 0;
            }
            visited += 1;
            let (id, weak) = &self.entries[self.cursor];
            match weak.upgrade() {
                Some(arc) => {
                    out.push(arc);
                    inspected_live += 1;
                    self.cursor += 1;
                    if self.cursor >= self.entries.len() {
                        self.cursor = 0;
                    }
                }
                None => {
                    self.remove(*id);
                }
            }
        }
        out
    }
}

#[derive(Default)]
struct SpillProgress {
    submitted: usize,
    reclaimed: usize,
}

impl SpillProgress {
    fn total(&self) -> usize {
        self.submitted + self.reclaimed
    }
}

pub(crate) fn spawn_coordinator_worker(inner: &Arc<KvCoordinatorInner>) -> Option<JoinHandle<()>> {
    inner.arena_mgr.as_ref()?;
    let weak_inner = Arc::downgrade(inner);
    thread::Builder::new()
        .name("kachedb-kv-tier-coord".to_string())
        .spawn(move || {
            let mut seen_seq = 0u64;
            loop {
                let Some(coord) = weak_inner.upgrade() else {
                    break;
                };
                if coord.shutting_down.load(Ordering::Acquire) {
                    break;
                }

                let more_work = coord.run_maintenance_tick();

                if coord.shutting_down.load(Ordering::Acquire) {
                    break;
                }
                let (ref lock, ref cv) = coord.bg_signal;
                let mut guard = lock.lock();
                if coord.shutting_down.load(Ordering::Acquire) {
                    break;
                }
                if !more_work && *guard == seen_seq {
                    let _ = cv.wait_for(&mut guard, COORDINATOR_IDLE_POLL);
                }
                seen_seq = *guard;
                drop(guard);
                drop(coord);
            }
        })
        .ok()
}

impl KvCoordinatorInner {
    /// The store has retired its active epoch. No completion can publish another disk slot.
    pub(crate) fn detach_nvme_for_shutdown(&self) {
        let tracked = std::mem::take(&mut *self.nvme_ring.lock());
        for batch in tracked.entries.chunks(OLD_EPOCH_SWEEP_BATCH_K) {
            self.detach_obsolete_entries(batch.iter().filter_map(|(_, weak)| weak.upgrade()));
        }
    }

    pub(crate) fn untrack_clock_entry(&self, class: KvSlabClass, id: (u64, u16)) {
        self.class_rings[class.as_u8() as usize].lock().remove(id);
        self.nvme_ring.lock().remove(id);
    }

    /// Returns the dynamic operational `kv_mode` advertised in `KVHELLO` and `INFO kvcache` (§3.8).
    pub fn current_kv_mode(&self) -> &'static str {
        if self.arena_mgr.is_none() {
            return "disabled";
        }
        let Some(ref store) = self.nvme_store else {
            return "ram_only";
        };
        let st = store.backend_state().read();
        match st.mode {
            NvmeOperationalMode::Active if st.active_epoch.is_some() => "nvme",
            NvmeOperationalMode::DisabledDegraded => "disabled_degraded",
            NvmeOperationalMode::RuntimeDegraded | NvmeOperationalMode::Active => {
                "runtime_degraded"
            }
        }
    }

    /// Returns `true` iff Tier 3 NVMe currently has an active epoch.
    #[inline]
    pub fn is_nvme_active(&self) -> bool {
        self.nvme_store
            .as_ref()
            .is_some_and(|s| s.active_epoch().is_some())
    }

    /// Synchronizes per-class `reserve_slots` (`0` when degraded, `configured_reserve_slots` when active)
    /// and schedules the old-epoch retirement sweep when degraded.
    pub(crate) fn sync_nvme_reserve_and_retirement(&self) {
        let active = self.is_nvme_active();
        if let Some(ref mgr) = self.arena_mgr {
            mgr.set_nvme_active(active);
        }
        if !active && self.nvme_store.is_some() {
            for flag in &self.watermark_draining {
                flag.store(false, Ordering::Relaxed);
            }
            self.unproductive_retirement_swept
                .store(0, Ordering::Release);
            self.retirement_pending.store(true, Ordering::Release);
            self.notify_coordinator();
        }
    }

    /// Wakes the background Tier 2/3 coordinator thread cleanly via monotonic sequence bump.
    pub(crate) fn notify_coordinator(&self) {
        let (ref lock, ref cv) = self.bg_signal;
        let mut seq = lock.lock();
        *seq = seq.wrapping_add(1);
        cv.notify_all();
    }

    /// Coalesce failed requests into one free-slot target per class.
    pub(crate) fn request_spill_capacity(&self, class_index: usize, free_slots: u32) {
        self.spill_free_targets[class_index].fetch_max(free_slots, Ordering::Release);
        self.notify_coordinator();
    }

    pub(crate) fn any_class_below_reserve(&self) -> bool {
        let Some(ref mgr) = self.arena_mgr else {
            return false;
        };
        mgr.class_slot_snapshots().into_iter().enumerate().any(
            |(idx, (_, count, free, reserve))| {
                let inflight = self.inflight_spills_by_class[idx].load() as u32;
                count > 0 && reserve > 0 && free.saturating_add(inflight) < reserve
            },
        )
    }

    pub(crate) fn any_class_above_high_watermark(&self) -> bool {
        let Some(ref mgr) = self.arena_mgr else {
            return false;
        };
        let high = u64::from(self.cfg.high_watermark);
        mgr.class_slot_snapshots()
            .into_iter()
            .enumerate()
            .any(|(idx, (used, count, _, _))| {
                let inflight = self.inflight_spills_by_class[idx].load() as u32;
                let eff_used = used.saturating_sub(inflight);
                count > 0 && u64::from(eff_used) * 100 >= u64::from(count) * high
            })
    }

    /// Looks up a non-superseded `BlockManifest` across `key_version = 1` and `key_version = 2`
    /// under a single shard read lock (`ManifestKey::shard_index` depends only on `key_digest[0]`).
    pub(crate) fn lookup_live_manifest_any_version(
        &self,
        namespace: &str,
        namespace_generation: u64,
        key_digest: [u8; 32],
    ) -> Option<Arc<BlockManifest>> {
        let shard_idx = (key_digest[0] as usize) & (NUM_MANIFEST_SHARDS - 1);
        let map = self.shards[shard_idx].map.read();
        let k1 = ManifestKey {
            namespace: namespace.to_string(),
            namespace_generation,
            key_version: 1,
            key_digest,
        };
        if let Some(m) = map.get(&k1)
            && !m.superseded.load(Ordering::Acquire)
        {
            return Some(Arc::clone(m));
        }
        let k2 = ManifestKey {
            namespace: k1.namespace,
            namespace_generation,
            key_version: 2,
            key_digest,
        };
        if let Some(m) = map.get(&k2)
            && !m.superseded.load(Ordering::Acquire)
        {
            return Some(Arc::clone(m));
        }
        None
    }

    /// Single retirement finalizer (`try_finalize_if_retired`, §3.3).
    ///
    /// Detaches superseded or invalid backing slots when their holds and I/O have cleared.
    /// The caller reclaims the detached resources after releasing its locks.
    pub(crate) fn try_finalize_if_retired_into(
        &self,
        entry: &BlockEntry,
        st: &mut BlockEntryState,
        detached: &mut DetachedResources,
    ) {
        let namespace_retired = entry.namespace_retired();
        st.superseded |= namespace_retired;
        let invalid = matches!(st.location, BlockLocation::InvalidRam(_));
        if st.retired_finalized
            || !st.hold_ids.is_empty()
            || st.in_flight_op_id.is_some()
            || (!st.superseded && !invalid)
        {
            return;
        }
        if st.superseded {
            st.retired_finalized = true;
            detached
                .retired_clock_entries
                .push((entry.slab_class, entry.entry_id));
        }
        let prev = std::mem::replace(&mut st.location, BlockLocation::Empty);
        match prev {
            BlockLocation::Ram(ram) | BlockLocation::InvalidRam(ram) => {
                let c = ram.slab_class.as_u8() as usize;
                let stride = ram.slab_class.slot_stride();
                if namespace_retired {
                    self.metrics.namespace_retired_ram_bytes.fetch_add(stride);
                }
                self.metrics.tier2_blocks.fetch_sub_sat(1);
                self.metrics.tier2_bytes.fetch_sub_sat(stride);
                self.metrics.tier2_class_blocks[c].fetch_sub_sat(1);
                self.metrics.tier2_class_bytes[c].fetch_sub_sat(stride);
                if invalid {
                    self.metrics.evictions_ram_total.fetch_add(1);
                    if std::mem::take(&mut st.unleased_promotion) {
                        self.metrics.promotions_unused_evictions.fetch_add(1);
                    }
                }
                detached.ram_published.push(ram);
            }
            BlockLocation::Nvme(nvme_arc) => {
                let disk_stride = nvme_arc.disk_slot_stride();
                if namespace_retired {
                    self.metrics
                        .namespace_retired_nvme_bytes
                        .fetch_add(disk_stride);
                }
                self.metrics.tier3_blocks.fetch_sub_sat(1);
                self.metrics.tier3_bytes.fetch_sub_sat(disk_stride);
                detached.nvme_arcs.push(nvme_arc);
            }
            BlockLocation::Empty
            | BlockLocation::Spilling { .. }
            | BlockLocation::Promoting { .. } => {}
        }
    }

    // ─── Advisory KVSTATUS ────────────────────────────────────────────────────

    /// Executes `KVSTATUS <ns> <logical_key_digest...>` (`C-03`, §3.4).
    ///
    /// Weakest-tier precedence across all `0..G-1` groups:
    /// `MISS` > `NVME` > `PROMOTING` > `RAM` (with `Spilling` reported as `RAM`).
    pub fn kv_status(
        &self,
        namespace: &str,
        logical_key_digests: &[[u8; 32]],
    ) -> Result<Vec<KvBlockTierStatus>, KvError> {
        let _ = self.require_arena_mgr()?;
        validate_kv_namespace(namespace)?;
        if logical_key_digests.len() > MAX_KV_BATCH_ITEMS {
            return Err(KvError::BatchLimitExceeded);
        }

        let active_epoch = self.nvme_store.as_ref().and_then(|s| s.active_epoch());
        let generation = self
            .namespaces
            .get(namespace)
            .map_or(0, |ns| ns.generation());
        let mut out = Vec::with_capacity(logical_key_digests.len());

        for &digest in logical_key_digests {
            let Some(manifest) =
                self.lookup_live_manifest_any_version(namespace, generation, digest)
            else {
                out.push(KvBlockTierStatus::Miss);
                continue;
            };
            let mut status = KvBlockTierStatus::Ram;
            for entry in &manifest.entries {
                let st = entry.state.lock();
                if st.superseded {
                    status = KvBlockTierStatus::Miss;
                    break;
                }
                match st.location {
                    BlockLocation::Empty | BlockLocation::InvalidRam(_) => {
                        status = KvBlockTierStatus::Miss;
                        break;
                    }
                    BlockLocation::Nvme(ref h) => {
                        let epoch_live = active_epoch
                            .as_ref()
                            .is_some_and(|ep| Arc::ptr_eq(ep, h.epoch()));
                        if !epoch_live {
                            status = KvBlockTierStatus::Miss;
                            break;
                        }
                        status = KvBlockTierStatus::Nvme;
                    }
                    BlockLocation::Promoting { ref nvme, .. } => {
                        let epoch_live = active_epoch
                            .as_ref()
                            .is_some_and(|ep| Arc::ptr_eq(ep, nvme.epoch()));
                        if !epoch_live {
                            status = KvBlockTierStatus::Miss;
                            break;
                        }
                        if status == KvBlockTierStatus::Ram {
                            status = KvBlockTierStatus::Promoting;
                        }
                    }
                    BlockLocation::Ram(_) | BlockLocation::Spilling { .. } => {}
                }
            }
            out.push(status);
        }
        Ok(out)
    }

    // ─── Async KVPREFETCH (Tier 3 -> Tier 2) ─────────────────────────────────

    /// Executes `KVPREFETCH <session_id> <ns> <logical_key_digest...>` (`C-03`, §3.4).
    pub fn kv_prefetch(
        self: &Arc<Self>,
        peer: PeerCreds,
        session_id: &str,
        namespace: &str,
        logical_key_digests: &[[u8; 32]],
    ) -> Result<PrefetchReply, KvError> {
        let mgr = self.require_arena_mgr()?;
        let (_, ns) = self.resolve_namespace_session(peer, session_id, namespace)?;
        let generation = ns.generation();
        if logical_key_digests.len() > MAX_KV_BATCH_ITEMS {
            return Err(KvError::BatchLimitExceeded);
        }

        let mut reply = PrefetchReply::default();
        let now_ns = self.now_mono_ns();

        for &digest in logical_key_digests {
            let Some(manifest) =
                self.lookup_live_manifest_any_version(namespace, generation, digest)
            else {
                reply.missing += 1;
                continue;
            };

            let mut block_entries: Vec<Arc<BlockEntry>> = manifest.entries.clone();
            block_entries.sort_by_key(|e| e.entry_id);

            let mut detached = DetachedResources::default();
            struct GroupToPromote {
                entry: Arc<BlockEntry>,
                nvme: Arc<NvmeSlotHandle>,
                ram_slot_ref: RamSlotRef,
                slab_class: KvSlabClass,
                ram_dst_gen: u64,
                op_id: u64,
            }

            enum BlockDecision {
                Missing,
                AlreadyRam,
                Deduped,
                RejectedOom([u32; 3]),
                Submit(Vec<GroupToPromote>),
            }

            let decision = {
                let active = ns.active.read();
                if active.id != generation {
                    reply.missing += 1;
                    continue;
                }
                let mut guards: Vec<_> = block_entries.iter().map(|e| e.state.lock()).collect();
                let mut any_obsolete_promoting = false;

                // Step 1: Under `backend_state.read()` (Lock Level 5), detach any obsolete-epoch
                // `NvmeSlotHandle`s to `Empty` and flag obsolete in-flight `Promoting` ops (`C-04`, §3.3).
                if let Some(ref store) = self.nvme_store {
                    let backend = store.backend_state().read();
                    for st in &mut guards {
                        match st.location {
                            BlockLocation::Nvme(ref h) => {
                                let is_active = backend
                                    .active_epoch
                                    .as_ref()
                                    .is_some_and(|active| Arc::ptr_eq(active, h.epoch()));
                                if !is_active
                                    && let BlockLocation::Nvme(old_h) =
                                        std::mem::replace(&mut st.location, BlockLocation::Empty)
                                {
                                    let disk_stride = old_h.disk_slot_stride();
                                    self.metrics.tier3_blocks.fetch_sub_sat(1);
                                    self.metrics.tier3_bytes.fetch_sub_sat(disk_stride);
                                    self.metrics.nvme_old_epoch_detached.fetch_add(1);
                                    detached.nvme_arcs.push(old_h);
                                }
                            }
                            BlockLocation::Promoting { ref nvme, .. } => {
                                let is_active = backend
                                    .active_epoch
                                    .as_ref()
                                    .is_some_and(|active| Arc::ptr_eq(active, nvme.epoch()));
                                if !is_active {
                                    any_obsolete_promoting = true;
                                }
                            }
                            _ => {}
                        }
                    }
                } else {
                    for st in &mut guards {
                        if matches!(st.location, BlockLocation::Nvme(_))
                            && let BlockLocation::Nvme(old_h) =
                                std::mem::replace(&mut st.location, BlockLocation::Empty)
                        {
                            let disk_stride = old_h.disk_slot_stride();
                            self.metrics.tier3_blocks.fetch_sub_sat(1);
                            self.metrics.tier3_bytes.fetch_sub_sat(disk_stride);
                            self.metrics.nvme_old_epoch_detached.fetch_add(1);
                            detached.nvme_arcs.push(old_h);
                        } else if matches!(st.location, BlockLocation::Promoting { .. }) {
                            any_obsolete_promoting = true;
                        }
                    }
                }

                // Step 2: Mixed-tier classification across `0..G-1` groups.
                let any_empty = any_obsolete_promoting
                    || guards.iter().any(|st| {
                        st.superseded
                            || matches!(
                                st.location,
                                BlockLocation::Empty | BlockLocation::InvalidRam(_)
                            )
                    });
                if any_empty {
                    BlockDecision::Missing
                } else {
                    let mut nvme_indices = SmallVec::<[usize; 4]>::new();
                    let mut any_promoting = false;
                    for (idx, st) in guards.iter_mut().enumerate() {
                        match st.location {
                            BlockLocation::Nvme(_) => {
                                if st.in_flight_op_id.is_some() {
                                    any_promoting = true;
                                } else {
                                    nvme_indices.push(idx);
                                }
                            }
                            BlockLocation::Promoting { .. } => {
                                any_promoting = true;
                            }
                            BlockLocation::Spilling {
                                ref mut cancelled, ..
                            } => {
                                *cancelled = true;
                                block_entries[idx].touch(now_ns);
                            }
                            BlockLocation::Ram(_) => {
                                block_entries[idx].touch(now_ns);
                            }
                            BlockLocation::Empty | BlockLocation::InvalidRam(_) => {}
                        }
                    }

                    if nvme_indices.is_empty() {
                        if any_promoting {
                            BlockDecision::Deduped
                        } else {
                            BlockDecision::AlreadyRam
                        }
                    } else {
                        let mut reserved_ram =
                            SmallVec::<[(usize, RamSlotRef, KvSlabClass, u64); 4]>::new();
                        let mut alloc_failed = false;

                        for &idx in &nvme_indices {
                            let class = block_entries[idx].slab_class;
                            let Some(arena) = mgr.arena_by_class(class) else {
                                alloc_failed = true;
                                break;
                            };
                            match arena.allocator.lock().alloc_for_promotion() {
                                Ok((slot_idx, slot_gen)) => {
                                    reserved_ram.push((
                                        idx,
                                        RamSlotRef {
                                            boot_epoch_id: mgr.boot_epoch_id(),
                                            arena_id: arena.arena_id,
                                            slot_index: slot_idx,
                                        },
                                        class,
                                        slot_gen,
                                    ));
                                }
                                Err(KvArenaError::RamExhausted { .. }) | Err(_) => {
                                    alloc_failed = true;
                                    break;
                                }
                            }
                        }

                        if alloc_failed {
                            for (_, slot_ref, class, _) in reserved_ram {
                                detached.ram_writing.push((slot_ref, class));
                            }
                            let mut needed_by_class = [0; 3];
                            for &idx in &nvme_indices {
                                let class = block_entries[idx].slab_class.as_u8() as usize;
                                needed_by_class[class] += 1;
                            }
                            BlockDecision::RejectedOom(needed_by_class)
                        } else {
                            let mut jobs = Vec::with_capacity(reserved_ram.len());
                            for (idx, ram_slot_ref, slab_class, ram_dst_gen) in reserved_ram {
                                let op_id = self.next_io_op_id.fetch_add(1, Ordering::Relaxed);
                                let st = &mut guards[idx];
                                let BlockLocation::Nvme(nvme_arc) =
                                    std::mem::replace(&mut st.location, BlockLocation::Empty)
                                else {
                                    detached.ram_writing.push((ram_slot_ref, slab_class));
                                    continue;
                                };
                                st.location = BlockLocation::Promoting {
                                    nvme: Arc::clone(&nvme_arc),
                                    op_id,
                                };
                                st.in_flight_op_id = Some(op_id);
                                jobs.push(GroupToPromote {
                                    entry: Arc::clone(&block_entries[idx]),
                                    nvme: nvme_arc,
                                    ram_slot_ref,
                                    slab_class,
                                    ram_dst_gen,
                                    op_id,
                                });
                            }
                            BlockDecision::Submit(jobs)
                        }
                    }
                }
            };

            // Reclaim any detached obsolete NVMe handles or rolled-back RAM slots strictly OUTSIDE locks!
            detached.reclaim(self);

            match decision {
                BlockDecision::Missing => {
                    reply.missing += 1;
                }
                BlockDecision::AlreadyRam => {
                    reply.already_ram += 1;
                }
                BlockDecision::Deduped => {
                    reply.deduped += 1;
                    self.metrics.prefetch_deduped.fetch_add(1);
                }
                BlockDecision::RejectedOom(needed_by_class) => {
                    reply.rejected += 1;
                    self.metrics.promotion_oom_drops.fetch_add(1);
                    for (idx, needed) in needed_by_class.into_iter().enumerate() {
                        if needed > 0 {
                            self.request_spill_capacity(idx, needed);
                        }
                    }
                }
                BlockDecision::Submit(jobs) => {
                    let Some(ref store) = self.nvme_store else {
                        for job in jobs {
                            self.rollback_failed_promote_submit(
                                job.op_id,
                                &job.entry,
                                job.ram_slot_ref,
                                job.slab_class,
                            );
                        }
                        reply.rejected += 1;
                        continue;
                    };

                    let started_at = Instant::now();
                    let mut all_submitted = true;
                    for job in jobs {
                        let Some(arena) = mgr.arena(job.ram_slot_ref.arena_id) else {
                            self.rollback_failed_promote_submit(
                                job.op_id,
                                &job.entry,
                                job.ram_slot_ref,
                                job.slab_class,
                            );
                            all_submitted = false;
                            continue;
                        };
                        let Ok(ptr) = arena.slot_base_ptr(job.ram_slot_ref.slot_index) else {
                            self.rollback_failed_promote_submit(
                                job.op_id,
                                &job.entry,
                                job.ram_slot_ref,
                                job.slab_class,
                            );
                            all_submitted = false;
                            continue;
                        };
                        // SAFETY: `alloc_for_promotion` granted exclusive `Writing` ownership of
                        // `[ptr, ptr + slot_stride)` to `job.op_id` until `complete_promote` or
                        // `rollback_failed_promote_submit` runs.
                        let Ok(ram_dst) = (unsafe {
                            AlignedRamSliceMut::from_raw_parts(
                                ptr,
                                arena.slot_stride as usize,
                                job.entry.group_key_digest,
                            )
                        }) else {
                            self.rollback_failed_promote_submit(
                                job.op_id,
                                &job.entry,
                                job.ram_slot_ref,
                                job.slab_class,
                            );
                            all_submitted = false;
                            continue;
                        };

                        self.inflight_promote_dsts.lock().insert(
                            job.op_id,
                            PromoTicket {
                                ram_slot_ref: job.ram_slot_ref,
                                slab_class: job.slab_class,
                                ram_dst_gen: job.ram_dst_gen,
                            },
                        );

                        let coord_cb = Arc::clone(self);
                        let entry_cb = Arc::clone(&job.entry);
                        let op_id = job.op_id;
                        let submit_res = store.submit_promote_with_start_time(
                            op_id,
                            started_at,
                            &job.nvme,
                            ram_dst,
                            job.ram_dst_gen,
                            Box::new(move |res| {
                                coord_cb.complete_promote(op_id, &entry_cb, res);
                            }),
                        );

                        if let Err(err) = submit_res {
                            let _ = self.inflight_promote_dsts.lock().remove(&op_id);
                            self.rollback_failed_promote_submit(
                                op_id,
                                &job.entry,
                                job.ram_slot_ref,
                                job.slab_class,
                            );
                            if matches!(err, NvmeSubmitError::Degraded) {
                                self.sync_nvme_reserve_and_retirement();
                            }
                            all_submitted = false;
                        }
                    }

                    if all_submitted {
                        reply.queued += 1;
                        self.metrics.prefetch_hints_queued.fetch_add(1);
                    } else {
                        reply.rejected += 1;
                    }
                    if self.any_class_below_reserve() || self.any_class_above_high_watermark() {
                        self.notify_coordinator();
                    }
                }
            }
        }

        Ok(reply)
    }

    fn rollback_failed_promote_submit(
        &self,
        op_id: u64,
        entry: &Arc<BlockEntry>,
        ram_slot_ref: RamSlotRef,
        slab_class: KvSlabClass,
    ) {
        let mut detached = DetachedResources::default();
        detached.ram_writing.push((ram_slot_ref, slab_class));
        {
            // Lock order: `entry.state` (L4) -> `backend_state.read()` (L5) (`§3.3`).
            let active = entry.namespace.active.read();
            let mut st = entry.state.lock();
            st.superseded |= active.id != entry.namespace_generation;
            if st.in_flight_op_id == Some(op_id) {
                st.in_flight_op_id = None;
                if let BlockLocation::Promoting { nvme, op_id: cur } =
                    std::mem::replace(&mut st.location, BlockLocation::Empty)
                {
                    let epoch_still_active = self.nvme_store.as_ref().is_some_and(|store| {
                        let backend = store.backend_state().read();
                        backend
                            .active_epoch
                            .as_ref()
                            .is_some_and(|active| Arc::ptr_eq(active, nvme.epoch()))
                    });
                    if active.id != entry.namespace_generation
                        || (cur == op_id && !st.superseded && epoch_still_active)
                    {
                        st.location = BlockLocation::Nvme(nvme);
                    } else {
                        let disk_stride = nvme.disk_slot_stride();
                        self.metrics.tier3_blocks.fetch_sub_sat(1);
                        self.metrics.tier3_bytes.fetch_sub_sat(disk_stride);
                        if !epoch_still_active && !st.superseded {
                            self.metrics.nvme_old_epoch_detached.fetch_add(1);
                        }
                        detached.nvme_arcs.push(nvme);
                    }
                }
                self.try_finalize_if_retired_into(entry, &mut st, &mut detached);
            }
        }
        detached.reclaim(self);
    }

    fn complete_promote(
        &self,
        op_id: u64,
        entry: &Arc<BlockEntry>,
        res: Result<PromoteCompletion, NvmeIoFailure>,
    ) {
        let Some(ticket) = self.inflight_promote_dsts.lock().remove(&op_id) else {
            return;
        };

        let mut detached = DetachedResources::default();
        let now_ns = self.now_mono_ns();

        {
            let active = entry.namespace.active.read();
            // Lock order: `entry.state` (L4) -> `backend_state.read()` (L5) -> `allocator` (L6) (`§3.3`).
            let mut st = entry.state.lock();
            st.superseded |= active.id != entry.namespace_generation;
            let backend_guard = self.nvme_store.as_ref().map(|s| s.backend_state().read());
            if backend_guard
                .as_ref()
                .is_some_and(|b| b.active_epoch.is_none())
            {
                detached.backend_tripped = true;
            }

            if st.in_flight_op_id != Some(op_id) {
                detached
                    .ram_writing
                    .push((ticket.ram_slot_ref, ticket.slab_class));
            } else {
                st.in_flight_op_id = None;
                match (
                    res,
                    std::mem::replace(&mut st.location, BlockLocation::Empty),
                ) {
                    (_, BlockLocation::Promoting { nvme, .. })
                        if active.id != entry.namespace_generation =>
                    {
                        st.location = BlockLocation::Nvme(nvme);
                        detached
                            .ram_writing
                            .push((ticket.ram_slot_ref, ticket.slab_class));
                    }
                    (
                        Ok(comp),
                        BlockLocation::Promoting {
                            nvme,
                            op_id: cur_op,
                        },
                    ) => {
                        let epoch_still_active = backend_guard
                            .as_ref()
                            .and_then(|b| b.active_epoch.as_ref())
                            .is_some_and(|active| Arc::ptr_eq(active, nvme.epoch()));

                        if cur_op == op_id && !st.superseded && epoch_still_active {
                            let transitioned = self
                                .arena_mgr
                                .as_ref()
                                .and_then(|m| m.arena(ticket.ram_slot_ref.arena_id))
                                .is_some_and(|arena| {
                                    arena
                                        .allocator
                                        .lock()
                                        .transition_state(
                                            ticket.ram_slot_ref.slot_index,
                                            SlotAllocationState::Writing,
                                            SlotAllocationState::PublishedRam,
                                        )
                                        .is_ok()
                                });

                            if transitioned {
                                let disk_stride = nvme.disk_slot_stride();
                                let ram_stride = ticket.slab_class.slot_stride();
                                let c = ticket.slab_class.as_u8() as usize;

                                self.metrics.tier3_blocks.fetch_sub_sat(1);
                                self.metrics.tier3_bytes.fetch_sub_sat(disk_stride);
                                self.metrics.tier2_blocks.fetch_add(1);
                                self.metrics.tier2_bytes.fetch_add(ram_stride);
                                self.metrics.tier2_class_blocks[c].fetch_add(1);
                                self.metrics.tier2_class_bytes[c].fetch_add(ram_stride);
                                self.metrics.promotions_total.fetch_add(1);

                                st.location = BlockLocation::Ram(RamSlotHandle {
                                    slot_ref: ticket.ram_slot_ref,
                                    slab_class: ticket.slab_class,
                                    generation: ticket.ram_dst_gen,
                                    payload_bytes: comp.ram_header.payload_bytes,
                                    crc32: comp.ram_header.crc32,
                                });
                                st.unleased_promotion = true;
                                entry.touch(now_ns);
                                detached.nvme_arcs.push(nvme);
                            } else {
                                st.location = BlockLocation::Nvme(nvme);
                                detached
                                    .ram_writing
                                    .push((ticket.ram_slot_ref, ticket.slab_class));
                            }
                        } else if !epoch_still_active || st.superseded {
                            // Stale epoch or superseded manifest (§3.3): transition `Promoting -> Empty`
                            // and drop obsolete NVMe handle strictly outside all lock scopes!
                            let disk_stride = nvme.disk_slot_stride();
                            self.metrics.tier3_blocks.fetch_sub_sat(1);
                            self.metrics.tier3_bytes.fetch_sub_sat(disk_stride);
                            if !epoch_still_active && !st.superseded {
                                self.metrics.nvme_old_epoch_detached.fetch_add(1);
                            }
                            detached.nvme_arcs.push(nvme);
                            detached
                                .ram_writing
                                .push((ticket.ram_slot_ref, ticket.slab_class));
                        } else {
                            st.location = BlockLocation::Nvme(nvme);
                            detached
                                .ram_writing
                                .push((ticket.ram_slot_ref, ticket.slab_class));
                        }
                    }
                    (Err(_failure), BlockLocation::Promoting { nvme, .. }) => {
                        // Spec §1 & §3.3: On ANY promotion failure (Short Read, Device I/O Error,
                        // CRC/Header mismatch, or EpochInactive), transition `Promoting -> Empty`
                        // and detach the NVMe slot so the engine cleanly recomputes on cache miss.
                        let epoch_still_active = backend_guard
                            .as_ref()
                            .and_then(|b| b.active_epoch.as_ref())
                            .is_some_and(|active| Arc::ptr_eq(active, nvme.epoch()));

                        detached
                            .ram_writing
                            .push((ticket.ram_slot_ref, ticket.slab_class));
                        let disk_stride = nvme.disk_slot_stride();
                        self.metrics.tier3_blocks.fetch_sub_sat(1);
                        self.metrics.tier3_bytes.fetch_sub_sat(disk_stride);
                        if !epoch_still_active {
                            self.metrics.nvme_old_epoch_detached.fetch_add(1);
                        } else if !st.superseded {
                            self.metrics.evictions_nvme_total.fetch_add(1);
                        }
                        detached.nvme_arcs.push(nvme);
                    }
                    (_, other) => {
                        st.location = other;
                        detached
                            .ram_writing
                            .push((ticket.ram_slot_ref, ticket.slab_class));
                    }
                }
                drop(backend_guard);
                self.try_finalize_if_retired_into(entry, &mut st, &mut detached);
            }
        }

        detached.reclaim(self);
    }

    // ─── KVADMIN NVME REOPEN ──────────────────────────────────────────────────

    /// Executes serialized `KVADMIN NVME REOPEN` (`C-03`, `C-04`, §3.4).
    pub fn kv_admin_nvme_reopen(&self) -> Result<u64, KvError> {
        let mgr = self.require_arena_mgr()?;
        let Some(ref store) = self.nvme_store else {
            return Err(KvError::NvmeDisabled);
        };
        mgr.validate_nvme_reserve_capacity()
            .map_err(|_| KvError::NvmeIoError)?;
        match store.reopen() {
            Ok(new_gen) => {
                mgr.set_nvme_active(true);
                self.unproductive_retirement_swept
                    .store(0, Ordering::Release);
                self.retirement_pending.store(false, Ordering::Release);
                self.notify_coordinator();
                Ok(new_gen)
            }
            Err(NvmeReopenError::AlreadyActive) => Err(KvError::NvmeAlreadyActive),
            Err(NvmeReopenError::ReopenInProgress) => Err(KvError::NvmeReopenInProgress),
            Err(NvmeReopenError::DrainingCapacityExceeded { .. }) => {
                Err(KvError::NvmeDrainingCapacityExceeded)
            }
            Err(NvmeReopenError::Io(_) | NvmeReopenError::Shutdown) => Err(KvError::NvmeIoError),
        }
    }

    // ─── RAM-Only / Degraded Eviction & Tier 2 -> Tier 3 Spilling ─────────────

    /// Evicts up to `needed` cold unheld `Ram` slots in `slab_class` directly to `Empty`
    /// using the persistent cursor-advancing Clock-LRU scan (`§3.5`).
    pub(crate) fn evict_ram_for_kvalloc(&self, slab_class: KvSlabClass, needed: usize) -> usize {
        if needed == 0 {
            return 0;
        }
        let ring_idx = slab_class.as_u8() as usize;
        let ring_len = self.class_rings[ring_idx].lock().len();
        if ring_len == 0 {
            return 0;
        }
        let max_batches = ring_len.div_ceil(CLOCK_SCAN_BATCH_K).max(1) * 2;
        let mut evicted = 0usize;

        for _ in 0..max_batches {
            if evicted >= needed {
                break;
            }
            let mut candidates = self.class_rings[ring_idx]
                .lock()
                .next_batch(CLOCK_SCAN_BATCH_K);
            if candidates.is_empty() {
                break;
            }
            candidates.sort_by_cached_key(|entry| !entry.namespace_retired());

            let mut detached = DetachedResources::default();
            let mut batch_evicted = 0usize;
            let mut pinned_seen = 0usize;
            let mut inflight_seen = 0usize;

            for entry in candidates {
                if evicted + batch_evicted >= needed {
                    break;
                }
                let mut st = entry.state.lock();
                if st.superseded || !matches!(st.location, BlockLocation::Ram(_)) {
                    continue;
                }
                if !st.hold_ids.is_empty() {
                    pinned_seen += 1;
                    continue;
                }
                if st.in_flight_op_id.is_some() {
                    inflight_seen += 1;
                    continue;
                }
                if entry.namespace_retired() {
                    st.superseded = true;
                    self.try_finalize_if_retired_into(&entry, &mut st, &mut detached);
                    batch_evicted += 1;
                    continue;
                }
                if entry.clock_ref.swap(false, Ordering::Relaxed) {
                    continue;
                }

                if let BlockLocation::Ram(ram) =
                    std::mem::replace(&mut st.location, BlockLocation::Empty)
                {
                    let c = ram.slab_class.as_u8() as usize;
                    let stride = ram.slab_class.slot_stride();
                    self.metrics.tier2_blocks.fetch_sub_sat(1);
                    self.metrics.tier2_bytes.fetch_sub_sat(stride);
                    self.metrics.tier2_class_blocks[c].fetch_sub_sat(1);
                    self.metrics.tier2_class_bytes[c].fetch_sub_sat(stride);
                    self.metrics.evictions_ram_total.fetch_add(1);
                    if st.unleased_promotion {
                        st.unleased_promotion = false;
                        self.metrics.promotions_unused_evictions.fetch_add(1);
                    }
                    detached.ram_published.push(ram);
                    batch_evicted += 1;
                }
            }

            if batch_evicted == 0 {
                if pinned_seen > 0 {
                    self.metrics.evict_noprogress_pinned.fetch_add(1);
                }
                if inflight_seen > 0 {
                    self.metrics.evict_noprogress_inflight.fetch_add(1);
                }
            }
            evicted += batch_evicted;
            detached.reclaim(self);
        }

        evicted
    }

    /// Evicts one cold unheld `Nvme` slot in `slab_class` (`Nvme -> Empty`) when the Tier 3
    /// segment is full so new spills can make forward progress even when all NVMe blocks are
    /// internal radix nodes with live RAM descendants (§3.4, Milestone 2).
    fn evict_one_nvme_in_class(&self, slab_class: KvSlabClass) -> bool {
        let ring_idx = slab_class.as_u8() as usize;
        let ring_len = self.class_rings[ring_idx].lock().len();
        if ring_len == 0 {
            return false;
        }
        let max_batches = ring_len.div_ceil(CLOCK_SCAN_BATCH_K).max(1) * 2;

        for _ in 0..max_batches {
            let mut candidates = self.class_rings[ring_idx]
                .lock()
                .next_batch(CLOCK_SCAN_BATCH_K);
            if candidates.is_empty() {
                return false;
            }
            candidates.sort_by_cached_key(|entry| !entry.namespace_retired());
            let mut detached = DetachedResources::default();
            let mut inflight_seen = 0usize;
            let mut evicted = false;

            for entry in candidates {
                let mut st = entry.state.lock();
                if st.superseded || !matches!(st.location, BlockLocation::Nvme(_)) {
                    continue;
                }
                if !st.hold_ids.is_empty() {
                    continue;
                }
                if st.in_flight_op_id.is_some() {
                    inflight_seen += 1;
                    continue;
                }
                if entry.namespace_retired() {
                    st.superseded = true;
                    self.try_finalize_if_retired_into(&entry, &mut st, &mut detached);
                    evicted = true;
                    break;
                }
                if entry.clock_ref.swap(false, Ordering::Relaxed) {
                    continue;
                }
                if let BlockLocation::Nvme(nvme_arc) =
                    std::mem::replace(&mut st.location, BlockLocation::Empty)
                {
                    let disk_stride = nvme_arc.disk_slot_stride();
                    self.metrics.tier3_blocks.fetch_sub_sat(1);
                    self.metrics.tier3_bytes.fetch_sub_sat(disk_stride);
                    self.metrics.evictions_nvme_total.fetch_add(1);
                    detached.nvme_arcs.push(nvme_arc);
                    evicted = true;
                    break;
                }
            }

            if !evicted && inflight_seen > 0 {
                self.metrics.evict_noprogress_inflight.fetch_add(1);
            }
            detached.reclaim(self);
            if evicted {
                return true;
            }
        }
        false
    }

    /// Initiates up to `target_spills` asynchronous `Ram -> Spilling` transfers in `slab_class`.
    pub fn submit_spills_for_class(
        self: &Arc<Self>,
        slab_class: KvSlabClass,
        target_spills: usize,
    ) -> usize {
        self.make_ram_available(slab_class, target_spills).submitted
    }

    fn make_ram_available(
        self: &Arc<Self>,
        slab_class: KvSlabClass,
        target_slots: usize,
    ) -> SpillProgress {
        if target_slots == 0 {
            return SpillProgress::default();
        }
        let (Some(mgr), Some(store)) = (self.arena_mgr.as_ref(), self.nvme_store.as_ref()) else {
            return SpillProgress::default();
        };
        if store.active_epoch().is_none() {
            self.sync_nvme_reserve_and_retirement();
            return SpillProgress::default();
        }

        let ring_idx = slab_class.as_u8() as usize;
        let ring_len = self.class_rings[ring_idx].lock().len();
        if ring_len == 0 {
            return SpillProgress::default();
        }
        let max_batches = ring_len.div_ceil(CLOCK_SCAN_BATCH_K).max(1) * 2;
        let mut progress = SpillProgress::default();

        'batches: for _ in 0..max_batches {
            if progress.total() >= target_slots {
                break;
            }
            let candidates = self.class_rings[ring_idx]
                .lock()
                .next_batch(CLOCK_SCAN_BATCH_K);
            if candidates.is_empty() {
                break;
            }

            // Reclaim retired slots in the inspected batch before choosing any live spill source.
            let mut detached = DetachedResources::default();
            for entry in &candidates {
                if progress.total() >= target_slots {
                    break;
                }
                if entry.namespace_retired() {
                    let mut st = entry.state.lock();
                    if matches!(st.location, BlockLocation::Ram(_))
                        && st.hold_ids.is_empty()
                        && st.in_flight_op_id.is_none()
                    {
                        self.try_finalize_if_retired_into(entry, &mut st, &mut detached);
                        progress.reclaimed += 1;
                    }
                }
            }
            detached.reclaim(self);

            let mut batch_submitted = 0usize;
            let mut pinned_seen = 0usize;
            let mut inflight_seen = 0usize;
            let mut queue_full_seen = false;
            let mut stop_batches = false;

            for entry in candidates {
                if progress.total() + batch_submitted >= target_slots {
                    break;
                }

                let eligible = {
                    let st = entry.state.lock();
                    if st.superseded
                        || entry.namespace_retired()
                        || !matches!(st.location, BlockLocation::Ram(_))
                    {
                        false
                    } else if !st.hold_ids.is_empty() {
                        pinned_seen += 1;
                        false
                    } else if st.in_flight_op_id.is_some() {
                        inflight_seen += 1;
                        false
                    } else {
                        !entry.clock_ref.swap(false, Ordering::Relaxed)
                    }
                };
                if !eligible {
                    continue;
                }

                let nvme_dst = match store.allocate_slot(slab_class, entry.payload_bytes) {
                    Ok(h) => h,
                    Err(NvmeError::ClassExhausted(_)) => {
                        if self.evict_one_nvme_in_class(slab_class) {
                            match store.allocate_slot(slab_class, entry.payload_bytes) {
                                Ok(h) => h,
                                Err(_) => {
                                    stop_batches = true;
                                    break;
                                }
                            }
                        } else {
                            stop_batches = true;
                            break;
                        }
                    }
                    Err(NvmeError::Degraded) => {
                        self.sync_nvme_reserve_and_retirement();
                        stop_batches = true;
                        break;
                    }
                    Err(_) => {
                        stop_batches = true;
                        break;
                    }
                };

                let claimed: Option<(u64, RamSlotHandle)> = {
                    let active = entry.namespace.active.read();
                    let mut st = entry.state.lock();
                    if !st.superseded
                        && active.id == entry.namespace_generation
                        && st.hold_ids.is_empty()
                        && st.in_flight_op_id.is_none()
                        && let BlockLocation::Ram(ram) = st.location
                    {
                        let op_id = self.next_io_op_id.fetch_add(1, Ordering::Relaxed);
                        st.location = BlockLocation::Spilling {
                            ram,
                            op_id,
                            cancelled: false,
                        };
                        st.in_flight_op_id = Some(op_id);
                        self.inflight_spills_by_class[ring_idx].fetch_add(1);
                        Some((op_id, ram))
                    } else {
                        None
                    }
                };

                let Some((op_id, ram_handle)) = claimed else {
                    drop(nvme_dst);
                    continue;
                };

                let Some(arena) = mgr.arena(ram_handle.slot_ref.arena_id) else {
                    self.rollback_failed_spill_submit(op_id, &entry, nvme_dst);
                    continue;
                };
                let Ok(ptr) = arena.slot_base_ptr(ram_handle.slot_ref.slot_index) else {
                    self.rollback_failed_spill_submit(op_id, &entry, nvme_dst);
                    continue;
                };
                // SAFETY: `ram_handle` stays pinned in `PublishedRam` until `complete_spill` or
                // `rollback_failed_spill_submit` clears `in_flight_op_id == Some(op_id)`.
                let Ok(ram_src) = (unsafe {
                    AlignedRamSliceRef::from_raw_parts(
                        ptr.cast_const(),
                        arena.slot_stride as usize,
                        ram_handle.generation,
                        entry.group_key_digest,
                        ram_handle.payload_bytes,
                    )
                }) else {
                    self.rollback_failed_spill_submit(op_id, &entry, nvme_dst);
                    continue;
                };

                let dst_cell: Arc<Mutex<Option<NvmeSlotHandle>>> =
                    Arc::new(Mutex::new(Some(nvme_dst)));
                let dst_cell_cb = Arc::clone(&dst_cell);
                let coord_cb = Arc::clone(self);
                let entry_cb = Arc::clone(&entry);

                let submit_res = {
                    let dst_guard = dst_cell.lock();
                    if let Some(ref dst_ref) = *dst_guard {
                        store.submit_spill(
                            op_id,
                            ram_src,
                            dst_ref,
                            Box::new(move |res| {
                                if let Some(h) = dst_cell_cb.lock().take() {
                                    coord_cb.complete_spill(op_id, &entry_cb, h, res);
                                }
                            }),
                        )
                    } else {
                        Err(NvmeSubmitError::InvalidArgument("missing dst".into()))
                    }
                };

                match submit_res {
                    Ok(()) => {
                        batch_submitted += 1;
                    }
                    Err(err) => {
                        if let Some(h) = dst_cell.lock().take() {
                            self.rollback_failed_spill_submit(op_id, &entry, h);
                        }
                        match err {
                            NvmeSubmitError::QueueFull | NvmeSubmitError::InflightBytesExceeded => {
                                queue_full_seen = true;
                            }
                            NvmeSubmitError::Degraded => {
                                self.sync_nvme_reserve_and_retirement();
                            }
                            _ => {}
                        }
                        stop_batches = true;
                        break;
                    }
                }
            }

            if batch_submitted == 0 {
                if pinned_seen > 0 {
                    self.metrics.evict_noprogress_pinned.fetch_add(1);
                }
                if inflight_seen > 0 {
                    self.metrics.evict_noprogress_inflight.fetch_add(1);
                }
                if queue_full_seen {
                    self.metrics.evict_noprogress_queue_full.fetch_add(1);
                }
            }
            progress.submitted += batch_submitted;
            if stop_batches {
                break 'batches;
            }
        }

        progress
    }

    fn rollback_failed_spill_submit(
        &self,
        op_id: u64,
        entry: &Arc<BlockEntry>,
        nvme_dst: NvmeSlotHandle,
    ) {
        let mut detached = DetachedResources::default();
        detached.nvme_raw.push(nvme_dst);
        let c = entry.slab_class.as_u8() as usize;
        {
            let mut st = entry.state.lock();
            if st.in_flight_op_id == Some(op_id) {
                st.in_flight_op_id = None;
                self.inflight_spills_by_class[c].fetch_sub_sat(1);
                if let BlockLocation::Spilling { ram, .. } = st.location {
                    st.location = BlockLocation::Ram(ram);
                }
                self.try_finalize_if_retired_into(entry, &mut st, &mut detached);
            }
        }
        detached.reclaim(self);
    }

    fn complete_spill(
        &self,
        op_id: u64,
        entry: &Arc<BlockEntry>,
        mut nvme_dst: NvmeSlotHandle,
        res: Result<SpillCompletion, NvmeIoFailure>,
    ) {
        let mut detached = DetachedResources::default();
        let Some(ref store) = self.nvme_store else {
            detached.nvme_raw.push(nvme_dst);
            detached.reclaim(self);
            return;
        };

        // Register in `nvme_ring` BEFORE acquiring `entry.state` so zero locks nest and every
        // published `BlockLocation::Nvme` entry is guaranteed reachable by old-epoch retirement!
        if res.is_ok() && !entry.ever_in_nvme_ring.swap(true, Ordering::AcqRel) {
            self.nvme_ring.lock().push(entry);
        }

        let entry_class_idx = entry.slab_class.as_u8() as usize;
        let mut reverted_to_ram = false;

        {
            let active = entry.namespace.active.read();
            // Lock order: `entry.state` (L4) -> `backend_state.read()` (L5) (`C-04`, §3.3).
            let mut st = entry.state.lock();
            st.superseded |= active.id != entry.namespace_generation;
            let backend = store.backend_state().read();

            if st.in_flight_op_id != Some(op_id) {
                detached.nvme_raw.push(nvme_dst);
            } else {
                st.in_flight_op_id = None;
                self.inflight_spills_by_class[entry_class_idx].fetch_sub_sat(1);

                let epoch_still_active = backend
                    .active_epoch
                    .as_ref()
                    .is_some_and(|active| Arc::ptr_eq(active, nvme_dst.epoch()));
                if backend.active_epoch.is_none() {
                    detached.backend_tripped = true;
                }

                match (
                    res,
                    std::mem::replace(&mut st.location, BlockLocation::Empty),
                ) {
                    (
                        Ok(comp),
                        BlockLocation::Spilling {
                            ram,
                            op_id: cur_op,
                            cancelled,
                        },
                    ) if cur_op == op_id => {
                        if !cancelled
                            && !st.superseded
                            && st.hold_ids.is_empty()
                            && epoch_still_active
                        {
                            nvme_dst.set_crc32(comp.nvme_crc32);
                            let disk_stride = nvme_dst.disk_slot_stride();
                            let ram_stride = ram.slab_class.slot_stride();
                            let c = ram.slab_class.as_u8() as usize;

                            self.metrics.tier2_blocks.fetch_sub_sat(1);
                            self.metrics.tier2_bytes.fetch_sub_sat(ram_stride);
                            self.metrics.tier2_class_blocks[c].fetch_sub_sat(1);
                            self.metrics.tier2_class_bytes[c].fetch_sub_sat(ram_stride);
                            self.metrics.tier3_blocks.fetch_add(1);
                            self.metrics.tier3_bytes.fetch_add(disk_stride);
                            self.metrics.spills_total.fetch_add(1);
                            if st.unleased_promotion {
                                st.unleased_promotion = false;
                                self.metrics.promotions_unused_evictions.fetch_add(1);
                            }

                            st.location = BlockLocation::Nvme(Arc::new(nvme_dst));
                            detached.ram_published.push(ram);
                        } else {
                            // Cancelled by mid-spill reader hit, supersede, or backend epoch trip!
                            st.location = BlockLocation::Ram(ram);
                            self.metrics.spills_cancelled_total.fetch_add(1);
                            detached.nvme_raw.push(nvme_dst);
                            reverted_to_ram = true;
                        }
                    }
                    (Err(failure), BlockLocation::Spilling { ram, .. }) => {
                        // Keep existing holders safe, but never publish an invalid frame again.
                        st.location = if failure.kind == NvmeIoErrorKind::InvalidSourceFrame {
                            BlockLocation::InvalidRam(ram)
                        } else {
                            BlockLocation::Ram(ram)
                        };
                        detached.nvme_raw.push(nvme_dst);
                        reverted_to_ram = true;
                    }
                    (_, other) => {
                        st.location = other;
                        detached.nvme_raw.push(nvme_dst);
                    }
                }
                drop(backend);
                self.try_finalize_if_retired_into(entry, &mut st, &mut detached);
            }
        }

        detached.reclaim(self);
        if reverted_to_ram
            && self.is_nvme_active()
            && (self.any_class_below_reserve() || self.any_class_above_high_watermark())
        {
            self.notify_coordinator();
        }
    }

    // ─── Bounded Old-Epoch Retirement & Maintenance Ticks ────────────────────

    /// Scans up to `max_entries` (`128` by default) entries in `nvme_ring` via its persistent
    /// advancing cursor, detaching any obsolete `NvmeSlotHandle` whose `backend_gen` does not
    /// match `active_epoch` (`§3.3`, `§3.4`).
    ///
    /// Returns `(inspected_entries, detached_entries)` and guarantees full coverage even when a
    /// single manifest shard holds thousands of entries!
    pub fn run_old_epoch_retirement_sweep(&self, max_entries: usize) -> (usize, usize) {
        let (inspected, detached, _) = self.run_old_epoch_retirement_sweep_inner(max_entries);
        (inspected, detached)
    }

    fn run_old_epoch_retirement_sweep_inner(&self, max_entries: usize) -> (usize, usize, usize) {
        if max_entries == 0 || self.arena_mgr.is_none() {
            return (0, 0, 0);
        }
        let (candidates, ring_len) = {
            let mut ring = self.nvme_ring.lock();
            let batch = ring.next_batch(max_entries);
            (batch, ring.len())
        };
        if candidates.is_empty() {
            return (0, 0, 0);
        }

        let inspected = candidates.len();
        (
            inspected,
            self.detach_obsolete_entries(candidates),
            ring_len,
        )
    }

    fn detach_obsolete_entries(
        &self,
        candidates: impl IntoIterator<Item = Arc<BlockEntry>>,
    ) -> usize {
        let mut detached_count = 0usize;
        let mut detached = DetachedResources::default();

        for entry in candidates {
            // Lock order: `entry.state` (L4) -> `backend_state.read()` (L5) (`§3.3`).
            let mut st = entry.state.lock();
            if !matches!(st.location, BlockLocation::Nvme(_)) {
                continue;
            }
            let obsolete = if let Some(ref store) = self.nvme_store {
                let backend = store.backend_state().read();
                match st.location {
                    BlockLocation::Nvme(ref h) => !backend
                        .active_epoch
                        .as_ref()
                        .is_some_and(|active| Arc::ptr_eq(active, h.epoch())),
                    _ => false,
                }
            } else {
                true
            };
            if obsolete && entry.namespace_retired() {
                self.try_finalize_if_retired_into(&entry, &mut st, &mut detached);
                detached_count += 1;
            } else if obsolete
                && let BlockLocation::Nvme(old_h) =
                    std::mem::replace(&mut st.location, BlockLocation::Empty)
            {
                let disk_stride = old_h.disk_slot_stride();
                self.metrics.tier3_blocks.fetch_sub_sat(1);
                self.metrics.tier3_bytes.fetch_sub_sat(disk_stride);
                self.metrics.nvme_old_epoch_detached.fetch_add(1);
                detached.nvme_arcs.push(old_h);
                detached_count += 1;
                self.try_finalize_if_retired_into(&entry, &mut st, &mut detached);
            }
        }

        detached.reclaim(self);
        detached_count
    }

    /// Runs one coordinator maintenance cycle:
    /// 1. Synchronizes `reserve_slots` if NVMe degraded.
    /// 2. Runs bounded old-epoch retirement sweep (`K = 128`) over `nvme_ring` without busy-spin.
    /// 3. High-priority promotion-reserve refill (`effective_free < reserve_slots`).
    /// 4. Hysteresis watermark spilling (`high_watermark -> low_watermark` accounting for in-flight spills).
    ///
    /// Returns `true` if additional immediate background work remains.
    pub fn run_maintenance_tick(self: &Arc<Self>) -> bool {
        let Some(ref mgr) = self.arena_mgr else {
            return false;
        };

        let mut more_work = self.run_namespace_retirement_tick();
        let nvme_active = self.is_nvme_active();
        mgr.set_nvme_active(nvme_active);

        if let Some(ref store) = self.nvme_store {
            let draining_bytes = store.metrics_snapshot().kv_nvme_draining_disk_bytes;
            if draining_bytes > 0 || self.retirement_pending.load(Ordering::Acquire) {
                let (inspected, detached, ring_len) =
                    self.run_old_epoch_retirement_sweep_inner(OLD_EPOCH_SWEEP_BATCH_K);
                if detached > 0 {
                    self.unproductive_retirement_swept
                        .store(0, Ordering::Relaxed);
                    more_work = true;
                } else {
                    let prev = self
                        .unproductive_retirement_swept
                        .fetch_add(inspected, Ordering::Relaxed);
                    let swept_total = prev.saturating_add(inspected);
                    if ring_len > 0 && swept_total < ring_len {
                        more_work = true;
                    } else {
                        // Full revolution of `nvme_ring` found zero obsolete `Nvme` handles:
                        // clear `retirement_pending` and yield (`50ms` poll) while any in-flight
                        // `PromoteJob` or `epoch_reaper` unlink finishes draining!
                        self.retirement_pending.store(false, Ordering::Release);
                    }
                }
            } else {
                self.unproductive_retirement_swept
                    .store(0, Ordering::Relaxed);
            }
        }

        if !nvme_active {
            return more_work;
        }

        // Priority 1: Refill the promotion reserve and satisfy demand from failed allocations.
        // Take the targets before reading free space so concurrent requests remain recorded.
        let targets = self
            .spill_free_targets
            .each_ref()
            .map(|target| target.swap(0, Ordering::AcqRel));
        let snapshots_p1 = mgr.class_slot_snapshots();
        for (idx, &(_used, count, free, reserve)) in snapshots_p1.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let requested = targets[idx].min(count);
            if free < requested {
                self.spill_free_targets[idx].fetch_max(requested, Ordering::Release);
            }
            let target = reserve.max(requested);
            let inflight = self.inflight_spills_by_class[idx].load() as u32;
            let eff_free = free.saturating_add(inflight);
            if eff_free >= target {
                continue;
            }
            if let Ok(class) = KvSlabClass::try_from(idx as u8) {
                let deficit = (target - eff_free) as usize;
                let progress = self.make_ram_available(class, deficit.min(CLOCK_SCAN_BATCH_K));
                if progress.total() > 0 && progress.total() < deficit {
                    more_work = true;
                }
            }
        }

        // Priority 2: Watermark spilling (`high_watermark` -> `low_watermark`, §3.5),
        // re-reading snapshots after Priority 1 and subtracting in-flight spills so Tier 2 RAM
        // stops cleanly at `low_watermark` instead of overspilling to `0%`!
        let snapshots_p2 = mgr.class_slot_snapshots();
        let high = u64::from(self.cfg.high_watermark);
        let low = u64::from(self.cfg.low_watermark);
        for (idx, &(used, count, _free, _reserve)) in snapshots_p2.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let inflight = self.inflight_spills_by_class[idx].load() as u32;
            let eff_used = used.saturating_sub(inflight);
            let target_used = ((u64::from(count) * low) / 100) as u32;

            if u64::from(eff_used) * 100 >= u64::from(count) * high {
                self.watermark_draining[idx].store(true, Ordering::Relaxed);
            }
            if eff_used <= target_used {
                self.watermark_draining[idx].store(false, Ordering::Relaxed);
                continue;
            }
            if self.watermark_draining[idx].load(Ordering::Relaxed)
                && let Ok(class) = KvSlabClass::try_from(idx as u8)
            {
                let to_spill = (eff_used - target_used) as usize;
                let progress = self.make_ram_available(class, to_spill.min(CLOCK_SCAN_BATCH_K));
                let new_eff_used = used
                    .saturating_sub(progress.reclaimed as u32)
                    .saturating_sub(self.inflight_spills_by_class[idx].load() as u32);
                if new_eff_used <= target_used {
                    self.watermark_draining[idx].store(false, Ordering::Relaxed);
                } else if progress.total() > 0 {
                    more_work = true;
                }
            }
        }

        more_work
    }
}

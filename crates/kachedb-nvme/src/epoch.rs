//! Multi-epoch NVMe backend ownership (`NvmeBackendEpoch`), per-slot `Reserved → Writing → Ready`
//! state machine (`NvmeSlotHandle`), `Weak`-tracked `draining_epochs`, and lock-free `Drop` ->
//! `epoch_reaper` handoff (`C-04`, §3.4).

use std::fs::File;
use std::os::fd::{AsRawFd, RawFd};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use crossbeam_channel::Sender;
use kachedb_shm::KvSlabClass;
use parking_lot::Mutex;

use crate::backend::NvmeBackendKind;
use crate::error::{NvmeError, NvmeSubmitError};

/// Operational state of the Tier 3 NVMe store (`C-04`, §3.8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NvmeOperationalMode {
    Active,
    DisabledDegraded,
    RuntimeDegraded,
}

/// Lifecycle phase of an individual NVMe slot inside an [`NvmeSegment`].
///
/// Enforces exclusive `Reserved → Writing → Ready` transitions and prevents
/// returning `slot_index` to `free_list` while any worker I/O is still in flight.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NvmeSlotPhase {
    /// Unallocated and present on `free_list`.
    Free,
    /// Freshly allocated to a live [`NvmeSlotHandle`]; eligible for one `submit_spill`.
    Reserved,
    /// Claimed by `submit_spill`; background write is queued or executing on an I/O worker.
    Writing,
    /// Spill completed on disk with verified `crc32`; eligible for `submit_promote`.
    Ready { crc32: u32, active_promotes: u32 },
    /// Spill failed on disk; ineligible for further spill or promote until freed.
    Failed,
}

#[derive(Debug, Clone, Copy)]
struct SlotMeta {
    generation: u64,
    phase: NvmeSlotPhase,
    handle_alive: bool,
}

impl Default for SlotMeta {
    fn default() -> Self {
        Self {
            generation: 0,
            phase: NvmeSlotPhase::Free,
            handle_alive: false,
        }
    }
}

/// Lock-free cleanup job enqueued by [`NvmeBackendEpoch::drop`] for the dedicated `epoch_reaper` thread.
pub struct ReapEpochJob {
    pub backend_gen: u64,
    pub files: Vec<(File, PathBuf)>,
    pub reserved_disk_bytes: u64,
}

/// Per-class slot allocator and per-slot I/O state table inside one [`NvmeBackendEpoch`] (Lock Level 6).
#[derive(Debug)]
pub struct NvmeSlotAllocator {
    class: KvSlabClass,
    slot_count: u32,
    free_list: Vec<u32>,
    slots: Vec<SlotMeta>,
    next_generation: u64,
}

impl NvmeSlotAllocator {
    pub fn new(class: KvSlabClass, slot_count: u32, initial_gen_base: u64) -> Self {
        let mut free_list = Vec::with_capacity(slot_count as usize);
        // Pop from end so slot 0 allocates first (deterministic tests).
        for idx in (0..slot_count).rev() {
            free_list.push(idx);
        }
        Self {
            class,
            slot_count,
            free_list,
            slots: vec![SlotMeta::default(); slot_count as usize],
            next_generation: initial_gen_base.max(1),
        }
    }

    pub fn slot_count(&self) -> u32 {
        self.slot_count
    }

    pub fn free_slots(&self) -> u32 {
        self.free_list.len() as u32
    }

    pub fn used_slots(&self) -> u32 {
        self.slot_count.saturating_sub(self.free_list.len() as u32)
    }

    /// Allocates one slot in `Reserved` state with a fresh strictly-monotonic 64-bit generation.
    pub fn allocate(&mut self) -> Result<(u32, u64), NvmeError> {
        let slot_index = self
            .free_list
            .pop()
            .ok_or_else(|| NvmeError::ClassExhausted(self.class.as_u8()))?;
        let generation = self.next_generation;
        self.next_generation = self.next_generation.saturating_add(1).max(1);
        if let Some(meta) = self.slots.get_mut(slot_index as usize) {
            *meta = SlotMeta {
                generation,
                phase: NvmeSlotPhase::Reserved,
                handle_alive: true,
            };
        }
        Ok((slot_index, generation))
    }

    /// Atomically transitions `Reserved -> Writing` before enqueuing a `SpillJob`.
    pub fn begin_spill(&mut self, slot_index: u32, generation: u64) -> Result<(), NvmeSubmitError> {
        let meta = self.slots.get_mut(slot_index as usize).ok_or_else(|| {
            NvmeSubmitError::InvalidSlotState(format!("slot {slot_index} out of bounds"))
        })?;
        if meta.generation != generation || !meta.handle_alive {
            return Err(NvmeSubmitError::InvalidSlotState(format!(
                "slot {slot_index} generation/liveness mismatch for spill"
            )));
        }
        match meta.phase {
            NvmeSlotPhase::Reserved => {
                meta.phase = NvmeSlotPhase::Writing;
                Ok(())
            }
            other => Err(NvmeSubmitError::InvalidSlotState(format!(
                "spill requires Reserved slot state, found {other:?}"
            ))),
        }
    }

    /// Rolls back `Writing -> Reserved` (or frees if handle already dropped) when synchronous
    /// queue/byte-cap admission rejects a spill before any worker receives it.
    pub fn abort_spill_submission(&mut self, slot_index: u32, generation: u64) {
        let Some(meta) = self.slots.get_mut(slot_index as usize) else {
            return;
        };
        if meta.generation != generation || meta.phase != NvmeSlotPhase::Writing {
            return;
        }
        if meta.handle_alive {
            meta.phase = NvmeSlotPhase::Reserved;
        } else {
            meta.phase = NvmeSlotPhase::Free;
            self.free_list.push(slot_index);
        }
    }

    /// Completes an in-flight `Writing` slot on the I/O worker thread.
    ///
    /// If the owning `NvmeSlotHandle` was dropped while the write was in flight, returns
    /// `slot_index` to `free_list` now that no worker touches the disk offset anymore.
    pub fn finish_spill(&mut self, slot_index: u32, generation: u64, ok_crc32: Option<u32>) {
        let Some(meta) = self.slots.get_mut(slot_index as usize) else {
            return;
        };
        if meta.generation != generation || meta.phase != NvmeSlotPhase::Writing {
            return;
        }
        if !meta.handle_alive {
            meta.phase = NvmeSlotPhase::Free;
            self.free_list.push(slot_index);
            return;
        }
        meta.phase = match ok_crc32 {
            Some(crc32) => NvmeSlotPhase::Ready {
                crc32,
                active_promotes: 0,
            },
            None => NvmeSlotPhase::Failed,
        };
    }

    /// Atomically verifies `Ready` state and increments `active_promotes` before enqueuing a `PromoteJob`.
    /// Returns the expected NVMe `KVB1` CRC32 recorded when the spill completed.
    pub fn begin_promote(
        &mut self,
        slot_index: u32,
        generation: u64,
    ) -> Result<u32, NvmeSubmitError> {
        let meta = self.slots.get_mut(slot_index as usize).ok_or_else(|| {
            NvmeSubmitError::InvalidSlotState(format!("slot {slot_index} out of bounds"))
        })?;
        if meta.generation != generation || !meta.handle_alive {
            return Err(NvmeSubmitError::InvalidSlotState(format!(
                "slot {slot_index} generation/liveness mismatch for promote"
            )));
        }
        match meta.phase {
            NvmeSlotPhase::Ready {
                crc32,
                ref mut active_promotes,
            } => {
                *active_promotes = active_promotes.checked_add(1).ok_or_else(|| {
                    NvmeSubmitError::InvalidSlotState("active_promotes overflow".into())
                })?;
                Ok(crc32)
            }
            other => Err(NvmeSubmitError::InvalidSlotState(format!(
                "promote requires Ready slot state, found {other:?}"
            ))),
        }
    }

    /// Decrements `active_promotes` when a promotion completes (or synchronous queue send fails).
    /// Reclaims `slot_index` to `free_list` if the handle was dropped while this promote ran.
    pub fn finish_promote(&mut self, slot_index: u32, generation: u64) {
        let Some(meta) = self.slots.get_mut(slot_index as usize) else {
            return;
        };
        if meta.generation != generation {
            return;
        }
        if let NvmeSlotPhase::Ready {
            ref mut active_promotes,
            ..
        } = meta.phase
        {
            *active_promotes = active_promotes.saturating_sub(1);
            if *active_promotes == 0 && !meta.handle_alive {
                meta.phase = NvmeSlotPhase::Free;
                self.free_list.push(slot_index);
            }
        }
    }

    /// Marks the handle for `(slot_index, generation)` dead.
    ///
    /// Pushes `slot_index` onto `free_list` immediately ONLY when no spill or promote worker
    /// is currently in flight on this slot; otherwise the completing worker reclaims it.
    pub fn release_handle(&mut self, slot_index: u32, generation: u64) -> bool {
        let Some(meta) = self.slots.get_mut(slot_index as usize) else {
            return false;
        };
        if meta.generation != generation || !meta.handle_alive {
            return false;
        }
        meta.handle_alive = false;
        let can_free_now = matches!(
            meta.phase,
            NvmeSlotPhase::Reserved
                | NvmeSlotPhase::Failed
                | NvmeSlotPhase::Ready {
                    active_promotes: 0,
                    ..
                }
        );
        if can_free_now {
            meta.phase = NvmeSlotPhase::Free;
            self.free_list.push(slot_index);
        }
        true
    }

    /// Returns the current lifecycle phase of `(slot_index, generation)` if valid.
    pub fn slot_phase(&self, slot_index: u32, generation: u64) -> Option<NvmeSlotPhase> {
        let meta = self.slots.get(slot_index as usize)?;
        if meta.generation == generation {
            Some(meta.phase)
        } else {
            None
        }
    }
}

/// One preallocated per-class NVMe segment file owned by an [`NvmeBackendEpoch`].
pub struct NvmeSegment {
    pub class: KvSlabClass,
    pub path: PathBuf,
    pub slot_count: u32,
    pub disk_slot_stride: u64,
    pub total_bytes: u64,
    pub allocator: Mutex<NvmeSlotAllocator>,
    raw_fd: RawFd,
    file: Option<File>,
}

impl NvmeSegment {
    pub fn new(
        class: KvSlabClass,
        file: File,
        path: PathBuf,
        slot_count: u32,
        disk_slot_stride: u64,
        total_bytes: u64,
        initial_gen_base: u64,
    ) -> Self {
        let raw_fd = file.as_raw_fd();
        Self {
            class,
            path,
            slot_count,
            disk_slot_stride,
            total_bytes,
            allocator: Mutex::new(NvmeSlotAllocator::new(class, slot_count, initial_gen_base)),
            raw_fd,
            file: Some(file),
        }
    }

    #[inline]
    pub fn raw_fd(&self) -> RawFd {
        self.raw_fd
    }

    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Computes the byte offset in this segment for `slot_index`.
    #[inline]
    pub fn slot_offset(&self, slot_index: u32) -> Result<u64, NvmeError> {
        if slot_index >= self.slot_count {
            return Err(NvmeError::InvalidSlotIndex {
                class: self.class.as_u8(),
                slot_index,
            });
        }
        Ok(u64::from(slot_index) * self.disk_slot_stride)
    }

    fn take_file_for_reap(&mut self) -> Option<(File, PathBuf)> {
        self.file.take().map(|f| (f, self.path.clone()))
    }
}

/// Immutable per-generation Tier 3 NVMe epoch (`backend_gen >= 1`).
///
/// # Lock-Free `Drop` Invariant (`C-04`, §3.4)
/// Dropping the final `Arc<NvmeBackendEpoch>` NEVER acquires `backend_state` and NEVER
/// closes or unlinks files inline. Instead it sends a [`ReapEpochJob`] over the unbounded
/// MPSC channel to the dedicated `epoch_reaper` worker thread, eliminating any possibility
/// of read→write self-deadlock on `backend_state`.
pub struct NvmeBackendEpoch {
    store_instance_id: u64,
    pub backend_gen: u64,
    pub boot_epoch_id: u64,
    pub mem_align: usize,
    pub file_align: usize,
    pub backend_kind: NvmeBackendKind,
    pub allocated_disk_bytes: u64,
    segments: [Option<NvmeSegment>; 3],
    reaper_tx: Sender<ReapEpochJob>,
    live_handles: AtomicU64,
}

impl std::fmt::Debug for NvmeBackendEpoch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NvmeBackendEpoch")
            .field("store_instance_id", &self.store_instance_id)
            .field("backend_gen", &self.backend_gen)
            .field("boot_epoch_id", &self.boot_epoch_id)
            .field("mem_align", &self.mem_align)
            .field("file_align", &self.file_align)
            .field("backend_kind", &self.backend_kind)
            .field("allocated_disk_bytes", &self.allocated_disk_bytes)
            .field("live_handles", &self.live_handles.load(Ordering::Relaxed))
            .finish()
    }
}

impl NvmeBackendEpoch {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        store_instance_id: u64,
        backend_gen: u64,
        boot_epoch_id: u64,
        mem_align: usize,
        file_align: usize,
        backend_kind: NvmeBackendKind,
        allocated_disk_bytes: u64,
        segments: [Option<NvmeSegment>; 3],
        reaper_tx: Sender<ReapEpochJob>,
    ) -> Self {
        Self {
            store_instance_id,
            backend_gen,
            boot_epoch_id,
            mem_align,
            file_align,
            backend_kind,
            allocated_disk_bytes,
            segments,
            reaper_tx,
            live_handles: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn store_instance_id(&self) -> u64 {
        self.store_instance_id
    }

    #[inline]
    pub fn segment(&self, class: KvSlabClass) -> Option<&NvmeSegment> {
        self.segments
            .get(class.as_u8() as usize)
            .and_then(Option::as_ref)
    }

    /// Returns paths of all enabled segments in this epoch.
    pub fn segment_paths(&self) -> Vec<PathBuf> {
        self.segments
            .iter()
            .filter_map(|s| s.as_ref().map(|seg| seg.path.clone()))
            .collect()
    }

    /// Number of currently live [`NvmeSlotHandle`]s pinned to this epoch.
    #[inline]
    pub fn live_handle_count(&self) -> u64 {
        self.live_handles.load(Ordering::Relaxed)
    }

    /// Allocates one slot in `size_class` with a fresh 64-bit generation (`C-04`).
    pub fn allocate(
        self: &Arc<Self>,
        size_class: KvSlabClass,
        payload_bytes: u32,
    ) -> Result<NvmeSlotHandle, NvmeError> {
        if payload_bytes == 0 || payload_bytes > size_class.max_payload() {
            return Err(NvmeError::PayloadExceedsClassMax {
                payload_bytes,
                max_payload: size_class.max_payload(),
            });
        }
        let seg = self
            .segment(size_class)
            .ok_or_else(|| NvmeError::ClassDisabled(size_class.as_u8()))?;
        let (slot_index, generation) = seg.allocator.lock().allocate()?;
        self.live_handles.fetch_add(1, Ordering::Relaxed);
        Ok(NvmeSlotHandle {
            epoch: Arc::clone(self),
            segment_id: size_class.as_u8() as u16,
            slot_index,
            size_class,
            generation,
            payload_bytes,
            crc32: 0,
            released: false,
        })
    }

    pub(crate) fn begin_spill(
        &self,
        size_class: KvSlabClass,
        slot_index: u32,
        generation: u64,
    ) -> Result<(), NvmeSubmitError> {
        let seg = self.segment(size_class).ok_or_else(|| {
            NvmeSubmitError::InvalidArgument(format!("class {:?} disabled", size_class))
        })?;
        seg.allocator.lock().begin_spill(slot_index, generation)
    }

    pub(crate) fn abort_spill_submission(
        &self,
        size_class: KvSlabClass,
        slot_index: u32,
        generation: u64,
    ) {
        if let Some(seg) = self.segment(size_class) {
            seg.allocator
                .lock()
                .abort_spill_submission(slot_index, generation);
        }
    }

    pub(crate) fn finish_spill(
        &self,
        size_class: KvSlabClass,
        slot_index: u32,
        generation: u64,
        ok_crc32: Option<u32>,
    ) {
        if let Some(seg) = self.segment(size_class) {
            seg.allocator
                .lock()
                .finish_spill(slot_index, generation, ok_crc32);
        }
    }

    pub(crate) fn begin_promote(
        &self,
        size_class: KvSlabClass,
        slot_index: u32,
        generation: u64,
    ) -> Result<u32, NvmeSubmitError> {
        let seg = self.segment(size_class).ok_or_else(|| {
            NvmeSubmitError::InvalidArgument(format!("class {:?} disabled", size_class))
        })?;
        seg.allocator.lock().begin_promote(slot_index, generation)
    }

    pub(crate) fn finish_promote(&self, size_class: KvSlabClass, slot_index: u32, generation: u64) {
        if let Some(seg) = self.segment(size_class) {
            seg.allocator.lock().finish_promote(slot_index, generation);
        }
    }

    pub(crate) fn release_handle_slot(
        &self,
        size_class: KvSlabClass,
        slot_index: u32,
        generation: u64,
    ) {
        if let Some(seg) = self.segment(size_class)
            && seg.allocator.lock().release_handle(slot_index, generation)
        {
            self.live_handles.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for NvmeBackendEpoch {
    fn drop(&mut self) {
        let mut files = Vec::with_capacity(3);
        for seg in self.segments.iter_mut().flatten() {
            if let Some(pair) = seg.take_file_for_reap() {
                files.push(pair);
            }
        }
        let job = ReapEpochJob {
            backend_gen: self.backend_gen,
            files,
            reserved_disk_bytes: self.allocated_disk_bytes,
        };
        // Lock-free enqueue to `epoch_reaper`. If the reaper channel already disconnected
        // during process teardown, fall back to best-effort local close+unlink.
        if let Err(send_err) = self.reaper_tx.send(job) {
            let orphan = send_err.into_inner();
            for (file, path) in orphan.files {
                drop(file);
                let _ = std::fs::remove_file(&path);
            }
        }
    }
}

/// Single-owner handle to one allocated NVMe slot inside a specific [`NvmeBackendEpoch`] (`C-04`).
///
/// Ownership identity fields (`segment_id`, `slot_index`, `size_class`, `generation`,
/// `payload_bytes`) are strictly immutable after allocation so callers cannot desynchronize
/// `Drop` reclamation.
///
/// # Lock Discipline
/// Callers MUST drop detached `NvmeSlotHandle` values strictly OUTSIDE `entry.state` and
/// `backend_state` lock scopes (`C-04`, §3.4).
#[derive(Debug)]
pub struct NvmeSlotHandle {
    epoch: Arc<NvmeBackendEpoch>,
    segment_id: u16,
    slot_index: u32,
    size_class: KvSlabClass,
    generation: u64,
    payload_bytes: u32,
    crc32: u32,
    released: bool,
}

impl NvmeSlotHandle {
    #[inline]
    pub fn epoch(&self) -> &Arc<NvmeBackendEpoch> {
        &self.epoch
    }

    #[inline]
    pub fn backend_gen(&self) -> u64 {
        self.epoch.backend_gen
    }

    #[inline]
    pub fn segment_id(&self) -> u16 {
        self.segment_id
    }

    #[inline]
    pub fn slot_index(&self) -> u32 {
        self.slot_index
    }

    #[inline]
    pub fn size_class(&self) -> KvSlabClass {
        self.size_class
    }

    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    #[inline]
    pub fn payload_bytes(&self) -> u32 {
        self.payload_bytes
    }

    #[inline]
    pub fn crc32(&self) -> u32 {
        self.crc32
    }

    #[inline]
    pub fn disk_slot_stride(&self) -> u64 {
        self.epoch
            .segment(self.size_class)
            .map_or(0, |s| s.disk_slot_stride)
    }

    /// Returns the authoritative per-slot lifecycle phase (`Reserved`, `Writing`, `Ready`, `Failed`).
    #[inline]
    pub fn slot_phase(&self) -> Option<NvmeSlotPhase> {
        self.epoch.segment(self.size_class).and_then(|s| {
            s.allocator
                .lock()
                .slot_phase(self.slot_index, self.generation)
        })
    }

    /// Updates the cached NVMe CRC32 on the handle after spill completion.
    #[inline]
    pub fn set_crc32(&mut self, crc32: u32) {
        self.crc32 = crc32;
    }
}

impl Drop for NvmeSlotHandle {
    fn drop(&mut self) {
        if !self.released {
            self.released = true;
            // Marks handle dead; returns `slot_index` to `free_list` immediately ONLY if no
            // SpillJob/PromoteJob is currently in flight (otherwise the completing worker frees it).
            self.epoch
                .release_handle_slot(self.size_class, self.slot_index, self.generation);
        }
    }
}

/// Weak-tracked record of an old tripped or failed-provisioning epoch still draining on-disk space (`C-04`, §3.4).
///
/// Holds ONLY a `Weak<NvmeBackendEpoch>` so the registry NEVER pins old epochs alive.
#[derive(Debug, Clone)]
pub struct DrainingEpochRecord {
    pub backend_gen: u64,
    pub weak_epoch: Weak<NvmeBackendEpoch>,
    pub reserved_disk_bytes: u64,
    /// Segment paths whose FDs were closed, retained for periodic/reopen retry if unlink failed transiently.
    pub pending_unlink_paths: Vec<PathBuf>,
    /// Claimed transiently by `sweep_pending_unlinks` so filesystem calls execute outside all locks.
    pub(crate) reap_in_progress: bool,
}

/// Centralized NVMe backend lifecycle state (Lock Level 5 — strictly AFTER `BlockEntry` Level 4).
#[derive(Debug)]
pub struct NvmeBackendState {
    pub active_epoch: Option<Arc<NvmeBackendEpoch>>,
    pub draining_epochs: Vec<DrainingEpochRecord>,
    pub nvme_reserved_disk_bytes: u64,
    pub reopen_in_progress: bool,
    pub last_gen: u64,
    pub mode: NvmeOperationalMode,
}

impl NvmeBackendState {
    pub fn new_degraded(mode: NvmeOperationalMode) -> Self {
        Self {
            active_epoch: None,
            draining_epochs: Vec::new(),
            nvme_reserved_disk_bytes: 0,
            reopen_in_progress: false,
            last_gen: 0,
            mode,
        }
    }

    /// Returns the currently active `backend_gen`, or `None` if degraded/inactive.
    #[inline]
    pub fn active_gen(&self) -> Option<u64> {
        self.active_epoch.as_ref().map(|e| e.backend_gen)
    }

    /// Returns the effective backend string for `INFO kvcache` / `KVSTATS` (§3.8).
    #[inline]
    pub fn active_backend_kind(&self) -> NvmeBackendKind {
        match &self.active_epoch {
            Some(ep) => ep.backend_kind,
            None => match self.mode {
                NvmeOperationalMode::RuntimeDegraded => NvmeBackendKind::RuntimeDegraded,
                NvmeOperationalMode::DisabledDegraded | NvmeOperationalMode::Active => {
                    NvmeBackendKind::DisabledDegraded
                }
            },
        }
    }

    /// Sum of reserved disk bytes across all currently draining epochs (`kv_nvme_draining_disk_bytes`).
    #[inline]
    pub fn draining_disk_bytes(&self) -> u64 {
        self.draining_epochs
            .iter()
            .map(|r| r.reserved_disk_bytes)
            .sum()
    }
}

//! Tier 3 volatile NVMe block store (`NvmeStore`), offset-aware `KVB1` transfer workers,
//! dedicated `epoch_reaper`, and atomic serialized `KVADMIN NVME REOPEN` (`C-04`, §3.4).

use std::io;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::Weak;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, TrySendError};
use kachedb_proto_tensor::{KVB1_HEADER_BYTES, Kvb1Header};
use kachedb_shm::{KvSlabClass, SLOT_PAYLOAD_OFFSET};
use parking_lot::{Condvar, Mutex, RwLock};

use crate::align::{
    AlignedBuffer, MIN_DIO_ALIGN, aligned_transfer_len, disk_slot_stride, probe_dio_alignment,
};
use crate::backend::{
    FaultInjector, NvmeBackendKind, WorkerIoExecutor, acquire_nvme_lock, cleanup_stale_segments,
    create_segment_file, current_euid, ensure_nvme_dir_0700, probe_statvfs_available_bytes,
    verify_nvme_lock,
};
use crate::circuit::DeviceCircuitBreaker;
use crate::epoch::{
    DrainingEpochRecord, NvmeBackendEpoch, NvmeBackendState, NvmeOperationalMode, NvmeSegment,
    NvmeSlotHandle, ReapEpochJob,
};
use crate::error::{NvmeError, NvmeIoErrorKind, NvmeIoFailure, NvmeReopenError, NvmeSubmitError};
use crate::metrics::{NvmeMetrics, NvmeMetricsSnapshot, SatGauge};

const REAPER_RETRY_MAX: usize = 5;
const REAPER_RETRY_BASE_MS: u64 = 10;
const REAPER_PENDING_SWEEP_MS: u64 = 50;

static NEXT_STORE_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

/// Optional hook invoked during `reopen()` after reserving bytes and releasing `backend_state.write()`,
/// before creating segment files (used to test concurrent `reopen()` serialization & rollback).
pub type ReopenHook = Arc<dyn Fn(u64) -> Result<(), String> + Send + Sync>;

/// Optional hook invoked by I/O worker threads right after validating source RAM and writing
/// to disk, immediately before invoking `on_complete` (used to test mid-flight circuit-breaker trips).
pub type PostIoHook = Arc<dyn Fn(u64) + Send + Sync>;

/// Optional injectable segment unlink function (used to test transient unlink failure recovery).
pub type UnlinkHook = Arc<dyn Fn(&Path) -> io::Result<()> + Send + Sync>;

/// Configuration for [`NvmeStore`] mirroring `kachedb.conf` (§3.5).
#[derive(Clone)]
pub struct NvmeConfig {
    pub nvme_dir: PathBuf,
    /// Aggregate on-disk ceiling across active + draining + reopening epochs (`kv-nvme-max-gb`, default 64 GiB).
    pub max_disk_bytes: u64,
    /// Relative weights `[Kv64KB, Kv256KB, Kv2MB]` (`0` disables a class).
    pub class_weights: [u32; 3],
    /// Dedicated async I/O worker threads (`kv-nvme-io-threads`, default `2`).
    pub io_threads: usize,
    /// Request `O_DIRECT` (Linux) / `F_NOCACHE` (macOS) with logged fallback (`kv-nvme-direct-io`).
    pub direct_io: bool,
    /// Consecutive device I/O errors before tripping to `runtime_degraded` (`kv-nvme-error-threshold`, default `16`).
    pub error_threshold: u32,
    /// Bounded spill + promotion queue depth (`kv-spill-queue-depth`, default `1024`).
    pub queue_depth: usize,
    /// Max concurrent in-flight spill + promotion bytes (`kv-nvme-max-inflight-mb`, default `256 MiB`).
    pub max_inflight_bytes: u64,
    /// Prefer Linux `io_uring` when direct I/O is active (default `true`).
    pub prefer_io_uring: bool,
    /// Optional memory alignment override (for alignment testing).
    pub mem_align_override: Option<usize>,
    /// Optional file offset alignment override (e.g. `8192`, `16384`, or `131072` to test `> 64 KiB` fallback).
    pub file_align_override: Option<usize>,
    /// Simulate `EINVAL` from `O_DIRECT` probe to verify buffered fallback.
    pub force_direct_einval: bool,
    /// Simulate fatal `EIO` during `configure_direct_io` to verify segment unlink cleanup.
    pub force_dio_setup_error: bool,
    /// Simulate failure to spawn the reaper during startup.
    pub force_worker_spawn_failure: bool,
    /// Simulate failure to spawn all I/O workers after starting the reaper.
    pub force_io_worker_spawn_failure: bool,
    /// Optional fault injector for deterministic `EIO` / `ENOSPC` / short-I/O / CRC tests.
    pub fault_injector: Option<FaultInjector>,
    /// Optional hook called during `reopen()` outside the write lock (for concurrency/rollback tests).
    pub reopen_hook: Option<ReopenHook>,
    /// Optional hook called inside I/O workers before completion callback.
    pub post_io_hook: Option<PostIoHook>,
    /// Optional unlink override for testing transient reaper unlink retries.
    pub unlink_hook: Option<UnlinkHook>,
}

impl std::fmt::Debug for NvmeConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NvmeConfig")
            .field("nvme_dir", &self.nvme_dir)
            .field("max_disk_bytes", &self.max_disk_bytes)
            .field("class_weights", &self.class_weights)
            .field("io_threads", &self.io_threads)
            .field("direct_io", &self.direct_io)
            .field("error_threshold", &self.error_threshold)
            .field("queue_depth", &self.queue_depth)
            .field("max_inflight_bytes", &self.max_inflight_bytes)
            .field("prefer_io_uring", &self.prefer_io_uring)
            .field("mem_align_override", &self.mem_align_override)
            .field("file_align_override", &self.file_align_override)
            .field("force_direct_einval", &self.force_direct_einval)
            .field("force_dio_setup_error", &self.force_dio_setup_error)
            .field(
                "force_worker_spawn_failure",
                &self.force_worker_spawn_failure,
            )
            .field(
                "force_io_worker_spawn_failure",
                &self.force_io_worker_spawn_failure,
            )
            .finish_non_exhaustive()
    }
}

impl Default for NvmeConfig {
    fn default() -> Self {
        Self {
            nvme_dir: PathBuf::from("/var/lib/kachedb/kv-nvme"),
            max_disk_bytes: 64 * 1024 * 1024 * 1024,
            class_weights: [15, 35, 50],
            io_threads: 2,
            direct_io: true,
            error_threshold: 16,
            queue_depth: 1024,
            max_inflight_bytes: 256 * 1024 * 1024,
            prefer_io_uring: true,
            mem_align_override: None,
            file_align_override: None,
            force_direct_einval: false,
            force_dio_setup_error: false,
            force_worker_spawn_failure: false,
            force_io_worker_spawn_failure: false,
            fault_injector: None,
            reopen_hook: None,
            post_io_hook: None,
            unlink_hook: None,
        }
    }
}

/// Immutable pointer to a live Tier 2 RAM slot (`+0` = 128B `KVB1` header, `+4096` = payload)
/// held stable by the caller's in-flight `IoOpTicket` for the entire spill duration (`C-04`).
///
/// All fields are private after [`Self::from_raw_parts`] so safe Rust cannot mutate
/// `payload_bytes` past the validated `slot_len` bound.
#[derive(Debug, Clone, Copy)]
pub struct AlignedRamSliceRef {
    ptr: *const u8,
    slot_len: usize,
    ram_generation: u64,
    expected_key_digest: [u8; 32],
    payload_bytes: u32,
}

// SAFETY: Caller guarantees the pointed-to RAM slot stays pinned and un-reclaimed until
// `submit_spill`'s `on_complete` callback fires (or `submit_spill` returns `Err`).
unsafe impl Send for AlignedRamSliceRef {}

impl AlignedRamSliceRef {
    /// Constructs a raw RAM slot reference for spill submission.
    ///
    /// # Safety
    /// Caller MUST guarantee:
    /// 1. `[ptr, ptr + slot_len)` lies inside a live, readable memory region with
    ///    `slot_len >= SLOT_PAYLOAD_OFFSET + payload_bytes as usize`.
    /// 2. The slot will NOT be freed, reused, or overwritten until the spill completion callback
    ///    invokes (or `submit_spill` returns `Err`).
    pub unsafe fn from_raw_parts(
        ptr: *const u8,
        slot_len: usize,
        ram_generation: u64,
        expected_key_digest: [u8; 32],
        payload_bytes: u32,
    ) -> Result<Self, NvmeSubmitError> {
        let needed = SLOT_PAYLOAD_OFFSET
            .checked_add(payload_bytes as usize)
            .ok_or_else(|| NvmeSubmitError::InvalidArgument("payload_bytes overflow".into()))?;
        if ptr.is_null() || slot_len < needed {
            return Err(NvmeSubmitError::InvalidArgument(format!(
                "RAM slot buffer too small: slot_len={slot_len} < needed={needed}"
            )));
        }
        Ok(Self {
            ptr,
            slot_len,
            ram_generation,
            expected_key_digest,
            payload_bytes,
        })
    }

    /// Returns the total accessible byte length of the pinned Tier 2 RAM slot.
    #[inline]
    pub fn slot_len(&self) -> usize {
        self.slot_len
    }

    #[inline]
    pub fn ram_generation(&self) -> u64 {
        self.ram_generation
    }

    #[inline]
    pub fn expected_key_digest(&self) -> [u8; 32] {
        self.expected_key_digest
    }

    #[inline]
    pub fn payload_bytes(&self) -> u32 {
        self.payload_bytes
    }
}

/// Exclusive writable pointer to an uncommitted Tier 2 RAM destination slot (`+0` = 128B `KVB1`,
/// `+4096` = payload) owned by the caller's in-flight promotion `IoOpTicket` (`C-04`).
#[derive(Debug, Clone, Copy)]
pub struct AlignedRamSliceMut {
    ptr: *mut u8,
    slot_len: usize,
    expected_key_digest: [u8; 32],
}

// SAFETY: Caller guarantees exclusive ownership of `[ptr, ptr + slot_len)` for the entire
// promotion lifetime until `on_complete` runs (or `submit_promote` returns `Err`).
unsafe impl Send for AlignedRamSliceMut {}

impl AlignedRamSliceMut {
    /// Constructs an exclusive writable RAM slot reference for promotion submission.
    ///
    /// # Safety
    /// Caller MUST guarantee:
    /// 1. `[ptr, ptr + slot_len)` lies inside a live writable mapping with
    ///    `slot_len >= SLOT_PAYLOAD_OFFSET + expected_payload_bytes`.
    /// 2. No other thread or process reads or writes this slot until `on_complete` fires
    ///    (or `submit_promote` returns `Err`).
    pub unsafe fn from_raw_parts(
        ptr: *mut u8,
        slot_len: usize,
        expected_key_digest: [u8; 32],
    ) -> Result<Self, NvmeSubmitError> {
        if ptr.is_null() || slot_len < SLOT_PAYLOAD_OFFSET {
            return Err(NvmeSubmitError::InvalidArgument(format!(
                "RAM dst buffer too small: slot_len={slot_len}"
            )));
        }
        Ok(Self {
            ptr,
            slot_len,
            expected_key_digest,
        })
    }

    #[inline]
    pub fn slot_len(&self) -> usize {
        self.slot_len
    }

    #[inline]
    pub fn expected_key_digest(&self) -> [u8; 32] {
        self.expected_key_digest
    }
}

/// Successful spill result passed to `SpillCallback`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpillCompletion {
    pub op_id: u64,
    pub backend_gen: u64,
    pub nvme_crc32: u32,
    pub device_write_us: u64,
}

/// Successful promotion result passed to `PromoteCallback`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromoteCompletion {
    pub op_id: u64,
    pub backend_gen: u64,
    pub ram_header: Kvb1Header,
    pub device_read_us: u64,
    pub e2e_us: u64,
}

pub type SpillCallback = Box<dyn FnOnce(Result<SpillCompletion, NvmeIoFailure>) + Send + 'static>;
pub type PromoteCallback =
    Box<dyn FnOnce(Result<PromoteCompletion, NvmeIoFailure>) + Send + 'static>;

struct SpillJob {
    op_id: u64,
    ram_src: AlignedRamSliceRef,
    epoch: Arc<NvmeBackendEpoch>,
    size_class: KvSlabClass,
    slot_index: u32,
    dst_generation: u64,
    payload_bytes: u32,
    transfer_bytes: u64,
    on_complete: SpillCallback,
}

struct PromoteJob {
    op_id: u64,
    started_at: Instant,
    epoch: Arc<NvmeBackendEpoch>,
    size_class: KvSlabClass,
    slot_index: u32,
    src_generation: u64,
    expected_nvme_crc32: u32,
    payload_bytes: u32,
    transfer_bytes: u64,
    ram_dst: AlignedRamSliceMut,
    ram_dst_gen: u64,
    on_complete: PromoteCallback,
}

enum WorkerJob {
    Spill(SpillJob),
    Promote(PromoteJob),
}

struct InflightCounter {
    count: Mutex<usize>,
    zero_cv: Condvar,
}

impl InflightCounter {
    fn new() -> Self {
        Self {
            count: Mutex::new(0),
            zero_cv: Condvar::new(),
        }
    }

    fn inc(&self) {
        let mut c = self.count.lock();
        *c += 1;
    }

    fn dec(&self) {
        let mut c = self.count.lock();
        *c = c.saturating_sub(1);
        if *c == 0 {
            self.zero_cv.notify_all();
        }
    }

    fn wait_zero_until(&self, deadline: Instant) -> bool {
        let mut c = self.count.lock();
        while *c > 0 {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let _ = self.zero_cv.wait_for(&mut c, deadline - now);
        }
        true
    }
}

struct SharedRuntime {
    store_instance_id: u64,
    cfg: NvmeConfig,
    boot_epoch_id: u64,
    euid: u32,
    resolved_dir: Mutex<Option<PathBuf>>,
    lock_fd: Mutex<Option<OwnedFd>>,
    backend_state: Arc<RwLock<NvmeBackendState>>,
    circuit_breaker: Mutex<DeviceCircuitBreaker>,
    metrics: Arc<NvmeMetrics>,
    inflight: InflightCounter,
    shutting_down: AtomicBool,
    reaper_tx: Mutex<Option<Sender<ReapEpochJob>>>,
}

/// Volatile Tier 3 NVMe warm block store (`C-04`, Milestone 1).
pub struct NvmeStore {
    shared: Arc<SharedRuntime>,
    drain_started: AtomicBool,
    job_tx: Mutex<Option<Sender<WorkerJob>>>,
    io_workers: Mutex<Vec<JoinHandle<()>>>,
    reaper_handle: Mutex<Option<JoinHandle<()>>>,
}

impl NvmeStore {
    /// Opens the Tier 3 NVMe store with host `statvfs` capacity probing.
    ///
    /// Never fails server startup: on directory, lock, disk-space, thread-spawn, or I/O errors,
    /// returns a store in `DisabledDegraded` mode (`C-04`, §3.4).
    pub fn open(cfg: NvmeConfig, boot_epoch_id: u64) -> Self {
        Self::open_with_capacity_probe(cfg, boot_epoch_id, probe_statvfs_available_bytes)
    }

    /// Opens the Tier 3 NVMe store with an injectable capacity probe (for fault-injection tests).
    pub fn open_with_capacity_probe<F>(
        cfg: NvmeConfig,
        boot_epoch_id: u64,
        capacity_probe: F,
    ) -> Self
    where
        F: Fn(&Path) -> io::Result<u64>,
    {
        let store_instance_id = NEXT_STORE_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
        let euid = current_euid();
        let (reaper_tx, reaper_rx) = crossbeam_channel::unbounded::<ReapEpochJob>();
        let backend_state = Arc::new(RwLock::new(NvmeBackendState::new_degraded(
            NvmeOperationalMode::DisabledDegraded,
        )));
        let metrics = Arc::new(NvmeMetrics::default());

        let shared = Arc::new(SharedRuntime {
            store_instance_id,
            cfg: cfg.clone(),
            boot_epoch_id,
            euid,
            resolved_dir: Mutex::new(None),
            lock_fd: Mutex::new(None),
            backend_state: Arc::clone(&backend_state),
            circuit_breaker: Mutex::new(DeviceCircuitBreaker::new(cfg.error_threshold)),
            metrics,
            inflight: InflightCounter::new(),
            shutting_down: AtomicBool::new(false),
            reaper_tx: Mutex::new(Some(reaper_tx.clone())),
        });

        // 1. Spawn `epoch_reaper` FIRST; never activate an epoch without a live reaper!
        let reaper_shared = Arc::clone(&shared);
        let reaper_res = if cfg.force_worker_spawn_failure {
            Err(io::Error::other("injected worker spawn failure"))
        } else {
            thread::Builder::new()
                .name("kachedb-nvme-reaper".to_string())
                .spawn(move || run_epoch_reaper(reaper_rx, reaper_shared))
        };
        let reaper_handle = match reaper_res {
            Ok(h) => h,
            Err(err) => {
                log::warn!(
                    "Tier 3 NVMe reaper thread spawn failed ({}): {err}; entering disabled_degraded mode",
                    cfg.nvme_dir.display()
                );
                drop(shared.reaper_tx.lock().take());
                return Self {
                    shared,
                    drain_started: AtomicBool::new(false),
                    job_tx: Mutex::new(None),
                    io_workers: Mutex::new(Vec::new()),
                    reaper_handle: Mutex::new(None),
                };
            }
        };

        // 2. Spawn bounded I/O worker pool (`kv-nvme-io-threads`, min 1) BEFORE activating epoch 1.
        let queue_cap = cfg.queue_depth.max(1);
        let worker_count = cfg.io_threads.max(1);
        let (job_tx, job_rx) = crossbeam_channel::bounded::<WorkerJob>(queue_cap);
        let mut workers = Vec::with_capacity(worker_count);
        for idx in 0..worker_count {
            let rx = job_rx.clone();
            let s = Arc::clone(&shared);
            let enable_uring = cfg.prefer_io_uring && cfg.direct_io;
            let worker = if cfg.force_io_worker_spawn_failure {
                Err(io::Error::other("injected I/O worker spawn failure"))
            } else {
                thread::Builder::new()
                    .name(format!("kachedb-nvme-io-{idx}"))
                    .spawn(move || run_io_worker(rx, s, enable_uring))
            };
            match worker {
                Ok(h) => workers.push(h),
                Err(err) => {
                    log::warn!("Tier 3 NVMe I/O worker #{idx} spawn failed: {err}");
                }
            }
        }
        drop(job_rx);

        if workers.is_empty() {
            log::warn!(
                "Tier 3 NVMe failed to spawn any I/O workers ({}); entering disabled_degraded mode",
                cfg.nvme_dir.display()
            );
            drop(job_tx);
            drop(shared.reaper_tx.lock().take());
            drop(reaper_tx);
            let _ = reaper_handle.join();
            return Self {
                shared,
                drain_started: AtomicBool::new(false),
                job_tx: Mutex::new(None),
                io_workers: Mutex::new(Vec::new()),
                reaper_handle: Mutex::new(None),
            };
        }

        // 3. Only now that reaper + >=1 I/O worker are running, provision and activate epoch 1.
        if let Err(err) = init_first_epoch(&shared, &reaper_tx, capacity_probe) {
            log::warn!(
                "Tier 3 NVMe store startup failed ({}): {err}; entering disabled_degraded mode",
                cfg.nvme_dir.display()
            );
        }

        Self {
            shared,
            drain_started: AtomicBool::new(false),
            job_tx: Mutex::new(Some(job_tx)),
            io_workers: Mutex::new(workers),
            reaper_handle: Mutex::new(Some(reaper_handle)),
        }
    }

    /// Exposes `backend_state` (`Arc<RwLock<NvmeBackendState>>`) so `U3` can read-lock it at
    /// Lock Level 5 to serialize spill/promote publication with circuit-breaker trips (`C-04`).
    #[inline]
    pub fn backend_state(&self) -> &Arc<RwLock<NvmeBackendState>> {
        &self.shared.backend_state
    }

    /// Returns a cloned strong handle to the currently active epoch, if any.
    #[inline]
    pub fn active_epoch(&self) -> Option<Arc<NvmeBackendEpoch>> {
        self.shared.backend_state.read().active_epoch.clone()
    }

    /// Allocates one slot from the currently active epoch (`C-04`).
    pub fn allocate_slot(
        &self,
        size_class: KvSlabClass,
        payload_bytes: u32,
    ) -> Result<NvmeSlotHandle, NvmeError> {
        let epoch = self.active_epoch().ok_or(NvmeError::Degraded)?;
        epoch.allocate(size_class, payload_bytes)
    }

    /// Submits an asynchronous Tier 2 RAM → Tier 3 NVMe spill transfer (`C-04`, §3.4).
    ///
    /// Atomically transitions the destination slot `Reserved → Writing`, NEVER mutates the
    /// source RAM slot header, and returns admission/backpressure errors synchronously without
    /// feeding the device circuit breaker.
    pub fn submit_spill(
        &self,
        op_id: u64,
        ram_src: AlignedRamSliceRef,
        dst: &NvmeSlotHandle,
        on_complete: SpillCallback,
    ) -> Result<(), NvmeSubmitError> {
        if self.shared.shutting_down.load(Ordering::Acquire) {
            return Err(NvmeSubmitError::Shutdown);
        }
        if dst.epoch().store_instance_id() != self.shared.store_instance_id {
            return Err(NvmeSubmitError::InvalidArgument(
                "slot handle belongs to a different NvmeStore instance".into(),
            ));
        }

        let is_active = self
            .shared
            .backend_state
            .read()
            .active_epoch
            .as_ref()
            .is_some_and(|active| Arc::ptr_eq(active, dst.epoch()));
        if !is_active {
            self.shared
                .metrics
                .degraded_mode_rejections
                .fetch_add(1, Ordering::Relaxed);
            return Err(NvmeSubmitError::Degraded);
        }

        let src_payload = ram_src.payload_bytes();
        let dst_payload = dst.payload_bytes();
        if src_payload == 0 || src_payload != dst_payload {
            return Err(NvmeSubmitError::InvalidArgument(format!(
                "spill payload_bytes mismatch: ram_src={src_payload} != dst_slot={dst_payload}"
            )));
        }
        let needed_ram = SLOT_PAYLOAD_OFFSET
            .checked_add(src_payload as usize)
            .ok_or_else(|| NvmeSubmitError::InvalidArgument("payload_bytes overflow".into()))?;
        if ram_src.slot_len() < needed_ram {
            return Err(NvmeSubmitError::InvalidArgument(format!(
                "RAM src buffer too small: {} < {needed_ram}",
                ram_src.slot_len()
            )));
        }

        let size_class = dst.size_class();
        let slot_index = dst.slot_index();
        let dst_generation = dst.generation();

        let seg = dst.epoch().segment(size_class).ok_or_else(|| {
            NvmeSubmitError::InvalidArgument(format!("class {size_class:?} disabled"))
        })?;
        let transfer_len =
            aligned_transfer_len(src_payload, dst.epoch().file_align, seg.disk_slot_stride)
                .map_err(|e| NvmeSubmitError::InvalidArgument(e.to_string()))?;
        let transfer_bytes = transfer_len as u64;

        // Claim exclusive `Reserved -> Writing` transition before reserving inflight budget.
        dst.epoch()
            .begin_spill(size_class, slot_index, dst_generation)?;

        if !self
            .shared
            .metrics
            .total_inflight_bytes
            .try_reserve_up_to(transfer_bytes, self.shared.cfg.max_inflight_bytes)
        {
            dst.epoch()
                .abort_spill_submission(size_class, slot_index, dst_generation);
            self.shared
                .metrics
                .spill_queue_rejections
                .fetch_add(1, Ordering::Relaxed);
            return Err(NvmeSubmitError::InflightBytesExceeded);
        }

        let job = WorkerJob::Spill(SpillJob {
            op_id,
            ram_src,
            epoch: Arc::clone(dst.epoch()),
            size_class,
            slot_index,
            dst_generation,
            payload_bytes: src_payload,
            transfer_bytes,
            on_complete,
        });

        let send_res = {
            let tx_guard = self.job_tx.lock();
            if self.shared.shutting_down.load(Ordering::Acquire) {
                None
            } else if let Some(ref tx) = *tx_guard {
                self.shared.inflight.inc();
                self.shared.metrics.inflight_spill_ops.fetch_add(1);
                self.shared
                    .metrics
                    .inflight_spill_bytes
                    .fetch_add(transfer_bytes);
                Some(tx.try_send(job))
            } else {
                None
            }
        };

        match send_res {
            Some(Ok(())) => Ok(()),
            None => {
                dst.epoch()
                    .abort_spill_submission(size_class, slot_index, dst_generation);
                self.shared
                    .metrics
                    .total_inflight_bytes
                    .fetch_sub_sat(transfer_bytes);
                Err(NvmeSubmitError::Shutdown)
            }
            Some(Err(TrySendError::Full(_))) => {
                dst.epoch()
                    .abort_spill_submission(size_class, slot_index, dst_generation);
                self.shared.inflight.dec();
                self.shared.metrics.inflight_spill_ops.fetch_sub_sat(1);
                self.shared
                    .metrics
                    .inflight_spill_bytes
                    .fetch_sub_sat(transfer_bytes);
                self.shared
                    .metrics
                    .total_inflight_bytes
                    .fetch_sub_sat(transfer_bytes);
                self.shared
                    .metrics
                    .spill_queue_rejections
                    .fetch_add(1, Ordering::Relaxed);
                Err(NvmeSubmitError::QueueFull)
            }
            Some(Err(TrySendError::Disconnected(_))) => {
                dst.epoch()
                    .abort_spill_submission(size_class, slot_index, dst_generation);
                self.shared.inflight.dec();
                self.shared.metrics.inflight_spill_ops.fetch_sub_sat(1);
                self.shared
                    .metrics
                    .inflight_spill_bytes
                    .fetch_sub_sat(transfer_bytes);
                self.shared
                    .metrics
                    .total_inflight_bytes
                    .fetch_sub_sat(transfer_bytes);
                Err(NvmeSubmitError::Shutdown)
            }
        }
    }

    /// Submits an asynchronous Tier 3 NVMe → Tier 2 RAM promotion transfer (`C-04`, §3.4).
    ///
    /// Requires the source NVMe slot to be in `Ready` state, reads aligned NVMe slot into a
    /// `mem_align` bounce buffer, validates `KVB1`, `src.generation`, `key_digest`, reserved
    /// zeros, and `CRC32`, copies `payload_bytes` to RAM `+4096`, and writes a fresh `KVB1`
    /// header with `ram_dst_gen` and recomputed `CRC32` at RAM `+0`.
    pub fn submit_promote(
        &self,
        op_id: u64,
        src: &NvmeSlotHandle,
        ram_dst: AlignedRamSliceMut,
        ram_dst_gen: u64,
        on_complete: PromoteCallback,
    ) -> Result<(), NvmeSubmitError> {
        self.submit_promote_with_start_time(
            op_id,
            Instant::now(),
            src,
            ram_dst,
            ram_dst_gen,
            on_complete,
        )
    }

    /// Variant of [`Self::submit_promote`] accepting an explicit `started_at` timestamp so
    /// Unit 3 can include Tier 2 RAM slot allocation time in `kv_promote_e2e_us` (§3.8).
    pub fn submit_promote_with_start_time(
        &self,
        op_id: u64,
        started_at: Instant,
        src: &NvmeSlotHandle,
        ram_dst: AlignedRamSliceMut,
        ram_dst_gen: u64,
        on_complete: PromoteCallback,
    ) -> Result<(), NvmeSubmitError> {
        if self.shared.shutting_down.load(Ordering::Acquire) {
            return Err(NvmeSubmitError::Shutdown);
        }
        if src.epoch().store_instance_id() != self.shared.store_instance_id {
            return Err(NvmeSubmitError::InvalidArgument(
                "slot handle belongs to a different NvmeStore instance".into(),
            ));
        }

        let is_active = self
            .shared
            .backend_state
            .read()
            .active_epoch
            .as_ref()
            .is_some_and(|active| Arc::ptr_eq(active, src.epoch()));
        if !is_active {
            self.shared
                .metrics
                .degraded_mode_rejections
                .fetch_add(1, Ordering::Relaxed);
            return Err(NvmeSubmitError::Degraded);
        }

        let payload_bytes = src.payload_bytes();
        let size_class = src.size_class();
        let slot_index = src.slot_index();
        let src_generation = src.generation();

        let needed_ram = SLOT_PAYLOAD_OFFSET
            .checked_add(payload_bytes as usize)
            .ok_or_else(|| NvmeSubmitError::InvalidArgument("payload_bytes overflow".into()))?;
        if ram_dst.slot_len() < needed_ram {
            return Err(NvmeSubmitError::InvalidArgument(format!(
                "RAM dst buffer too small: {} < {needed_ram}",
                ram_dst.slot_len()
            )));
        }

        let seg = src.epoch().segment(size_class).ok_or_else(|| {
            NvmeSubmitError::InvalidArgument(format!("class {size_class:?} disabled"))
        })?;
        let transfer_len =
            aligned_transfer_len(payload_bytes, src.epoch().file_align, seg.disk_slot_stride)
                .map_err(|e| NvmeSubmitError::InvalidArgument(e.to_string()))?;
        let transfer_bytes = transfer_len as u64;

        // Require `Ready` state and pin `active_promotes` so slot cannot be freed mid-read.
        let expected_nvme_crc32 =
            src.epoch()
                .begin_promote(size_class, slot_index, src_generation)?;

        if !self
            .shared
            .metrics
            .total_inflight_bytes
            .try_reserve_up_to(transfer_bytes, self.shared.cfg.max_inflight_bytes)
        {
            src.epoch()
                .finish_promote(size_class, slot_index, src_generation);
            self.shared
                .metrics
                .promote_queue_rejections
                .fetch_add(1, Ordering::Relaxed);
            return Err(NvmeSubmitError::InflightBytesExceeded);
        }

        let job = WorkerJob::Promote(PromoteJob {
            op_id,
            started_at,
            epoch: Arc::clone(src.epoch()),
            size_class,
            slot_index,
            src_generation,
            expected_nvme_crc32,
            payload_bytes,
            transfer_bytes,
            ram_dst,
            ram_dst_gen,
            on_complete,
        });

        let send_res = {
            let tx_guard = self.job_tx.lock();
            if self.shared.shutting_down.load(Ordering::Acquire) {
                None
            } else if let Some(ref tx) = *tx_guard {
                self.shared.inflight.inc();
                self.shared.metrics.inflight_promote_ops.fetch_add(1);
                self.shared
                    .metrics
                    .inflight_promote_bytes
                    .fetch_add(transfer_bytes);
                Some(tx.try_send(job))
            } else {
                None
            }
        };

        match send_res {
            Some(Ok(())) => Ok(()),
            None => {
                src.epoch()
                    .finish_promote(size_class, slot_index, src_generation);
                self.shared
                    .metrics
                    .total_inflight_bytes
                    .fetch_sub_sat(transfer_bytes);
                Err(NvmeSubmitError::Shutdown)
            }
            Some(Err(TrySendError::Full(_))) => {
                src.epoch()
                    .finish_promote(size_class, slot_index, src_generation);
                self.shared.inflight.dec();
                self.shared.metrics.inflight_promote_ops.fetch_sub_sat(1);
                self.shared
                    .metrics
                    .inflight_promote_bytes
                    .fetch_sub_sat(transfer_bytes);
                self.shared
                    .metrics
                    .total_inflight_bytes
                    .fetch_sub_sat(transfer_bytes);
                self.shared
                    .metrics
                    .promote_queue_rejections
                    .fetch_add(1, Ordering::Relaxed);
                Err(NvmeSubmitError::QueueFull)
            }
            Some(Err(TrySendError::Disconnected(_))) => {
                src.epoch()
                    .finish_promote(size_class, slot_index, src_generation);
                self.shared.inflight.dec();
                self.shared.metrics.inflight_promote_ops.fetch_sub_sat(1);
                self.shared
                    .metrics
                    .inflight_promote_bytes
                    .fetch_sub_sat(transfer_bytes);
                self.shared
                    .metrics
                    .total_inflight_bytes
                    .fetch_sub_sat(transfer_bytes);
                Err(NvmeSubmitError::Shutdown)
            }
        }
    }

    /// Manually trips the active epoch into `runtime_degraded` (also invoked automatically
    /// when [`DeviceCircuitBreaker`] reaches threshold).
    ///
    /// Moves `active_epoch` -> `Weak` [`DrainingEpochRecord`] under `backend_state.write()`,
    /// releases the write lock, and drops the store's strong `Arc` OUTSIDE the lock (`C-04`).
    pub fn trip_circuit_breaker(&self) -> bool {
        trip_backend_state(&self.shared, None)
    }

    /// Serialized, atomic `KVADMIN NVME REOPEN` (`C-04`, §3.4 step 5).
    ///
    /// Acquires `backend_state.write()` FIRST to reject concurrent `reopen()` or already-active
    /// stores, retries any previously failed segment unlinks, reserves `new_epoch_bytes` +
    /// `next_gen`, creates fresh `O_CREAT | O_EXCL` segment files outside the lock, and rolls
    /// back cleanly on any creation or disk error.
    pub fn reopen(&self) -> Result<u64, NvmeReopenError> {
        self.reopen_with_capacity_probe(probe_statvfs_available_bytes)
    }

    /// Variant of [`Self::reopen`] with injectable capacity probe for deterministic tests.
    pub fn reopen_with_capacity_probe<F>(&self, capacity_probe: F) -> Result<u64, NvmeReopenError>
    where
        F: Fn(&Path) -> io::Result<u64>,
    {
        if self.shared.shutting_down.load(Ordering::Acquire) {
            return Err(NvmeReopenError::Shutdown);
        }
        if self.io_workers.lock().is_empty() || self.reaper_handle.lock().is_none() {
            return Err(NvmeReopenError::Io(
                "NVMe I/O worker or epoch_reaper threads unavailable".into(),
            ));
        }

        // 1. Serialize `reopen()` upfront under `backend_state.write()` (§3.4 Step 5).
        {
            let mut st = self.shared.backend_state.write();
            if self.shared.shutting_down.load(Ordering::Acquire) {
                return Err(NvmeReopenError::Shutdown);
            }
            if st.reopen_in_progress {
                return Err(NvmeReopenError::ReopenInProgress);
            }
            if st.active_epoch.is_some() {
                return Err(NvmeReopenError::AlreadyActive);
            }
            st.reopen_in_progress = true;
        }

        // RAII rollback guard guarantees reservation + `reopen_in_progress` are cleared on any error.
        struct ReopenRollbackGuard<'a> {
            shared: &'a SharedRuntime,
            reserved_bytes: u64,
            armed: bool,
        }
        impl Drop for ReopenRollbackGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    let mut st = self.shared.backend_state.write();
                    st.nvme_reserved_disk_bytes = st
                        .nvme_reserved_disk_bytes
                        .saturating_sub(self.reserved_bytes);
                    st.reopen_in_progress = false;
                }
            }
        }
        let mut rollback = ReopenRollbackGuard {
            shared: &self.shared,
            reserved_bytes: 0,
            armed: true,
        };

        // Retry any previously stranded segment unlinks before checking capacity ceiling.
        sweep_pending_unlinks(&self.shared);

        // 2. Ensure directory & exclusive `.kachedb-nvme.lock` exist (serialized by `reopen_in_progress`).
        let (nvme_dir, lock_raw_fd) =
            ensure_dir_and_lock(&self.shared).map_err(|e| NvmeReopenError::Io(e.to_string()))?;

        // 3. Probe effective alignment on verified `lock_raw_fd` and compute exact `new_epoch_bytes`.
        let plan = plan_epoch_segments(&self.shared.cfg, &nvme_dir, lock_raw_fd)
            .map_err(|e| NvmeReopenError::Io(e.to_string()))?;

        // 4. Atomically check disk ceiling, reserve `plan.total_disk_bytes`, and mint `next_gen`.
        let next_gen = {
            let mut st = self.shared.backend_state.write();
            let total_needed = st
                .nvme_reserved_disk_bytes
                .checked_add(plan.total_disk_bytes)
                .ok_or(NvmeReopenError::DrainingCapacityExceeded {
                    reserved: st.nvme_reserved_disk_bytes,
                    requested: plan.total_disk_bytes,
                    limit: self.shared.cfg.max_disk_bytes,
                })?;
            if total_needed > self.shared.cfg.max_disk_bytes {
                return Err(NvmeReopenError::DrainingCapacityExceeded {
                    reserved: st.nvme_reserved_disk_bytes,
                    requested: plan.total_disk_bytes,
                    limit: self.shared.cfg.max_disk_bytes,
                });
            }
            st.nvme_reserved_disk_bytes = total_needed;
            rollback.reserved_bytes = plan.total_disk_bytes;
            st.last_gen = st.last_gen.saturating_add(1);
            st.last_gen
        };

        // Optional test hook outside `backend_state.write()` (for concurrent reopen / failure injection tests).
        if let Some(ref hook) = self.shared.cfg.reopen_hook
            && let Err(msg) = hook(next_gen)
        {
            return Err(NvmeReopenError::Io(msg));
        }
        if self.shared.shutting_down.load(Ordering::Acquire) {
            return Err(NvmeReopenError::Shutdown);
        }

        let reaper_tx = self
            .shared
            .reaper_tx
            .lock()
            .clone()
            .ok_or(NvmeReopenError::Shutdown)?;

        // 5. Create brand-new `O_CREAT | O_EXCL` segment files completely outside `backend_state.write()`.
        let new_epoch = match build_epoch_on_disk(
            &self.shared.cfg,
            self.shared.store_instance_id,
            &nvme_dir,
            self.shared.boot_epoch_id,
            next_gen,
            &plan,
            &reaper_tx,
            capacity_probe,
        ) {
            Ok(ep) => ep,
            Err(prov_err) => {
                if !prov_err.stranded_paths.is_empty() {
                    // Keep failed-to-unlink bytes charged until `epoch_reaper` confirms removal!
                    rollback.reserved_bytes = rollback
                        .reserved_bytes
                        .saturating_sub(prov_err.stranded_bytes);
                    {
                        let mut st = self.shared.backend_state.write();
                        st.draining_epochs.push(DrainingEpochRecord {
                            backend_gen: next_gen,
                            weak_epoch: Weak::new(),
                            reserved_disk_bytes: prov_err.stranded_bytes,
                            pending_unlink_paths: prov_err.stranded_paths,
                            reap_in_progress: false,
                        });
                    }
                    let _ = reaper_tx.send(ReapEpochJob {
                        backend_gen: 0,
                        files: Vec::new(),
                        reserved_disk_bytes: 0,
                    });
                }
                return Err(NvmeReopenError::Io(prov_err.err.to_string()));
            }
        };

        // 6. Arm circuit breaker for `next_gen` BEFORE publishing `active_epoch` so the very first
        //    operation on `next_gen` observes fresh, un-tripped breaker state!
        self.shared.circuit_breaker.lock().reset_for_gen(next_gen);

        // 7. Install active epoch under `backend_state.write()`, aborting cleanly if shutdown began.
        let abort_epoch = {
            let mut st = self.shared.backend_state.write();
            let epoch_arc = Arc::new(new_epoch);
            if self.shared.shutting_down.load(Ordering::Acquire) {
                st.draining_epochs.push(DrainingEpochRecord {
                    backend_gen: epoch_arc.backend_gen,
                    weak_epoch: Arc::downgrade(&epoch_arc),
                    reserved_disk_bytes: epoch_arc.allocated_disk_bytes,
                    pending_unlink_paths: Vec::new(),
                    reap_in_progress: false,
                });
                st.reopen_in_progress = false;
                rollback.armed = false;
                Some(epoch_arc)
            } else {
                st.active_epoch = Some(epoch_arc);
                st.mode = NvmeOperationalMode::Active;
                st.reopen_in_progress = false;
                rollback.armed = false;
                None
            }
        };
        if let Some(aborted) = abort_epoch {
            drop(aborted);
            return Err(NvmeReopenError::Shutdown);
        }

        log::info!(
            "Tier 3 NVMe reopen succeeded: backend_gen={} disk_bytes={}",
            next_gen,
            plan.total_disk_bytes
        );
        Ok(next_gen)
    }

    /// Returns a point-in-time metrics snapshot for `INFO kvcache` / `KVSTATS` (§3.8).
    pub fn metrics_snapshot(&self) -> NvmeMetricsSnapshot {
        let st = self.shared.backend_state.read();
        let (read_p50, read_p95, read_p99) = self.shared.metrics.device_read_us.percentiles_us();
        let (e2e_p50, e2e_p95, e2e_p99) = self.shared.metrics.promote_e2e_us.percentiles_us();
        NvmeMetricsSnapshot {
            kv_nvme_active_backend: st.active_backend_kind(),
            kv_nvme_backend_gen: st.active_gen().unwrap_or(0),
            kv_nvme_reserved_disk_bytes: st.nvme_reserved_disk_bytes,
            kv_nvme_draining_disk_bytes: st.draining_disk_bytes(),
            kv_inflight_spill_ops: self.shared.metrics.inflight_spill_ops.get(),
            kv_inflight_spill_bytes: self.shared.metrics.inflight_spill_bytes.get(),
            kv_inflight_promote_ops: self.shared.metrics.inflight_promote_ops.get(),
            kv_inflight_promote_bytes: self.shared.metrics.inflight_promote_bytes.get(),
            kv_spill_queue_rejections: self
                .shared
                .metrics
                .spill_queue_rejections
                .load(Ordering::Relaxed),
            kv_promote_queue_rejections: self
                .shared
                .metrics
                .promote_queue_rejections
                .load(Ordering::Relaxed),
            kv_degraded_mode_rejections: self
                .shared
                .metrics
                .degraded_mode_rejections
                .load(Ordering::Relaxed),
            kv_nvme_runtime_io_errors: self
                .shared
                .metrics
                .nvme_runtime_io_errors
                .load(Ordering::Relaxed),
            kv_nvme_read_errors: self.shared.metrics.nvme_read_errors.load(Ordering::Relaxed),
            kv_nvme_write_errors: self
                .shared
                .metrics
                .nvme_write_errors
                .load(Ordering::Relaxed),
            kv_nvme_crc_errors: self.shared.metrics.nvme_crc_errors.load(Ordering::Relaxed),
            kv_nvme_device_read_us_p50: read_p50,
            kv_nvme_device_read_us_p95: read_p95,
            kv_nvme_device_read_us_p99: read_p99,
            kv_promote_e2e_us_p50: e2e_p50,
            kv_promote_e2e_us_p95: e2e_p95,
            kv_promote_e2e_us_p99: e2e_p99,
        }
    }

    /// Stops new work and retires the active epoch without waiting for I/O.
    pub fn stop_admission(&self) {
        // Reopen checks the shutdown flag under the same state lock before publishing.
        let old_active = {
            let mut st = self.shared.backend_state.write();
            self.shared.shutting_down.store(true, Ordering::Release);
            let old = st.active_epoch.take();
            if let Some(ref epoch) = old {
                st.draining_epochs.push(DrainingEpochRecord {
                    backend_gen: epoch.backend_gen,
                    weak_epoch: Arc::downgrade(epoch),
                    reserved_disk_bytes: epoch.allocated_disk_bytes,
                    pending_unlink_paths: Vec::new(),
                    reap_in_progress: false,
                });
            }
            old
        };
        drop(self.job_tx.lock().take());
        drop(old_active);
    }

    /// Drains accepted I/O up to `timeout` and lets the reaper unlink retired segments.
    pub fn shutdown_drain(&self, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        if self.drain_started.swap(true, Ordering::AcqRel) {
            return;
        }
        self.stop_admission();

        // 1. Wait up to `deadline` for all in-flight I/O jobs to finish.
        let _ = self.shared.inflight.wait_zero_until(deadline);

        // 2. Join ONLY workers that finished within `deadline`; keep unfinished workers detached
        //    with their `Arc<NvmeBackendEpoch>` + `SharedRuntime` alive so shutdown never hangs!
        loop {
            let all_finished = {
                let workers = self.io_workers.lock();
                workers.iter().all(|w| w.is_finished())
            };
            if all_finished || Instant::now() >= deadline {
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }
        {
            let mut workers = self.io_workers.lock();
            let mut unfinished = Vec::new();
            for w in workers.drain(..) {
                if w.is_finished() {
                    let _ = w.join();
                } else {
                    log::warn!(
                        "NVMe I/O worker still running past shutdown deadline; detaching safely with epoch alive"
                    );
                    unfinished.push(w);
                }
            }
            *workers = unfinished;
        }

        // 3. Wait (up to `deadline`) for any concurrent `reopen()` to finish/abort.
        while self.shared.backend_state.read().reopen_in_progress && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(2));
        }

        // 4. Close store's reaper sender so `epoch_reaper` exits once all epoch `Arc`s have dropped.
        drop(self.shared.reaper_tx.lock().take());
        let finished_reaper = {
            let mut guard = self.reaper_handle.lock();
            if let Some(ref reaper) = *guard {
                while !reaper.is_finished() && Instant::now() < deadline {
                    thread::sleep(Duration::from_millis(5));
                }
                if reaper.is_finished() {
                    guard.take()
                } else {
                    None
                }
            } else {
                None
            }
        };
        if let Some(reaper) = finished_reaper {
            let _ = reaper.join();
        }
    }
}

impl Drop for NvmeStore {
    fn drop(&mut self) {
        self.shutdown_drain(Duration::from_secs(5));
    }
}

// ─── Startup, Planning & Segment Creation ─────────────────────────────────────

struct SegmentPlanItem {
    class: KvSlabClass,
    slot_count: u32,
    disk_slot_stride: u64,
    total_bytes: u64,
}

struct EpochPlan {
    mem_align: usize,
    file_align: usize,
    direct_io_supported: bool,
    items: Vec<SegmentPlanItem>,
    total_disk_bytes: u64,
}

struct ProvisionEpochError {
    err: NvmeError,
    stranded_paths: Vec<PathBuf>,
    stranded_bytes: u64,
}

fn ensure_dir_and_lock(shared: &SharedRuntime) -> Result<(PathBuf, RawFd), NvmeError> {
    let cached_dir = shared.resolved_dir.lock().clone();
    let cached_fd = shared.lock_fd.lock().as_ref().map(AsRawFd::as_raw_fd);
    if let (Some(dir), Some(lock_fd)) = (cached_dir, cached_fd) {
        let reverified = ensure_nvme_dir_0700(&shared.cfg.nvme_dir, shared.euid)?;
        if reverified != dir {
            return Err(NvmeError::DirectoryUnsafe(format!(
                "kv-nvme-dir '{}' changed canonical target from '{}' to '{}'",
                shared.cfg.nvme_dir.display(),
                dir.display(),
                reverified.display()
            )));
        }
        verify_nvme_lock(&dir, lock_fd, shared.euid)?;
        return Ok((dir, lock_fd));
    }
    let resolved = ensure_nvme_dir_0700(&shared.cfg.nvme_dir, shared.euid)?;
    let lock = acquire_nvme_lock(&resolved, shared.euid)?;
    let raw_fd = lock.as_raw_fd();
    cleanup_stale_segments(&resolved);
    *shared.lock_fd.lock() = Some(lock);
    *shared.resolved_dir.lock() = Some(resolved.clone());
    Ok((resolved, raw_fd))
}

fn plan_epoch_segments(
    cfg: &NvmeConfig,
    nvme_dir: &Path,
    lock_raw_fd: RawFd,
) -> Result<EpochPlan, NvmeError> {
    let weight_sum: u64 = cfg.class_weights.iter().map(|&w| u64::from(w)).sum();
    if weight_sum == 0 {
        return Err(NvmeError::InvalidConfig(
            "kv-ram-class-weights / NVMe class weights sum must be > 0".into(),
        ));
    }
    if cfg.max_disk_bytes == 0 {
        return Err(NvmeError::InvalidConfig(
            "kv-nvme-max-gb must be > 0".into(),
        ));
    }

    // Probe alignment directly on the verified `O_NOFOLLOW` lockfile descriptor (no path re-open!).
    let lock_path = nvme_dir.join(".kachedb-nvme.lock");
    let mut align = probe_dio_alignment(
        lock_raw_fd,
        &lock_path,
        cfg.direct_io,
        cfg.mem_align_override,
        cfg.file_align_override,
    );
    if cfg.force_direct_einval && align.direct_io_supported {
        align.direct_io_supported = false;
        align.file_align = MIN_DIO_ALIGN;
    }

    let mut items = Vec::with_capacity(3);
    let mut total_disk_bytes = 0u64;
    for class in KvSlabClass::ALL {
        let weight = u64::from(cfg.class_weights[class.as_u8() as usize]);
        if weight == 0 {
            continue;
        }
        let class_budget =
            ((u128::from(cfg.max_disk_bytes) * u128::from(weight)) / u128::from(weight_sum)) as u64;
        let stride = disk_slot_stride(class, align.file_align)?;
        let slot_count = (class_budget / stride).min(u64::from(u32::MAX)) as u32;
        if slot_count < 1 {
            return Err(NvmeError::InvalidConfig(format!(
                "NVMe class {:?} budget {} bytes yields 0 slots (stride={} B)",
                class, class_budget, stride
            )));
        }
        let seg_bytes = u64::from(slot_count)
            .checked_mul(stride)
            .ok_or_else(|| NvmeError::InvalidConfig("segment size overflow".into()))?;
        total_disk_bytes = total_disk_bytes
            .checked_add(seg_bytes)
            .ok_or_else(|| NvmeError::InvalidConfig("total NVMe disk bytes overflow".into()))?;
        items.push(SegmentPlanItem {
            class,
            slot_count,
            disk_slot_stride: stride,
            total_bytes: seg_bytes,
        });
    }

    if total_disk_bytes > cfg.max_disk_bytes {
        return Err(NvmeError::InvalidConfig(format!(
            "planned NVMe disk bytes {total_disk_bytes} exceeds max_disk_bytes {}",
            cfg.max_disk_bytes
        )));
    }

    Ok(EpochPlan {
        mem_align: align.mem_align,
        file_align: align.file_align,
        direct_io_supported: align.direct_io_supported,
        items,
        total_disk_bytes,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_epoch_on_disk<F>(
    cfg: &NvmeConfig,
    store_instance_id: u64,
    nvme_dir: &Path,
    boot_epoch_id: u64,
    backend_gen: u64,
    plan: &EpochPlan,
    reaper_tx: &Sender<ReapEpochJob>,
    capacity_probe: F,
) -> Result<NvmeBackendEpoch, ProvisionEpochError>
where
    F: Fn(&Path) -> io::Result<u64>,
{
    let available = capacity_probe(nvme_dir).map_err(|source| ProvisionEpochError {
        err: NvmeError::OsIo {
            op: "statvfs",
            path: nvme_dir.display().to_string(),
            source,
        },
        stranded_paths: Vec::new(),
        stranded_bytes: 0,
    })?;
    if available < plan.total_disk_bytes {
        return Err(ProvisionEpochError {
            err: NvmeError::InsufficientDiskSpace {
                dir: nvme_dir.display().to_string(),
                required: plan.total_disk_bytes,
                available,
            },
            stranded_paths: Vec::new(),
            stranded_bytes: 0,
        });
    }

    let mut segments: [Option<NvmeSegment>; 3] = [None, None, None];
    let mut created_meta: Vec<(PathBuf, u64)> = Vec::with_capacity(plan.items.len());
    let mut effective_kind: Option<NvmeBackendKind> = None;
    let mut effective_mem_align = plan.mem_align;
    let effective_file_align = plan.file_align;

    for item in &plan.items {
        let seg_name = format!(
            "kachedb_nvme_{}_{}_{}.seg",
            boot_epoch_id,
            backend_gen,
            item.class.as_u8()
        );
        let seg_path = nvme_dir.join(seg_name);
        match create_segment_file(
            &seg_path,
            item.total_bytes,
            plan.direct_io_supported,
            Some(plan.mem_align),
            Some(plan.file_align),
            cfg.force_direct_einval,
            cfg.force_dio_setup_error,
            cfg.prefer_io_uring,
            |p| unlink_segment_path_cfg(cfg, p),
        ) {
            Ok(opened) => {
                effective_kind = Some(match effective_kind {
                    Some(NvmeBackendKind::PreadBuffered) => NvmeBackendKind::PreadBuffered,
                    _ => opened.backend_kind,
                });
                effective_mem_align = effective_mem_align.max(opened.alignment.mem_align);
                created_meta.push((opened.path.clone(), item.total_bytes));
                let gen_base = backend_gen.saturating_mul(1_000_000).max(1);
                segments[item.class.as_u8() as usize] = Some(NvmeSegment::new(
                    item.class,
                    opened.file,
                    opened.path,
                    item.slot_count,
                    item.disk_slot_stride,
                    item.total_bytes,
                    gen_base,
                ));
            }
            Err(err) => {
                // Close all earlier segment FDs first, then attempt to unlink every created file.
                // Any file whose unlink fails stays charged and is queued for `epoch_reaper` retry!
                for seg in segments.iter_mut() {
                    let _ = seg.take();
                }
                let mut stranded_paths = Vec::new();
                let mut stranded_bytes = 0u64;
                for (p, bytes) in created_meta {
                    match unlink_segment_path_cfg(cfg, &p) {
                        Ok(()) => {}
                        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                        Err(_) => {
                            stranded_paths.push(p);
                            stranded_bytes = stranded_bytes.saturating_add(bytes);
                        }
                    }
                }
                let root_err = match err {
                    NvmeError::UnlinkFailedAfterSetup {
                        path,
                        reserved_bytes,
                        source,
                    } => {
                        stranded_paths.push(path);
                        stranded_bytes = stranded_bytes.saturating_add(reserved_bytes);
                        *source
                    }
                    other => other,
                };
                return Err(ProvisionEpochError {
                    err: root_err,
                    stranded_paths,
                    stranded_bytes,
                });
            }
        }
    }

    Ok(NvmeBackendEpoch::new(
        store_instance_id,
        backend_gen,
        boot_epoch_id,
        effective_mem_align,
        effective_file_align,
        effective_kind.unwrap_or(NvmeBackendKind::PreadBuffered),
        plan.total_disk_bytes,
        segments,
        reaper_tx.clone(),
    ))
}

fn init_first_epoch<F>(
    shared: &SharedRuntime,
    reaper_tx: &Sender<ReapEpochJob>,
    capacity_probe: F,
) -> Result<(), NvmeError>
where
    F: Fn(&Path) -> io::Result<u64>,
{
    let (nvme_dir, lock_raw_fd) = ensure_dir_and_lock(shared)?;
    let plan = plan_epoch_segments(&shared.cfg, &nvme_dir, lock_raw_fd)?;
    let epoch = match build_epoch_on_disk(
        &shared.cfg,
        shared.store_instance_id,
        &nvme_dir,
        shared.boot_epoch_id,
        1,
        &plan,
        reaper_tx,
        capacity_probe,
    ) {
        Ok(ep) => ep,
        Err(prov_err) => {
            if !prov_err.stranded_paths.is_empty() {
                {
                    let mut st = shared.backend_state.write();
                    st.last_gen = st.last_gen.max(1);
                    st.nvme_reserved_disk_bytes = st
                        .nvme_reserved_disk_bytes
                        .saturating_add(prov_err.stranded_bytes);
                    st.draining_epochs.push(DrainingEpochRecord {
                        backend_gen: 1,
                        weak_epoch: Weak::new(),
                        reserved_disk_bytes: prov_err.stranded_bytes,
                        pending_unlink_paths: prov_err.stranded_paths,
                        reap_in_progress: false,
                    });
                }
                let _ = reaper_tx.send(ReapEpochJob {
                    backend_gen: 0,
                    files: Vec::new(),
                    reserved_disk_bytes: 0,
                });
            }
            return Err(prov_err.err);
        }
    };

    shared.circuit_breaker.lock().reset_for_gen(1);

    let mut st = shared.backend_state.write();
    st.last_gen = 1;
    st.nvme_reserved_disk_bytes = plan.total_disk_bytes;
    st.mode = NvmeOperationalMode::Active;
    st.active_epoch = Some(Arc::new(epoch));
    Ok(())
}

// ─── Circuit Breaker Trip & Dedicated Epoch Reaper ────────────────────────────

fn trip_backend_state(shared: &SharedRuntime, only_if_gen: Option<u64>) -> bool {
    let old_epoch = {
        let mut st = shared.backend_state.write();
        if let Some(expected_gen) = only_if_gen
            && st.active_gen() != Some(expected_gen)
        {
            return false;
        }
        let Some(old) = st.active_epoch.take() else {
            return false;
        };
        st.draining_epochs.push(DrainingEpochRecord {
            backend_gen: old.backend_gen,
            weak_epoch: Arc::downgrade(&old),
            reserved_disk_bytes: old.allocated_disk_bytes,
            pending_unlink_paths: Vec::new(),
            reap_in_progress: false,
        });
        st.mode = NvmeOperationalMode::RuntimeDegraded;
        log::error!(
            "Tier 3 NVMe circuit breaker tripped on backend_gen={}; transitioning to runtime_degraded (draining {} bytes)",
            old.backend_gen,
            old.allocated_disk_bytes
        );
        Some(old)
    };
    // Drop server's strong `Arc<NvmeBackendEpoch>` strictly OUTSIDE `backend_state.write()`.
    drop(old_epoch);
    true
}

fn record_device_outcome(shared: &SharedRuntime, op_epoch_gen: u64, ok: bool) {
    let should_trip =
        shared
            .circuit_breaker
            .lock()
            .record_for_gen(op_epoch_gen, ok, Instant::now());
    if should_trip {
        trip_backend_state(shared, Some(op_epoch_gen));
    }
}

fn unlink_segment_path_cfg(cfg: &NvmeConfig, path: &Path) -> io::Result<()> {
    match cfg.unlink_hook {
        Some(ref hook) => hook(path),
        None => std::fs::remove_file(path),
    }
}

fn try_unlink_once(shared: &SharedRuntime, path: &Path) -> Result<(), io::Error> {
    match unlink_segment_path_cfg(&shared.cfg, path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

fn has_pending_unlinks(shared: &SharedRuntime) -> bool {
    shared
        .backend_state
        .read()
        .draining_epochs
        .iter()
        .any(|rec| !rec.pending_unlink_paths.is_empty())
}

/// Claims pending unlink paths briefly under `backend_state.write()`, executes all filesystem
/// `unlink` calls holding ZERO locks, and then releases `nvme_reserved_disk_bytes` for any
/// epoch whose files have all been removed.
fn sweep_pending_unlinks(shared: &SharedRuntime) {
    let claimed: Vec<(u64, Vec<PathBuf>, u64)> = {
        let mut st = shared.backend_state.write();
        let mut batch = Vec::new();
        for rec in &mut st.draining_epochs {
            if !rec.pending_unlink_paths.is_empty() && !rec.reap_in_progress {
                rec.reap_in_progress = true;
                let paths = std::mem::take(&mut rec.pending_unlink_paths);
                batch.push((rec.backend_gen, paths, rec.reserved_disk_bytes));
            }
        }
        batch
    };

    if claimed.is_empty() {
        return;
    }

    // Perform filesystem `unlink` calls completely OUTSIDE all locks!
    let mut outcomes: Vec<(u64, Vec<PathBuf>, u64)> = Vec::with_capacity(claimed.len());
    for (backend_gen, paths, reserved_bytes) in claimed {
        let mut remaining = Vec::new();
        for path in paths {
            if let Err(err) = try_unlink_once(shared, &path) {
                log::warn!(
                    "epoch_reaper retry unlink failed for '{}' (backend_gen={backend_gen}): {err}",
                    path.display()
                );
                remaining.push(path);
            }
        }
        outcomes.push((backend_gen, remaining, reserved_bytes));
    }

    let mut st = shared.backend_state.write();
    for (backend_gen, remaining, reserved_bytes) in outcomes {
        if let Some(pos) = st
            .draining_epochs
            .iter()
            .position(|rec| rec.backend_gen == backend_gen)
        {
            if remaining.is_empty() && st.draining_epochs[pos].pending_unlink_paths.is_empty() {
                st.draining_epochs.remove(pos);
                st.nvme_reserved_disk_bytes =
                    st.nvme_reserved_disk_bytes.saturating_sub(reserved_bytes);
                log::info!(
                    "epoch_reaper retry reclaimed backend_gen={} ({} bytes released, remaining reserved={} bytes)",
                    backend_gen,
                    reserved_bytes,
                    st.nvme_reserved_disk_bytes
                );
            } else {
                st.draining_epochs[pos]
                    .pending_unlink_paths
                    .extend(remaining);
                st.draining_epochs[pos].reap_in_progress = false;
            }
        }
    }
}

fn process_reap_job(job: ReapEpochJob, shared: &SharedRuntime) {
    // Wake-up nudge for failed provisioning paths -> run lock-free sweep immediately.
    if job.backend_gen == 0 && job.files.is_empty() {
        sweep_pending_unlinks(shared);
        return;
    }

    let mut failed_paths = Vec::new();

    // 1. Explicitly close every FD and retry unlinking holding ZERO locks!
    for (file, path) in job.files {
        drop(file);
        let mut unlinked = false;
        for attempt in 0..REAPER_RETRY_MAX {
            match try_unlink_once(shared, &path) {
                Ok(()) => {
                    unlinked = true;
                    break;
                }
                Err(e) => {
                    log::error!(
                        "epoch_reaper unlink attempt {}/{} failed for '{}': {e}",
                        attempt + 1,
                        REAPER_RETRY_MAX,
                        path.display()
                    );
                    thread::sleep(Duration::from_millis(
                        REAPER_RETRY_BASE_MS.saturating_mul(1u64 << attempt),
                    ));
                }
            }
        }
        if !unlinked {
            failed_paths.push(path);
        }
    }

    // 2. Acquire `backend_state.write()` to either release `reserved_disk_bytes` (when all unlinked)
    //    or record `failed_paths` on `DrainingEpochRecord` for subsequent background/reopen retries.
    let mut st = shared.backend_state.write();
    if failed_paths.is_empty() {
        let before_len = st.draining_epochs.len();
        st.draining_epochs
            .retain(|rec| rec.backend_gen != job.backend_gen);
        if st.draining_epochs.len() < before_len {
            st.nvme_reserved_disk_bytes = st
                .nvme_reserved_disk_bytes
                .saturating_sub(job.reserved_disk_bytes);
        }
        log::info!(
            "epoch_reaper reclaimed backend_gen={} ({} bytes released, remaining reserved={} bytes)",
            job.backend_gen,
            job.reserved_disk_bytes,
            st.nvme_reserved_disk_bytes
        );
    } else {
        if let Some(rec) = st
            .draining_epochs
            .iter_mut()
            .find(|rec| rec.backend_gen == job.backend_gen)
        {
            rec.pending_unlink_paths.extend(failed_paths);
        }
        log::error!(
            "epoch_reaper retained {} reserved bytes for backend_gen={} (scheduled retry for failed unlinks)",
            job.reserved_disk_bytes,
            job.backend_gen
        );
    }
}

fn run_epoch_reaper(rx: Receiver<ReapEpochJob>, shared: Arc<SharedRuntime>) {
    loop {
        if has_pending_unlinks(&shared) {
            match rx.recv_timeout(Duration::from_millis(REAPER_PENDING_SWEEP_MS)) {
                Ok(job) => process_reap_job(job, &shared),
                Err(RecvTimeoutError::Timeout) => sweep_pending_unlinks(&shared),
                Err(RecvTimeoutError::Disconnected) => {
                    sweep_pending_unlinks(&shared);
                    break;
                }
            }
        } else {
            match rx.recv() {
                Ok(job) => process_reap_job(job, &shared),
                Err(_) => {
                    sweep_pending_unlinks(&shared);
                    break;
                }
            }
        }
    }
}

// ─── Dedicated I/O Worker Threads (Offset-Aware KVB1 Rewrite) ─────────────────

/// Unwind-safe RAII guard ensuring `inflight` and byte/op gauges are ALWAYS decremented
/// even if a worker step or user callback unwinds.
struct WorkerOpAccountingGuard<'a> {
    shared: &'a SharedRuntime,
    ops_gauge: &'a SatGauge,
    bytes_gauge: &'a SatGauge,
    transfer_bytes: u64,
}

impl Drop for WorkerOpAccountingGuard<'_> {
    fn drop(&mut self) {
        self.ops_gauge.fetch_sub_sat(1);
        self.bytes_gauge.fetch_sub_sat(self.transfer_bytes);
        self.shared
            .metrics
            .total_inflight_bytes
            .fetch_sub_sat(self.transfer_bytes);
        self.shared.inflight.dec();
    }
}

fn run_io_worker(rx: Receiver<WorkerJob>, shared: Arc<SharedRuntime>, enable_io_uring: bool) {
    let mut executor = WorkerIoExecutor::new(enable_io_uring);
    for job in rx {
        match job {
            WorkerJob::Spill(spill) => handle_spill(&mut executor, &shared, spill),
            WorkerJob::Promote(promote) => handle_promote(&mut executor, &shared, promote),
        }
    }
}

fn handle_spill(executor: &mut WorkerIoExecutor, shared: &SharedRuntime, job: SpillJob) {
    let SpillJob {
        op_id,
        ram_src,
        epoch,
        size_class,
        slot_index,
        dst_generation,
        payload_bytes,
        transfer_bytes,
        on_complete,
    } = job;

    let accounting_guard = WorkerOpAccountingGuard {
        shared,
        ops_gauge: &shared.metrics.inflight_spill_ops,
        bytes_gauge: &shared.metrics.inflight_spill_bytes,
        transfer_bytes,
    };

    let epoch_gen = epoch.backend_gen;
    let res = execute_spill(
        executor,
        shared,
        op_id,
        &ram_src,
        &epoch,
        size_class,
        slot_index,
        dst_generation,
        payload_bytes,
        transfer_bytes as usize,
    );

    // Transition per-slot `Writing -> Ready / Failed` (or reclaim to `free_list` if handle dropped
    // mid-flight) BEFORE invoking `post_io_hook` or `on_complete` so downstream promotions see `Ready`.
    epoch.finish_spill(
        size_class,
        slot_index,
        dst_generation,
        res.as_ref().ok().map(|c| c.nvme_crc32),
    );

    if let Some(ref hook) = shared.cfg.post_io_hook
        && catch_unwind(AssertUnwindSafe(|| hook(op_id))).is_err()
    {
        log::error!("NVMe post_io_hook panicked (op_id={op_id}); worker isolated panic");
    }

    match &res {
        Ok(_) => record_device_outcome(shared, epoch_gen, true),
        Err(failure) => {
            if failure.counts_toward_circuit_breaker() {
                shared
                    .metrics
                    .nvme_runtime_io_errors
                    .fetch_add(1, Ordering::Relaxed);
                shared
                    .metrics
                    .nvme_write_errors
                    .fetch_add(1, Ordering::Relaxed);
                record_device_outcome(shared, epoch_gen, false);
            }
        }
    }

    drop(epoch);
    if catch_unwind(AssertUnwindSafe(|| on_complete(res))).is_err() {
        log::error!(
            "NVMe spill completion callback panicked (op_id={op_id}); worker isolated panic and continues"
        );
    }
    drop(accounting_guard);
}

#[allow(clippy::too_many_arguments)]
fn execute_spill(
    executor: &mut WorkerIoExecutor,
    shared: &SharedRuntime,
    op_id: u64,
    ram_src: &AlignedRamSliceRef,
    epoch: &Arc<NvmeBackendEpoch>,
    size_class: KvSlabClass,
    slot_index: u32,
    dst_generation: u64,
    payload_bytes: u32,
    transfer_len: usize,
) -> Result<SpillCompletion, NvmeIoFailure> {
    let seg = epoch.segment(size_class).ok_or_else(|| {
        NvmeIoFailure::new(
            NvmeIoErrorKind::EpochInactive,
            format!("segment {:?} disabled", size_class),
        )
    })?;
    let file_offset = seg
        .slot_offset(slot_index)
        .map_err(|e| NvmeIoFailure::new(NvmeIoErrorKind::InvalidSourceFrame, e.to_string()))?;

    let payload_len = payload_bytes as usize;
    let needed_ram = SLOT_PAYLOAD_OFFSET
        .checked_add(payload_len)
        .ok_or_else(|| {
            NvmeIoFailure::new(NvmeIoErrorKind::InvalidSourceFrame, "payload overflow")
        })?;
    if ram_src.slot_len() < needed_ram || ram_src.payload_bytes() != payload_bytes {
        return Err(NvmeIoFailure::new(
            NvmeIoErrorKind::InvalidSourceFrame,
            "source RAM slice bounds check failed",
        ));
    }

    let mut bounce = AlignedBuffer::new_zeroed(transfer_len, epoch.mem_align)
        .map_err(|e| NvmeIoFailure::new(NvmeIoErrorKind::DeviceIo, e.to_string()))?;

    // 1. Copy source RAM header (128 B) and payload (`payload_bytes` at `+4096`) via raw copy
    //    into our private aligned bounce buffer (`+file_align`). NEVER mutate source RAM!
    let mut src_hdr_buf = [0u8; KVB1_HEADER_BYTES];
    let file_align = epoch.file_align;
    // SAFETY: `AlignedRamSliceRef`'s immutable private fields guarantee
    // `[ram_src.ptr, ram_src.ptr + SLOT_PAYLOAD_OFFSET + payload_len)` is valid and readable
    // for the entire spill duration, and `bounce` is exclusively owned with `len >= file_align + payload_len`.
    unsafe {
        std::ptr::copy_nonoverlapping(ram_src.ptr, src_hdr_buf.as_mut_ptr(), KVB1_HEADER_BYTES);
        std::ptr::copy_nonoverlapping(
            ram_src.ptr.add(SLOT_PAYLOAD_OFFSET),
            bounce.as_mut_ptr().add(file_align),
            payload_len,
        );
    }

    // 2. Validate source RAM `KVB1` header, generation, boot_epoch, key_digest, and CRC32.
    let src_hdr = Kvb1Header::decode(&src_hdr_buf)
        .map_err(|e| NvmeIoFailure::new(NvmeIoErrorKind::InvalidSourceFrame, e.to_string()))?;
    if src_hdr.boot_epoch_id != epoch.boot_epoch_id
        || src_hdr.generation != ram_src.ram_generation()
        || src_hdr.key_digest != ram_src.expected_key_digest()
        || src_hdr.payload_bytes != payload_bytes
    {
        return Err(NvmeIoFailure::new(
            NvmeIoErrorKind::InvalidSourceFrame,
            "source RAM header epoch/generation/digest/size mismatch",
        ));
    }
    src_hdr
        .verify_payload_crc(&src_hdr_buf, &bounce[file_align..file_align + payload_len])
        .map_err(|e| NvmeIoFailure::new(NvmeIoErrorKind::InvalidSourceFrame, e.to_string()))?;

    // 3. Construct fresh NVMe-tier `KVB1` header with `generation = dst_generation` and recomputed CRC32.
    let nvme_hdr = Kvb1Header::new_with_payload(
        src_hdr.key_digest,
        src_hdr.dtype,
        src_hdr.kv_layout,
        src_hdr.layer_group_id,
        src_hdr.expected_groups,
        src_hdr.layer_start,
        src_hdr.num_layers_in_group,
        src_hdr.block_size,
        src_hdr.num_heads,
        src_hdr.head_dim,
        epoch.boot_epoch_id,
        dst_generation,
        &bounce[file_align..file_align + payload_len],
    )
    .map_err(|e| NvmeIoFailure::new(NvmeIoErrorKind::InvalidSourceFrame, e.to_string()))?;
    let nvme_crc32 = nvme_hdr.crc32;
    bounce[..KVB1_HEADER_BYTES].copy_from_slice(&nvme_hdr.encode());

    // 4. Write aligned bounce frame (`header @ +0`, `payload @ +file_align`) to NVMe segment.
    let io_start = Instant::now();
    executor
        .write_at(
            epoch,
            seg.raw_fd(),
            epoch.backend_kind,
            bounce,
            file_offset,
            size_class.as_u8() as u16,
            shared.cfg.fault_injector.as_ref(),
        )
        .map_err(map_nvme_err_to_io_failure)?;
    let device_write_us = io_start.elapsed().as_micros() as u64;

    Ok(SpillCompletion {
        op_id,
        backend_gen: epoch.backend_gen,
        nvme_crc32,
        device_write_us,
    })
}

fn handle_promote(executor: &mut WorkerIoExecutor, shared: &SharedRuntime, job: PromoteJob) {
    let PromoteJob {
        op_id,
        started_at,
        epoch,
        size_class,
        slot_index,
        src_generation,
        expected_nvme_crc32,
        payload_bytes,
        transfer_bytes,
        ram_dst,
        ram_dst_gen,
        on_complete,
    } = job;

    let accounting_guard = WorkerOpAccountingGuard {
        shared,
        ops_gauge: &shared.metrics.inflight_promote_ops,
        bytes_gauge: &shared.metrics.inflight_promote_bytes,
        transfer_bytes,
    };

    let epoch_gen = epoch.backend_gen;
    let res = execute_promote(
        executor,
        shared,
        op_id,
        started_at,
        &epoch,
        size_class,
        slot_index,
        src_generation,
        expected_nvme_crc32,
        payload_bytes,
        transfer_bytes as usize,
        &ram_dst,
        ram_dst_gen,
    );

    // Release per-slot `active_promotes` pin (and reclaim `slot_index` if handle dropped mid-read).
    epoch.finish_promote(size_class, slot_index, src_generation);

    if let Some(ref hook) = shared.cfg.post_io_hook
        && catch_unwind(AssertUnwindSafe(|| hook(op_id))).is_err()
    {
        log::error!("NVMe post_io_hook panicked (op_id={op_id}); worker isolated panic");
    }

    match &res {
        Ok(comp) => {
            shared.metrics.device_read_us.record_us(comp.device_read_us);
            shared.metrics.promote_e2e_us.record_us(comp.e2e_us);
            record_device_outcome(shared, epoch_gen, true);
        }
        Err(failure) => {
            if failure.kind == NvmeIoErrorKind::CorruptData {
                shared
                    .metrics
                    .nvme_crc_errors
                    .fetch_add(1, Ordering::Relaxed);
            }
            if failure.counts_toward_circuit_breaker() {
                shared
                    .metrics
                    .nvme_runtime_io_errors
                    .fetch_add(1, Ordering::Relaxed);
                shared
                    .metrics
                    .nvme_read_errors
                    .fetch_add(1, Ordering::Relaxed);
                record_device_outcome(shared, epoch_gen, false);
            }
        }
    }

    drop(epoch);
    if catch_unwind(AssertUnwindSafe(|| on_complete(res))).is_err() {
        log::error!(
            "NVMe promote completion callback panicked (op_id={op_id}); worker isolated panic and continues"
        );
    }
    drop(accounting_guard);
}

#[allow(clippy::too_many_arguments)]
fn execute_promote(
    executor: &mut WorkerIoExecutor,
    shared: &SharedRuntime,
    op_id: u64,
    started_at: Instant,
    epoch: &Arc<NvmeBackendEpoch>,
    size_class: KvSlabClass,
    slot_index: u32,
    src_generation: u64,
    expected_nvme_crc32: u32,
    payload_bytes: u32,
    transfer_len: usize,
    ram_dst: &AlignedRamSliceMut,
    ram_dst_gen: u64,
) -> Result<PromoteCompletion, NvmeIoFailure> {
    let seg = epoch.segment(size_class).ok_or_else(|| {
        NvmeIoFailure::new(
            NvmeIoErrorKind::EpochInactive,
            format!("segment {:?} disabled", size_class),
        )
    })?;
    let file_offset = seg
        .slot_offset(slot_index)
        .map_err(|e| NvmeIoFailure::new(NvmeIoErrorKind::CorruptData, e.to_string()))?;

    let payload_len = payload_bytes as usize;
    let needed_ram = SLOT_PAYLOAD_OFFSET
        .checked_add(payload_len)
        .ok_or_else(|| NvmeIoFailure::new(NvmeIoErrorKind::CorruptData, "payload overflow"))?;
    if ram_dst.slot_len() < needed_ram {
        return Err(NvmeIoFailure::new(
            NvmeIoErrorKind::CorruptData,
            "destination RAM slice bounds check failed",
        ));
    }

    let bounce = AlignedBuffer::new_zeroed(transfer_len, epoch.mem_align)
        .map_err(|e| NvmeIoFailure::new(NvmeIoErrorKind::DeviceIo, e.to_string()))?;

    // 1. Read aligned NVMe slot into `mem_align` bounce buffer.
    let io_start = Instant::now();
    let bounce = executor
        .read_at(
            epoch,
            seg.raw_fd(),
            epoch.backend_kind,
            bounce,
            file_offset,
            size_class.as_u8() as u16,
            shared.cfg.fault_injector.as_ref(),
        )
        .map_err(map_nvme_err_to_io_failure)?;
    let device_read_us = io_start.elapsed().as_micros() as u64;

    // 2. Validate NVMe `KVB1` header, boot_epoch, generation, key_digest, expected CRC, reserved zeros, & payload CRC32.
    let file_align = epoch.file_align;
    let nvme_hdr = Kvb1Header::decode(&bounce[..KVB1_HEADER_BYTES])
        .map_err(|e| NvmeIoFailure::new(NvmeIoErrorKind::CorruptData, e.to_string()))?;
    if nvme_hdr.boot_epoch_id != epoch.boot_epoch_id
        || nvme_hdr.generation != src_generation
        || nvme_hdr.key_digest != ram_dst.expected_key_digest()
        || nvme_hdr.payload_bytes != payload_bytes
        || nvme_hdr.crc32 != expected_nvme_crc32
    {
        return Err(NvmeIoFailure::new(
            NvmeIoErrorKind::CorruptData,
            "NVMe KVB1 header epoch/generation/digest/size/crc mismatch",
        ));
    }
    nvme_hdr
        .verify_payload_crc(
            &bounce[..KVB1_HEADER_BYTES],
            &bounce[file_align..file_align + payload_len],
        )
        .map_err(|e| NvmeIoFailure::new(NvmeIoErrorKind::CorruptData, e.to_string()))?;

    // 3. Build fresh RAM-tier `KVB1` header (`generation = ram_dst_gen`, recomputed CRC32) and
    //    copy payload to RAM `+4096` + header to RAM `+0`.
    let ram_hdr = Kvb1Header::new_with_payload(
        nvme_hdr.key_digest,
        nvme_hdr.dtype,
        nvme_hdr.kv_layout,
        nvme_hdr.layer_group_id,
        src_expected_groups(&nvme_hdr),
        nvme_hdr.layer_start,
        nvme_hdr.num_layers_in_group,
        nvme_hdr.block_size,
        nvme_hdr.num_heads,
        nvme_hdr.head_dim,
        epoch.boot_epoch_id,
        ram_dst_gen,
        &bounce[file_align..file_align + payload_len],
    )
    .map_err(|e| NvmeIoFailure::new(NvmeIoErrorKind::CorruptData, e.to_string()))?;
    let ram_hdr_bytes = ram_hdr.encode();

    // SAFETY: Caller's `AlignedRamSliceMut` guarantees exclusive write ownership of
    // `[ram_dst.ptr, ram_dst.ptr + SLOT_PAYLOAD_OFFSET + payload_len)`, verified above.
    unsafe {
        std::ptr::copy_nonoverlapping(ram_hdr_bytes.as_ptr(), ram_dst.ptr, KVB1_HEADER_BYTES);
        std::ptr::copy_nonoverlapping(
            bounce.as_ptr().add(file_align),
            ram_dst.ptr.add(SLOT_PAYLOAD_OFFSET),
            payload_len,
        );
    }

    Ok(PromoteCompletion {
        op_id,
        backend_gen: epoch.backend_gen,
        ram_header: ram_hdr,
        device_read_us,
        e2e_us: started_at.elapsed().as_micros() as u64,
    })
}

#[inline]
const fn src_expected_groups(hdr: &Kvb1Header) -> u16 {
    hdr.expected_groups
}

fn map_nvme_err_to_io_failure(err: NvmeError) -> NvmeIoFailure {
    match err {
        NvmeError::ShortIo { expected, actual } => NvmeIoFailure::new(
            NvmeIoErrorKind::ShortIo,
            format!("short NVMe I/O: expected {expected}, actual {actual}"),
        ),
        NvmeError::OsIo { op, path, source } => {
            NvmeIoFailure::from_io(NvmeIoErrorKind::DeviceIo, &source, &format!("{op} {path}"))
        }
        NvmeError::InvalidKvb1(e) => {
            NvmeIoFailure::new(NvmeIoErrorKind::CorruptData, e.to_string())
        }
        other => NvmeIoFailure::new(NvmeIoErrorKind::DeviceIo, other.to_string()),
    }
}

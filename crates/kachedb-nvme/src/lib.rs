//! `kachedb-nvme` — Volatile Tier 3 NVMe warm block store (`C-04`, Milestone 1).
//!
//! Provides:
//! - Independent direct-I/O alignment probing (`statx(STATX_DIOALIGN)` / `fstatvfs` on Linux;
//!   `F_NOCACHE` on macOS) with logged fallback to buffered `pread`/`pwrite` + `POSIX_FADV_DONTNEED`.
//! - Offset-aware Tier 2 (`RAM +4096`) ↔ Tier 3 (`NVMe +file_align`) transfers with fresh
//!   `KVB1` header & IEEE 802.3 CRC32 rewriting without ever mutating live RAM headers.
//! - Multi-epoch lifecycle (`NvmeBackendEpoch`, `Weak`-tracked `draining_epochs`, lock-free
//!   `Drop` → dedicated `epoch_reaper` close/unlink/reclaim, device circuit breaker, and
//!   serialized atomic `KVADMIN NVME REOPEN` with failure rollback).

pub mod align;
pub mod backend;
pub mod circuit;
pub mod epoch;
pub mod error;
pub mod metrics;
pub mod store;

pub use align::{
    AlignedBuffer, DioAlignment, MAX_DIRECT_FILE_ALIGN, MIN_DIO_ALIGN, aligned_transfer_len,
    disk_slot_stride, probe_dio_alignment,
};
pub use backend::{FaultInjector, InjectedFault, IoDirection, NvmeBackendKind};
pub use circuit::{DeviceCircuitBreaker, MAX_WINDOW_SAMPLES};
pub use epoch::{
    DrainingEpochRecord, NvmeBackendEpoch, NvmeBackendState, NvmeOperationalMode, NvmeSegment,
    NvmeSlotAllocator, NvmeSlotHandle, NvmeSlotPhase,
};
pub use error::{NvmeError, NvmeIoErrorKind, NvmeIoFailure, NvmeReopenError, NvmeSubmitError};
pub use metrics::{NvmeMetrics, NvmeMetricsSnapshot};
pub use store::{
    AlignedRamSliceMut, AlignedRamSliceRef, NvmeConfig, NvmeStore, PostIoHook, PromoteCallback,
    PromoteCompletion, ReopenHook, SpillCallback, SpillCompletion, UnlinkHook,
};

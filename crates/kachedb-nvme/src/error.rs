//! Typed error definitions for Tier 3 NVMe block storage (`C-04`).

use std::io;

use kachedb_proto_tensor::ProtoTensorError;
use thiserror::Error;

/// Errors returned by NVMe configuration, provisioning, slot allocation, or low-level I/O.
#[derive(Debug, Error)]
pub enum NvmeError {
    #[error("invalid NVMe configuration: {0}")]
    InvalidConfig(String),
    #[error("unsafe NVMe directory: {0}")]
    DirectoryUnsafe(String),
    #[error("NVMe directory lock held by another server: {0}")]
    LockHeld(String),
    #[error("insufficient disk space in {dir}: need {required} bytes, available {available} bytes")]
    InsufficientDiskSpace {
        dir: String,
        required: u64,
        available: u64,
    },
    #[error("NVMe slab class {0} is disabled")]
    ClassDisabled(u8),
    #[error("NVMe slab class {0} has no free slots")]
    ClassExhausted(u8),
    #[error("invalid NVMe slot index {slot_index} for class {class}")]
    InvalidSlotIndex { class: u8, slot_index: u32 },
    #[error("payload_bytes {payload_bytes} exceeds class maximum {max_payload}")]
    PayloadExceedsClassMax {
        payload_bytes: u32,
        max_payload: u32,
    },
    #[error("KVB1 validation failed: {0}")]
    InvalidKvb1(#[from] ProtoTensorError),
    #[error("key_digest mismatch on tier transfer")]
    KeyDigestMismatch,
    #[error("short NVMe I/O: expected {expected} bytes, transferred {actual} bytes")]
    ShortIo { expected: usize, actual: usize },
    #[error("NVMe backend is degraded or inactive")]
    Degraded,
    #[error("NVMe epoch mismatch (expected {expected}, got {actual})")]
    EpochMismatch { expected: u64, actual: u64 },
    #[error("OS I/O error during {op} on {path}: {source}")]
    OsIo {
        op: &'static str,
        path: String,
        #[source]
        source: io::Error,
    },
    #[error(
        "segment setup failed and cleanup unlink failed for '{path}' ({reserved_bytes} bytes): {source}"
    )]
    UnlinkFailedAfterSetup {
        path: std::path::PathBuf,
        reserved_bytes: u64,
        #[source]
        source: Box<NvmeError>,
    },
}

/// Errors returned synchronously by `submit_spill` / `submit_promote`.
///
/// These admission/backpressure errors MUST NOT feed the device I/O circuit breaker (`C-04`).
#[derive(Debug, Error, PartialEq, Eq, Clone)]
pub enum NvmeSubmitError {
    #[error("NVMe I/O queue is full")]
    QueueFull,
    #[error("NVMe max in-flight byte budget exceeded")]
    InflightBytesExceeded,
    #[error("NVMe backend is degraded or inactive")]
    Degraded,
    #[error("NVMe store is shutting down")]
    Shutdown,
    #[error("invalid NVMe slot state: {0}")]
    InvalidSlotState(String),
    #[error("invalid submission argument: {0}")]
    InvalidArgument(String),
}

/// Errors returned by serialized `KVADMIN NVME REOPEN` (`C-03`, `C-04`).
#[derive(Debug, Error, PartialEq, Eq, Clone)]
pub enum NvmeReopenError {
    #[error("kv_nvme_reopen_in_progress")]
    ReopenInProgress,
    #[error("kv_nvme_already_active")]
    AlreadyActive,
    #[error("kv_nvme_draining_capacity_exceeded")]
    DrainingCapacityExceeded {
        reserved: u64,
        requested: u64,
        limit: u64,
    },
    #[error("kv_nvme_io_error: {0}")]
    Io(String),
    #[error("NVMe store is shutting down")]
    Shutdown,
}

impl NvmeReopenError {
    /// Returns the canonical RESP `-ERR ...` payload without leading `-`.
    pub fn to_resp_error(&self) -> String {
        match self {
            Self::ReopenInProgress => "ERR kv_nvme_reopen_in_progress".to_string(),
            Self::AlreadyActive => "ERR kv_nvme_already_active".to_string(),
            Self::DrainingCapacityExceeded { .. } => {
                "ERR kv_nvme_draining_capacity_exceeded".to_string()
            }
            Self::Io(_) | Self::Shutdown => "ERR kv_nvme_io_error".to_string(),
        }
    }
}

/// Device-level I/O failure reported asynchronously to spill/promote completion callbacks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NvmeIoErrorKind {
    /// Device read/write error (`EIO`, `ENOSPC`, etc.) — feeds circuit breaker.
    DeviceIo,
    /// Short read or short write — feeds circuit breaker.
    ShortIo,
    /// Corrupt on-disk header, reserved bytes, generation, key digest, or CRC32 — feeds circuit breaker.
    CorruptData,
    /// Source RAM header/CRC invalid prior to disk write — does NOT indicate a broken NVMe device.
    InvalidSourceFrame,
    /// Target epoch was deactivated or torn down before I/O could execute.
    EpochInactive,
}

/// Structured async I/O error passed to completion callbacks.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{kind:?}: {message}")]
pub struct NvmeIoFailure {
    pub kind: NvmeIoErrorKind,
    pub message: String,
    pub raw_os_error: Option<i32>,
}

impl NvmeIoFailure {
    pub fn new(kind: NvmeIoErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            raw_os_error: None,
        }
    }

    pub fn from_io(kind: NvmeIoErrorKind, err: &io::Error, context: &str) -> Self {
        Self {
            kind,
            message: format!("{context}: {err}"),
            raw_os_error: err.raw_os_error(),
        }
    }

    /// Returns `true` if this failure represents a real NVMe device/media error
    /// that must feed the circuit breaker (`C-04`, §3.4).
    #[inline]
    pub fn counts_toward_circuit_breaker(&self) -> bool {
        matches!(
            self.kind,
            NvmeIoErrorKind::DeviceIo | NvmeIoErrorKind::ShortIo | NvmeIoErrorKind::CorruptData
        )
    }
}

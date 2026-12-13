//! OS-authenticated worker session state and atomic pre-mutation `op_table` (`BR1.3`, `BR3.2`, `BR3.3`).

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use crate::namespace::NamespaceState;

/// Sliding idempotency window width `W` (`C-03`, `BR3.2`).
pub const OP_WINDOW_W: u64 = 128;
/// Maximum retained terminal (`Completed` / `CancelledByReleaseOp`) op records per session (`C-03`).
pub const OP_TERMINAL_CACHE_CAP: usize = 1024;

/// Process liveness state driven by Linux `pidfd` `POLLIN` or macOS worker lockfile `flock`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LivenessState {
    Alive,
    Retiring,
    ProcessDead,
}

/// Wire reply element for `KVALLOC` and `KVRECOVER("active")`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllocSlotReply {
    pub boot_epoch_id: u64,
    pub arena_id: u16,
    pub slot_idx: u32,
    pub generation: u64,
    pub lease_id: u64,
    pub lease_ttl_ms: u64,
}

/// Per-group read lease tuple returned by `KVLEASE`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadGroupLeaseReply {
    pub read_lease_id: u64,
    pub arena_id: u16,
    pub slot_idx: u32,
    pub generation: u64,
    pub layer_group_id: u16,
    pub payload_bytes: u32,
    pub crc32: u32,
}

/// Per-logical-block read lease result returned by `KVLEASE`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeasedBlockReply {
    pub logical_idx: usize,
    pub manifest_gen: u64,
    pub lease_ttl_ms: u64,
    pub groups: Vec<ReadGroupLeaseReply>,
}

/// Top-level reply for `KVLEASE`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeaseBatchReply {
    pub contiguous_ready_blocks: usize,
    pub blocks: Vec<LeasedBlockReply>,
}

/// Per-lease 8-tuple reply returned by `KVHANDOFF` (`functional-spec.md`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HandoffLeaseReply {
    pub read_lease_id: u64,
    pub arena_id: u16,
    pub slot_idx: u32,
    pub generation: u64,
    pub layer_group_id: u16,
    pub payload_bytes: u32,
    pub crc32: u32,
    pub remaining_ttl_ms: u64,
}

/// Canonical 5-state reply union for `KVRECOVER` (`C-03`, `reliability-design.md`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecoverReply {
    Active(Vec<AllocSlotReply>),
    Committed(u64),
    InProgress,
    HandedOff,
    Expired,
}

/// Constant-size terminal result. Lease replies are reconstructed from live holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpReceipt {
    Alloc,
    Commit(u64),
    Lease { blocks: usize, groups: usize },
    Handoff,
}

/// State of an individual `client_op_id` tracked in `KvSession`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpState {
    InFlight {
        cancel_requested_quiesced: Option<u8>,
    },
    PublishingCommit,
    Completed(OpReceipt),
    CancelledByReleaseOp,
    CancelledBeforeClaim,
}

/// Per-session idempotency claim and cached terminal response (`SessionOpRecord`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionOpRecord {
    pub client_op_id: u64,
    pub cmd_fingerprint: [u8; 32],
    pub op_state: OpState,
}

/// Authenticated local worker session owning operation-idempotency history and liveness state.
#[derive(Debug)]
pub struct KvSession {
    pub session_id: String,
    pub peer_uid: u32,
    pub peer_gid: u32,
    pub peer_pid: u32,
    pub namespace_scope: String,
    pub(crate) namespace: Option<Arc<NamespaceState>>,
    pub liveness_state: LivenessState,
    pub max_seen_op_id: u64,
    pub retired_before_op_id: u64,
    /// Active in-flight claims (never evicted by the 1,024 terminal cache bound).
    pub in_flight_ops: HashMap<u64, SessionOpRecord>,
    /// Terminal records (`Completed` / `CancelledByReleaseOp`), bounded at 1,024 entries.
    pub terminal_ops: BTreeMap<u64, SessionOpRecord>,
}

impl KvSession {
    pub fn new(
        session_id: String,
        peer_uid: u32,
        peer_gid: u32,
        peer_pid: u32,
        namespace_scope: String,
    ) -> Self {
        Self {
            session_id,
            peer_uid,
            peer_gid,
            peer_pid,
            namespace_scope,
            namespace: None,
            liveness_state: LivenessState::Alive,
            max_seen_op_id: 0,
            retired_before_op_id: 0,
            in_flight_ops: HashMap::new(),
            terminal_ops: BTreeMap::new(),
        }
    }

    /// Records a constant-size receipt and enforces the terminal record limit.
    pub fn record_terminal(&mut self, record: SessionOpRecord) {
        self.in_flight_ops.remove(&record.client_op_id);
        self.terminal_ops.insert(record.client_op_id, record);
        if self.terminal_ops.len() > OP_TERMINAL_CACHE_CAP
            && let Some((oldest_id, _)) = self.terminal_ops.pop_first()
        {
            self.retired_before_op_id = self.retired_before_op_id.max(oldest_id);
        }
    }
}

//! `kachedb-kv` — Tier-2 KV-cache manifest, session idempotency, and lease orchestrator.
//!
//! Coordinates per-session operation idempotency (`op_table`), individual per-lease
//! slot holds, atomic multi-group manifest publication, cross-process `KVHANDOFF`,
//! quarantine enforcement, and OS process-death reclamation over `/dev/shm` arenas.

pub mod lease;
pub mod manifest;
pub mod metrics;
mod namespace;
pub mod orchestrator;
pub mod session;
pub mod tier_coordinator;

pub use lease::{LeaseKind, QuarantineState, SlotLease};
pub use manifest::{
    BlockEntry, BlockLocation, BlockManifest, KvBlockTierStatus, ManifestKey, NUM_MANIFEST_SHARDS,
    RamSlotHandle, TierState, compute_v1_radix_scope_key,
};
pub use metrics::{KvCacheMetricsSnapshot, KvMetrics};
pub use namespace::{NamespaceInfo, NamespaceInvalidation, audit_namespace_invalidation_rejection};
pub use orchestrator::{
    CommitGroupSpec, HelloReply, KvCacheOrchestrator, KvError, KvOrchestratorConfig,
    MAX_KV_BATCH_ITEMS, PeerCreds, validate_kv_namespace, validate_kv_session_id,
};
pub use session::{
    AllocSlotReply, HandoffLeaseReply, KvSession, LeaseBatchReply, LeasedBlockReply, LivenessState,
    OP_TERMINAL_CACHE_CAP, OP_WINDOW_W, OpReceipt, OpState, ReadGroupLeaseReply, RecoverReply,
    SessionOpRecord,
};
pub use tier_coordinator::{CLOCK_SCAN_BATCH_K, OLD_EPOCH_SWEEP_BATCH_K, PrefetchReply};

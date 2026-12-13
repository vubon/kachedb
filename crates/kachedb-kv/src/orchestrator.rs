//! Tier-2 & Tier-3 `KvCacheOrchestrator` enforcing deadlock-free 6-level lock hierarchy,
//! atomic `op_table`, per-lease holds, `KVHANDOFF`, quarantine sweep, metadata admission,
//! Clock-LRU eviction, watermark spilling, and async promotion (`C-03`, `C-04`, §3.2–§3.8).

use std::collections::{HashMap, HashSet};
use std::ops::Deref;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ahash::AHashMap;
use kachedb_nvme::NvmeStore;
use kachedb_proto_tensor::{
    GroupBlockKey, LogicalBlockKey, SglangOpaqueKey, compute_layer_group_range, validate_namespace,
};
use kachedb_radix::{KvRadixIndex, KvRadixPrefixMatch};
use kachedb_shm::{
    ArenaDescriptor, KvArenaError, KvShmArenaManager, KvSlabClass, RamSlotRef, SlotAllocationState,
};
use parking_lot::{Condvar, Mutex};
use smallvec::SmallVec;
use thiserror::Error;

use crate::lease::{LeaseKind, LeaseTable, QuarantineState, SlotLease};
use crate::manifest::{
    BlockEntry, BlockEntryState, BlockLocation, BlockManifest, ManifestKey, ManifestMetadataCharge,
    ManifestShard, NUM_MANIFEST_SHARDS, ParsedManifestMeta, RamSlotHandle,
    compute_v1_radix_scope_key, generation_radix_scope,
};
use crate::metrics::{KvCacheMetricsSnapshot, KvMetrics, PaddedAtomicU64};
use crate::namespace::{NamespaceState, Namespaces};
use crate::session::{
    AllocSlotReply, HandoffLeaseReply, KvSession, LeaseBatchReply, LeasedBlockReply, LivenessState,
    OP_WINDOW_W, OpReceipt, OpState, RecoverReply, SessionOpRecord,
};
use crate::tier_coordinator::{
    ClassClockRing, DetachedResources, PrefetchReply, PromoTicket, spawn_coordinator_worker,
};

/// Maximum keys or slots permitted in one KV control command (`C-03`, `BR3.1`).
pub const MAX_KV_BATCH_ITEMS: usize = 256;
/// Bounded number of empty unpinned manifests reclaimed synchronously during metadata admission (`BR2.3`).
const METADATA_GC_BOUND_K: usize = 64;
const METADATA_GC_INSPECT_K: usize = 256;

/// Kernel-verified Unix peer identity attached to an `AF_UNIX` connection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerCreds {
    pub uid: u32,
    pub gid: u32,
    pub pid: u32,
}

/// Runtime limits passed to [`KvCacheOrchestrator`].
#[derive(Debug, Clone)]
pub struct KvOrchestratorConfig {
    pub metadata_max_bytes: u64,
    pub max_sessions: usize,
    pub max_namespaces: usize,
    pub max_active_leases: usize,
    pub lease_ttl_ms: u64,
    pub high_watermark: u8,
    pub low_watermark: u8,
}

impl Default for KvOrchestratorConfig {
    fn default() -> Self {
        Self {
            metadata_max_bytes: 256 * 1024 * 1024,
            max_sessions: 256,
            max_namespaces: 1024,
            max_active_leases: 65_536,
            lease_ttl_ms: 30_000,
            high_watermark: 80,
            low_watermark: 65,
        }
    }
}

/// Reply returned by `KVHELLO`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HelloReply {
    pub proto_ver: u8,
    pub boot_epoch_id: u64,
    pub kv_mode: &'static str,
    pub lease_ttl_ms: u64,
    pub arenas: Vec<ArenaDescriptor>,
}

/// Per-group commit input passed to `KVCOMMIT`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommitGroupSpec {
    pub write_lease_id: u64,
    pub layer_group_id: u16,
    pub payload_bytes: u32,
    pub crc32: u32,
}

/// Canonical error enumeration mapping 1-to-1 to `C-03` RESP error codes.
#[derive(Debug, Error, PartialEq, Eq, Clone)]
pub enum KvError {
    #[error("kv_disabled")]
    Disabled,
    #[error("kv_auth_required")]
    AuthRequired,
    #[error("kv_tcp_forbidden")]
    TcpForbidden,
    #[error("kv_invalid_op_id")]
    InvalidOpId,
    #[error("kv_op_in_progress")]
    OpInProgress,
    #[error("kv_op_conflict")]
    OpConflict,
    #[error("kv_op_expired")]
    OpExpired,
    #[error("kv_invalid_sentinel")]
    InvalidSentinel,
    #[error("kv_invalid_key")]
    InvalidKey,
    #[error("kv_invalid_header")]
    InvalidHeader,
    #[error("kv_parent_mismatch")]
    ParentMismatch,
    #[error("kv_layer_coverage_invalid")]
    LayerCoverageInvalid,
    #[error("kv_ram_exhausted")]
    RamExhausted,
    #[error("kv_metadata_exhausted")]
    MetadataExhausted,
    #[error("kv_session_limit_exceeded")]
    SessionLimitExceeded,
    #[error("kv_namespace_limit_exceeded")]
    NamespaceLimitExceeded,
    #[error("kv_namespace_not_found")]
    NamespaceNotFound,
    #[error("kv_namespace_conflict")]
    NamespaceConflict,
    #[error("kv_namespace_changed")]
    NamespaceChanged,
    #[error("kv_namespace_generation_exhausted")]
    NamespaceGenerationExhausted,
    #[error("kv_lease_limit_exceeded")]
    LeaseLimitExceeded,
    #[error("kv_handoff_rejected")]
    HandoffRejected,
    #[error("kv_batch_limit_exceeded")]
    BatchLimitExceeded,
    #[error("kv_nvme_disabled")]
    NvmeDisabled,
    #[error("kv_nvme_already_active")]
    NvmeAlreadyActive,
    #[error("kv_nvme_reopen_in_progress")]
    NvmeReopenInProgress,
    #[error("kv_nvme_draining_capacity_exceeded")]
    NvmeDrainingCapacityExceeded,
    #[error("kv_nvme_io_error")]
    NvmeIoError,
}

impl KvError {
    /// Returns the exact canonical `C-03` error token (without leading `-ERR `).
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Disabled => "kv_disabled",
            Self::AuthRequired => "kv_auth_required",
            Self::TcpForbidden => "kv_tcp_forbidden",
            Self::InvalidOpId => "kv_invalid_op_id",
            Self::OpInProgress => "kv_op_in_progress",
            Self::OpConflict => "kv_op_conflict",
            Self::OpExpired => "kv_op_expired",
            Self::InvalidSentinel => "kv_invalid_sentinel",
            Self::InvalidKey => "kv_invalid_key",
            Self::InvalidHeader => "kv_invalid_header",
            Self::ParentMismatch => "kv_parent_mismatch",
            Self::LayerCoverageInvalid => "kv_layer_coverage_invalid",
            Self::RamExhausted => "kv_ram_exhausted",
            Self::MetadataExhausted => "kv_metadata_exhausted",
            Self::SessionLimitExceeded => "kv_session_limit_exceeded",
            Self::NamespaceLimitExceeded => "kv_namespace_limit_exceeded",
            Self::NamespaceNotFound => "kv_namespace_not_found",
            Self::NamespaceConflict => "kv_namespace_conflict",
            Self::NamespaceChanged => "kv_namespace_changed",
            Self::NamespaceGenerationExhausted => "kv_namespace_generation_exhausted",
            Self::LeaseLimitExceeded => "kv_lease_limit_exceeded",
            Self::HandoffRejected => "kv_handoff_rejected",
            Self::BatchLimitExceeded => "kv_batch_limit_exceeded",
            Self::NvmeDisabled => "kv_nvme_disabled",
            Self::NvmeAlreadyActive => "kv_nvme_already_active",
            Self::NvmeReopenInProgress => "kv_nvme_reopen_in_progress",
            Self::NvmeDrainingCapacityExceeded => "kv_nvme_draining_capacity_exceeded",
            Self::NvmeIoError => "kv_nvme_io_error",
        }
    }

    /// Formats as `"ERR <code_name>"` suitable for `encode_error`.
    pub fn to_resp_error(&self) -> String {
        format!("ERR {}", self.code())
    }
}

/// Optional pause callback invoked after `InFlight` op claim and before mutation
/// to deterministically test in-flight concurrency & `KVRELEASE_OP` races.
pub type PostClaimHook = Arc<dyn Fn(&str, u64) + Send + Sync>;

enum OpClaimDecision {
    Execute,
    Replay(OpReceipt),
}

struct WriteValidationPins<'a> {
    orchestrator: &'a KvCoordinatorInner,
    groups: &'a [CommitGroupSpec],
}

impl Drop for WriteValidationPins<'_> {
    fn drop(&mut self) {
        let mut leases = self.orchestrator.lease_table.lock();
        for group in self.groups {
            leases.write_validation_pins.remove(&group.write_lease_id);
        }
        self.orchestrator.write_validation_done.notify_all();
    }
}

/// Shared interior state of [`KvCacheOrchestrator`].
pub struct KvCoordinatorInner {
    pub(crate) arena_mgr: Option<Arc<KvShmArenaManager>>,
    pub(crate) nvme_store: Option<Arc<NvmeStore>>,
    pub(crate) cfg: KvOrchestratorConfig,
    pub(crate) namespaces: Namespaces,
    pub(crate) shards: Vec<ManifestShard>,
    metadata_gc_cursor: Mutex<(usize, u64)>,
    pub(crate) radix_index: KvRadixIndex<Arc<BlockManifest>>,
    pub(crate) class_rings: [Mutex<ClassClockRing>; 3],
    pub(crate) nvme_ring: Mutex<ClassClockRing>,
    pub(crate) inflight_spills_by_class: [PaddedAtomicU64; 3],
    pub(crate) spill_free_targets: [AtomicU32; 3],
    pub(crate) watermark_draining: [AtomicBool; 3],
    pub(crate) inflight_promote_dsts: Mutex<AHashMap<u64, PromoTicket>>,
    pub(crate) next_io_op_id: AtomicU64,
    pub(crate) unproductive_retirement_swept: AtomicUsize,
    pub(crate) retirement_pending: AtomicBool,
    pub(crate) shutting_down: AtomicBool,
    pub(crate) bg_signal: (Mutex<u64>, Condvar),
    pub(crate) sessions: Mutex<HashMap<String, Arc<Mutex<KvSession>>>>,
    pub(crate) lease_table: Mutex<LeaseTable>,
    pub(crate) write_validation_done: Condvar,
    pub(crate) next_lease_id: AtomicU64,
    pub(crate) next_manifest_gen: AtomicU64,
    pub(crate) boot_instant: Instant,
    pub(crate) clock_offset_ms: AtomicU64,
    pub(crate) metrics: Arc<KvMetrics>,
    pub(crate) post_claim_hook: Mutex<Option<PostClaimHook>>,
    #[cfg(test)]
    pub(crate) commit_validation_delay_ms: AtomicU64,
    #[cfg(test)]
    pub(crate) pinned_validation_hook: Mutex<Option<PostClaimHook>>,
}

/// Tier-2 + Tier-3 KV-cache orchestrator (`C-03`, `C-04`, §3.2–§3.8).
pub struct KvCacheOrchestrator {
    pub(crate) inner: Arc<KvCoordinatorInner>,
    bg_worker: Mutex<Option<JoinHandle<()>>>,
}

impl Deref for KvCacheOrchestrator {
    type Target = KvCoordinatorInner;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl Drop for KvCacheOrchestrator {
    fn drop(&mut self) {
        self.shutdown(Duration::from_secs(2));
    }
}

impl KvCacheOrchestrator {
    /// Creates an enabled Tier-2 RAM-only orchestrator backed by `arena_mgr`.
    pub fn new(arena_mgr: Arc<KvShmArenaManager>, cfg: KvOrchestratorConfig) -> Self {
        Self::new_with_nvme(arena_mgr, None, cfg)
    }

    /// Creates an enabled Tier-2 + optional Tier-3 NVMe orchestrator (`C-04`, §3.4).
    pub fn new_with_nvme(
        arena_mgr: Arc<KvShmArenaManager>,
        nvme_store: Option<Arc<NvmeStore>>,
        cfg: KvOrchestratorConfig,
    ) -> Self {
        let nvme_active = nvme_store
            .as_ref()
            .is_some_and(|store| store.active_epoch().is_some());
        arena_mgr.set_nvme_active(nvme_active);

        let mut shards = Vec::with_capacity(NUM_MANIFEST_SHARDS);
        for _ in 0..NUM_MANIFEST_SHARDS {
            shards.push(ManifestShard::default());
        }
        let inner = Arc::new(KvCoordinatorInner {
            namespaces: Namespaces::new(arena_mgr.boot_epoch_id()),
            arena_mgr: Some(arena_mgr),
            nvme_store,
            cfg,
            shards,
            metadata_gc_cursor: Mutex::new((0, 0)),
            radix_index: KvRadixIndex::new(),
            class_rings: [
                Mutex::new(ClassClockRing::default()),
                Mutex::new(ClassClockRing::default()),
                Mutex::new(ClassClockRing::default()),
            ],
            nvme_ring: Mutex::new(ClassClockRing::default()),
            inflight_spills_by_class: Default::default(),
            spill_free_targets: Default::default(),
            watermark_draining: [
                AtomicBool::new(false),
                AtomicBool::new(false),
                AtomicBool::new(false),
            ],
            inflight_promote_dsts: Mutex::new(AHashMap::new()),
            next_io_op_id: AtomicU64::new(1),
            unproductive_retirement_swept: AtomicUsize::new(0),
            retirement_pending: AtomicBool::new(false),
            shutting_down: AtomicBool::new(false),
            bg_signal: (Mutex::new(0), Condvar::new()),
            sessions: Mutex::new(HashMap::new()),
            lease_table: Mutex::new(LeaseTable::default()),
            write_validation_done: Condvar::new(),
            next_lease_id: AtomicU64::new(1),
            next_manifest_gen: AtomicU64::new(1),
            boot_instant: Instant::now(),
            clock_offset_ms: AtomicU64::new(0),
            metrics: Arc::default(),
            post_claim_hook: Mutex::new(None),
            #[cfg(test)]
            commit_validation_delay_ms: AtomicU64::new(0),
            #[cfg(test)]
            pinned_validation_hook: Mutex::new(None),
        });
        let bg_worker = spawn_coordinator_worker(&inner);
        Self {
            inner,
            bg_worker: Mutex::new(bg_worker),
        }
    }

    /// Creates a disabled orchestrator (`kv-cache-enabled no`): `KVHELLO` reports
    /// `kv_mode = "disabled"` and mutating commands return `-ERR kv_disabled`.
    pub fn new_disabled(cfg: KvOrchestratorConfig) -> Self {
        let mut shards = Vec::with_capacity(NUM_MANIFEST_SHARDS);
        for _ in 0..NUM_MANIFEST_SHARDS {
            shards.push(ManifestShard::default());
        }
        let inner = Arc::new(KvCoordinatorInner {
            namespaces: Namespaces::default(),
            arena_mgr: None,
            nvme_store: None,
            cfg,
            shards,
            metadata_gc_cursor: Mutex::new((0, 0)),
            radix_index: KvRadixIndex::new(),
            class_rings: [
                Mutex::new(ClassClockRing::default()),
                Mutex::new(ClassClockRing::default()),
                Mutex::new(ClassClockRing::default()),
            ],
            nvme_ring: Mutex::new(ClassClockRing::default()),
            inflight_spills_by_class: Default::default(),
            spill_free_targets: Default::default(),
            watermark_draining: [
                AtomicBool::new(false),
                AtomicBool::new(false),
                AtomicBool::new(false),
            ],
            inflight_promote_dsts: Mutex::new(AHashMap::new()),
            next_io_op_id: AtomicU64::new(1),
            unproductive_retirement_swept: AtomicUsize::new(0),
            retirement_pending: AtomicBool::new(false),
            shutting_down: AtomicBool::new(false),
            bg_signal: (Mutex::new(0), Condvar::new()),
            sessions: Mutex::new(HashMap::new()),
            lease_table: Mutex::new(LeaseTable::default()),
            write_validation_done: Condvar::new(),
            next_lease_id: AtomicU64::new(1),
            next_manifest_gen: AtomicU64::new(1),
            boot_instant: Instant::now(),
            clock_offset_ms: AtomicU64::new(0),
            metrics: Arc::default(),
            post_claim_hook: Mutex::new(None),
            #[cfg(test)]
            commit_validation_delay_ms: AtomicU64::new(0),
            #[cfg(test)]
            pinned_validation_hook: Mutex::new(None),
        });
        Self {
            inner,
            bg_worker: Mutex::new(None),
        }
    }

    /// Prevents late NVMe reopen and spill publication before the control thread is joined.
    pub fn begin_shutdown(&self) {
        self.inner.shutting_down.store(true, Ordering::Release);
        self.inner.notify_coordinator();
        if let Some(ref store) = self.inner.nvme_store {
            store.stop_admission();
        }
    }

    /// Stops the background coordinator, detaches published disk slots, and drains NVMe.
    pub fn shutdown(&self, timeout: Duration) {
        let started = Instant::now();
        self.begin_shutdown();
        if let Some(h) = self.bg_worker.lock().take() {
            let _ = h.join();
        }
        if let Some(ref store) = self.inner.nvme_store {
            self.inner.detach_nvme_for_shutdown();
            store.shutdown_drain(timeout.saturating_sub(started.elapsed()));
        }
    }

    /// Executes `KVPREFETCH <session_id> <ns> <logical_key_digest...>` (`C-03`, §3.4).
    pub fn kv_prefetch(
        &self,
        peer: PeerCreds,
        session_id: &str,
        namespace: &str,
        logical_key_digests: &[[u8; 32]],
    ) -> Result<PrefetchReply, KvError> {
        self.inner
            .kv_prefetch(peer, session_id, namespace, logical_key_digests)
    }

    /// Runs one coordinator maintenance tick synchronously (used in deterministic unit/integration tests).
    pub fn run_maintenance_tick(&self) -> bool {
        self.inner.run_maintenance_tick()
    }

    /// Initiates up to `target_spills` asynchronous `Ram -> Spilling` transfers in `slab_class`.
    pub fn submit_spills_for_class(&self, slab_class: KvSlabClass, target_spills: usize) -> usize {
        self.inner
            .submit_spills_for_class(slab_class, target_spills)
    }
}

impl KvCoordinatorInner {
    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.arena_mgr.is_some()
    }

    #[inline]
    pub fn arena_manager(&self) -> Option<&Arc<KvShmArenaManager>> {
        self.arena_mgr.as_ref()
    }

    #[inline]
    pub fn nvme_store(&self) -> Option<&Arc<NvmeStore>> {
        self.nvme_store.as_ref()
    }

    /// Returns monotonic milliseconds since orchestrator boot (plus any test clock offset).
    #[inline]
    pub fn now_mono_ms(&self) -> u64 {
        let elapsed = self.boot_instant.elapsed().as_millis() as u64;
        elapsed.saturating_add(self.clock_offset_ms.load(Ordering::Relaxed))
    }

    /// Returns monotonic nanoseconds since orchestrator boot (plus any test clock offset).
    #[inline]
    pub fn now_mono_ns(&self) -> u64 {
        let elapsed = self.boot_instant.elapsed().as_nanos() as u64;
        let offset_ns = self
            .clock_offset_ms
            .load(Ordering::Relaxed)
            .saturating_mul(1_000_000);
        elapsed.saturating_add(offset_ns)
    }

    /// Advances the virtual monotonic clock for deterministic TTL expiry unit tests.
    pub fn advance_clock_ms_for_test(&self, delta_ms: u64) {
        self.clock_offset_ms.fetch_add(delta_ms, Ordering::SeqCst);
    }

    /// Installs or clears a deterministic pause hook executed between `op_table` `InFlight` claim
    /// and mutation completion.
    pub fn set_post_claim_hook(&self, hook: Option<PostClaimHook>) {
        *self.post_claim_hook.lock() = hook;
    }

    fn maybe_run_post_claim_hook(&self, session_id: &str, client_op_id: u64) {
        let hook = self.post_claim_hook.lock().clone();
        if let Some(cb) = hook {
            cb(session_id, client_op_id);
        }
    }

    /// Advisory prefix lookup over the active namespace's radix scope.
    /// Stops at the first missing, empty or non-RAM block (§3.2).
    pub fn radix_lookup_ready_prefix(
        &self,
        namespace: &str,
        scope_key: [u8; 32],
        engine_scheme: u8,
        tokens: &[u32],
        block_size: usize,
    ) -> KvRadixPrefixMatch<Arc<BlockManifest>> {
        let generation = self
            .namespaces
            .get(namespace)
            .map_or(0, |ns| ns.generation());
        self.radix_index.lookup_ready_prefix(
            generation_radix_scope(scope_key, generation),
            engine_scheme,
            tokens,
            block_size,
            |m| m.is_all_ram_live(),
        )
    }

    /// Returns a lock-free metrics snapshot (`NFR5.1.1`, §3.8).
    pub fn metrics_snapshot(&self) -> KvCacheMetricsSnapshot {
        let (reserve_free, reserve_by_class) = self.arena_mgr.as_ref().map_or((0, [0; 3]), |mgr| {
            (
                mgr.total_reserve_free_slots(),
                mgr.per_class_reserve_free_slots(),
            )
        });
        let nvme_snap = self.nvme_store.as_ref().map(|s| s.metrics_snapshot());

        KvCacheMetricsSnapshot {
            kv_proto_version: 1,
            kv_mode: self.current_kv_mode(),
            kv_nvme_active_backend: nvme_snap
                .as_ref()
                .map_or("disabled", |n| n.kv_nvme_active_backend.as_str()),
            kv_nvme_backend_gen: nvme_snap.as_ref().map_or(0, |n| n.kv_nvme_backend_gen),
            kv_tier2_blocks: self.metrics.tier2_blocks.load(),
            kv_tier2_bytes: self.metrics.tier2_bytes.load(),
            kv_tier2_blocks_by_class: [
                self.metrics.tier2_class_blocks[0].load(),
                self.metrics.tier2_class_blocks[1].load(),
                self.metrics.tier2_class_blocks[2].load(),
            ],
            kv_tier2_bytes_by_class: [
                self.metrics.tier2_class_bytes[0].load(),
                self.metrics.tier2_class_bytes[1].load(),
                self.metrics.tier2_class_bytes[2].load(),
            ],
            kv_tier2_held_bytes: self.metrics.tier2_held_bytes.load(),
            kv_tier2_quarantined_bytes: self.metrics.tier2_quarantined_bytes.load(),
            kv_tier2_reserve_free_slots: reserve_free,
            kv_tier2_reserve_free_slots_by_class: reserve_by_class,
            kv_metadata_bytes: self.metrics.metadata_bytes.load(),
            kv_active_sessions: self.metrics.active_sessions.load(),
            kv_active_leases: self.metrics.active_leases.load(),
            kv_tier3_blocks: self.metrics.tier3_blocks.load(),
            kv_tier3_bytes: self.metrics.tier3_bytes.load(),
            kv_nvme_reserved_disk_bytes: nvme_snap
                .as_ref()
                .map_or(0, |n| n.kv_nvme_reserved_disk_bytes),
            kv_nvme_draining_disk_bytes: nvme_snap
                .as_ref()
                .map_or(0, |n| n.kv_nvme_draining_disk_bytes),
            kv_inflight_spill_ops: nvme_snap.as_ref().map_or(0, |n| n.kv_inflight_spill_ops),
            kv_inflight_spill_bytes: nvme_snap.as_ref().map_or(0, |n| n.kv_inflight_spill_bytes),
            kv_inflight_promote_ops: nvme_snap.as_ref().map_or(0, |n| n.kv_inflight_promote_ops),
            kv_inflight_promote_bytes: nvme_snap
                .as_ref()
                .map_or(0, |n| n.kv_inflight_promote_bytes),
            kv_spills_total: self.metrics.spills_total.load(),
            kv_spills_cancelled_total: self.metrics.spills_cancelled_total.load(),
            kv_promotions_total: self.metrics.promotions_total.load(),
            kv_promotions_leased_total: self.metrics.promotions_leased_total.load(),
            kv_promotions_unused_evictions: self.metrics.promotions_unused_evictions.load(),
            kv_prefetch_hints_queued: self.metrics.prefetch_hints_queued.load(),
            kv_prefetch_deduped: self.metrics.prefetch_deduped.load(),
            kv_spill_queue_rejections: nvme_snap
                .as_ref()
                .map_or(0, |n| n.kv_spill_queue_rejections),
            kv_promote_queue_rejections: nvme_snap
                .as_ref()
                .map_or(0, |n| n.kv_promote_queue_rejections),
            kv_degraded_mode_rejections: nvme_snap
                .as_ref()
                .map_or(0, |n| n.kv_degraded_mode_rejections),
            kv_evictions_ram_total: self.metrics.evictions_ram_total.load(),
            kv_evictions_nvme_total: self.metrics.evictions_nvme_total.load(),
            kv_nvme_old_epoch_detached: self.metrics.nvme_old_epoch_detached.load(),
            kv_evict_noprogress_pinned: self.metrics.evict_noprogress_pinned.load(),
            kv_evict_noprogress_inflight: self.metrics.evict_noprogress_inflight.load(),
            kv_evict_noprogress_queue_full: self.metrics.evict_noprogress_queue_full.load(),
            kv_offload_admission_drops: self.metrics.offload_admission_drops.load(),
            kv_metadata_admission_drops: self.metrics.metadata_admission_drops.load(),
            kv_promotion_oom_drops: self.metrics.promotion_oom_drops.load(),
            kv_nvme_runtime_io_errors: nvme_snap
                .as_ref()
                .map_or(0, |n| n.kv_nvme_runtime_io_errors),
            kv_nvme_read_errors: nvme_snap.as_ref().map_or(0, |n| n.kv_nvme_read_errors),
            kv_nvme_write_errors: nvme_snap.as_ref().map_or(0, |n| n.kv_nvme_write_errors),
            kv_nvme_crc_errors: nvme_snap.as_ref().map_or(0, |n| n.kv_nvme_crc_errors),
            kv_nvme_device_read_us_p50: nvme_snap
                .as_ref()
                .map_or(0, |n| n.kv_nvme_device_read_us_p50),
            kv_nvme_device_read_us_p95: nvme_snap
                .as_ref()
                .map_or(0, |n| n.kv_nvme_device_read_us_p95),
            kv_nvme_device_read_us_p99: nvme_snap
                .as_ref()
                .map_or(0, |n| n.kv_nvme_device_read_us_p99),
            kv_promote_e2e_us_p50: nvme_snap.as_ref().map_or(0, |n| n.kv_promote_e2e_us_p50),
            kv_promote_e2e_us_p95: nvme_snap.as_ref().map_or(0, |n| n.kv_promote_e2e_us_p95),
            kv_promote_e2e_us_p99: nvme_snap.as_ref().map_or(0, |n| n.kv_promote_e2e_us_p99),
        }
    }

    /// Formats the `# KVCache` observability section for `KVSTATS` and `INFO kvcache` (`C-08`, §3.8).
    pub fn info_kvcache_section(&self) -> String {
        let mut info = self.metrics_snapshot().format_info_section();
        self.append_namespace_metrics(&mut info);
        info
    }

    pub(crate) fn require_arena_mgr(&self) -> Result<&Arc<KvShmArenaManager>, KvError> {
        self.arena_mgr.as_ref().ok_or(KvError::Disabled)
    }

    // ─── Session Auth & Registration ──────────────────────────────────────────

    /// Executes `KVHELLO <proto_ver> <session_id> <ns>`.
    pub fn kv_hello(
        &self,
        peer: PeerCreds,
        proto_ver: u8,
        session_id: &str,
        namespace: &str,
    ) -> Result<HelloReply, KvError> {
        if proto_ver != 1 {
            return Err(KvError::InvalidKey);
        }
        validate_kv_session_id(session_id)?;
        validate_kv_namespace(namespace)?;

        let Some(mgr) = self.arena_mgr.as_ref() else {
            return Ok(HelloReply {
                proto_ver: 1,
                boot_epoch_id: 0,
                kv_mode: "disabled",
                lease_ttl_ms: self.cfg.lease_ttl_ms,
                arenas: Vec::new(),
            });
        };

        let mut sessions = self.sessions.lock();
        if let Some(existing) = sessions.get(session_id) {
            let sess = existing.lock();
            if sess.liveness_state != LivenessState::Alive
                || sess.peer_uid != peer.uid
                || sess.peer_pid != peer.pid
                || sess.namespace_scope != namespace
            {
                return Err(KvError::AuthRequired);
            }
        } else {
            if sessions.len() >= self.cfg.max_sessions {
                return Err(KvError::SessionLimitExceeded);
            }
            let state = self.register_namespace(namespace)?;
            let mut sess = KvSession::new(
                session_id.to_string(),
                peer.uid,
                peer.gid,
                peer.pid,
                namespace.to_string(),
            );
            sess.namespace = Some(state);
            sessions.insert(session_id.to_string(), Arc::new(Mutex::new(sess)));
            self.metrics.active_sessions.fetch_add(1);
        }

        Ok(HelloReply {
            proto_ver: 1,
            boot_epoch_id: mgr.boot_epoch_id(),
            kv_mode: self.current_kv_mode(),
            lease_ttl_ms: self.cfg.lease_ttl_ms,
            arenas: mgr.descriptors(),
        })
    }

    /// Verifies that `session_id` exists, is `Alive`, matches kernel `peer.(uid, pid)`,
    /// and (when `expected_ns` is `Some`) matches `namespace_scope`.
    pub(crate) fn resolve_session(
        &self,
        peer: PeerCreds,
        session_id: &str,
        expected_ns: Option<&str>,
    ) -> Result<Arc<Mutex<KvSession>>, KvError> {
        self.resolve_session_with(peer, session_id, expected_ns, |_| ())
            .map(|(session, ())| session)
    }

    pub(crate) fn resolve_namespace_session(
        &self,
        peer: PeerCreds,
        session_id: &str,
        namespace: &str,
    ) -> Result<(Arc<Mutex<KvSession>>, Arc<NamespaceState>), KvError> {
        let (session, namespace) =
            self.resolve_session_with(peer, session_id, Some(namespace), |sess| {
                sess.namespace.clone()
            })?;
        Ok((session, namespace.ok_or(KvError::AuthRequired)?))
    }

    fn resolve_session_with<T>(
        &self,
        peer: PeerCreds,
        session_id: &str,
        expected_ns: Option<&str>,
        read: impl FnOnce(&KvSession) -> T,
    ) -> Result<(Arc<Mutex<KvSession>>, T), KvError> {
        let sess_arc = {
            let sessions = self.sessions.lock();
            sessions
                .get(session_id)
                .cloned()
                .ok_or(KvError::AuthRequired)?
        };
        let sess = sess_arc.lock();
        if sess.liveness_state != LivenessState::Alive
            || sess.peer_uid != peer.uid
            || sess.peer_pid != peer.pid
        {
            return Err(KvError::AuthRequired);
        }
        if let Some(ns) = expected_ns
            && sess.namespace_scope != ns
        {
            return Err(KvError::InvalidKey);
        }
        let value = read(&sess);
        drop(sess);
        Ok((sess_arc, value))
    }

    /// Returns true after retiring an idle session. Busy sessions remain recoverable.
    pub fn kv_goodbye(&self, peer: PeerCreds, session_id: &str) -> Result<bool, KvError> {
        let _ = self.require_arena_mgr()?;
        let session = self.resolve_session(peer, session_id, None)?;
        {
            let mut sess = session.lock();
            if sess.liveness_state != LivenessState::Alive {
                return Err(KvError::AuthRequired);
            }
            if !sess.in_flight_ops.is_empty() {
                return Ok(false);
            }
            sess.liveness_state = LivenessState::Retiring;
        }
        {
            let mut leases = self.lease_table.lock();
            if leases
                .leases
                .values()
                .any(|l| l.holder_session_id == session_id)
            {
                drop(leases);
                let mut sess = session.lock();
                if sess.liveness_state == LivenessState::Retiring {
                    sess.liveness_state = LivenessState::Alive;
                }
                return Ok(false);
            }
            leases.purge_session(session_id);
        }
        let mut sessions = self.sessions.lock();
        if sessions
            .get(session_id)
            .is_some_and(|s| Arc::ptr_eq(s, &session))
            && session.lock().liveness_state == LivenessState::Retiring
        {
            sessions.remove(session_id);
            self.metrics.active_sessions.fetch_sub_sat(1);
        }
        Ok(true)
    }

    // ─── Atomic Pre-Mutation op_table Protocol (WF-3) ─────────────────────────

    fn claim_op(
        &self,
        sess_arc: &Arc<Mutex<KvSession>>,
        client_op_id: u64,
        cmd_fingerprint: [u8; 32],
    ) -> Result<OpClaimDecision, KvError> {
        if client_op_id == 0 {
            return Err(KvError::InvalidOpId);
        }
        let mut sess = sess_arc.lock();
        if sess.liveness_state != LivenessState::Alive {
            return Err(KvError::AuthRequired);
        }
        if let Some(rec) = sess.in_flight_ops.get(&client_op_id) {
            if rec.cmd_fingerprint != cmd_fingerprint {
                return Err(KvError::OpConflict);
            }
            return Err(KvError::OpInProgress);
        }
        if let Some(rec) = sess.terminal_ops.get(&client_op_id) {
            if rec.op_state == OpState::CancelledBeforeClaim {
                return Err(KvError::OpExpired);
            }
            if rec.cmd_fingerprint != cmd_fingerprint {
                return Err(KvError::OpConflict);
            }
            return match &rec.op_state {
                OpState::Completed(outcome) => Ok(OpClaimDecision::Replay(*outcome)),
                OpState::CancelledByReleaseOp | OpState::CancelledBeforeClaim => {
                    Err(KvError::OpExpired)
                }
                OpState::InFlight { .. } | OpState::PublishingCommit => Err(KvError::OpInProgress),
            };
        }

        if client_op_id <= sess.retired_before_op_id
            || sess.max_seen_op_id.saturating_sub(client_op_id) > OP_WINDOW_W
        {
            return Err(KvError::OpExpired);
        }

        sess.in_flight_ops.insert(
            client_op_id,
            SessionOpRecord {
                client_op_id,
                cmd_fingerprint,
                op_state: OpState::InFlight {
                    cancel_requested_quiesced: None,
                },
            },
        );
        if client_op_id > sess.max_seen_op_id {
            sess.max_seen_op_id = client_op_id;
        }
        Ok(OpClaimDecision::Execute)
    }

    /// Aborts an `InFlight` claim when the operation failed with a validation/admission error
    /// before mutating any state (does not consume a terminal slot unless cancelled).
    fn clear_inflight_on_error(&self, sess_arc: &Arc<Mutex<KvSession>>, client_op_id: u64) {
        let mut sess = sess_arc.lock();
        if let Some(rec) = sess.in_flight_ops.remove(&client_op_id)
            && matches!(
                rec.op_state,
                OpState::InFlight {
                    cancel_requested_quiesced: Some(_)
                }
            )
        {
            sess.record_terminal(SessionOpRecord {
                client_op_id,
                cmd_fingerprint: rec.cmd_fingerprint,
                op_state: OpState::CancelledByReleaseOp,
            });
        }
    }

    fn replay_alloc(
        &self,
        session_id: &str,
        client_op_id: u64,
        count: usize,
    ) -> Result<Vec<AllocSlotReply>, KvError> {
        let lt = self.lease_table.lock();
        let now = self.now_mono_ms();
        let mut ids = lt.lease_ids_for_holder_op(session_id, client_op_id);
        if ids.len() != count {
            return Err(KvError::OpExpired);
        }
        ids.sort_unstable();
        ids.into_iter()
            .map(|id| {
                lt.replay_lease(id, session_id, client_op_id, LeaseKind::Write, now)
                    .map(|lease| lease.alloc_reply(now))
                    .ok_or(KvError::OpExpired)
            })
            .collect()
    }

    fn replay_lease_batch(
        &self,
        session_id: &str,
        client_op_id: u64,
        block_count: usize,
        group_count: usize,
    ) -> Result<LeaseBatchReply, KvError> {
        let lt = self.lease_table.lock();
        let now = self.now_mono_ms();
        let ids = lt.lease_ids_for_holder_op(session_id, client_op_id);
        if ids.len() != group_count {
            return Err(KvError::OpExpired);
        }
        let mut blocks = vec![None::<LeasedBlockReply>; block_count];
        for id in ids {
            let lease = lt
                .replay_lease(id, session_id, client_op_id, LeaseKind::Read, now)
                .ok_or(KvError::OpExpired)?;
            let logical_idx = lease.logical_idx.ok_or(KvError::OpExpired)?;
            let manifest_gen = lease.manifest_gen.ok_or(KvError::OpExpired)?;
            let ttl_ms = lease.expires_at_mono_ms - now;
            let block = blocks
                .get_mut(logical_idx)
                .ok_or(KvError::OpExpired)?
                .get_or_insert_with(|| LeasedBlockReply {
                    logical_idx,
                    manifest_gen,
                    lease_ttl_ms: ttl_ms,
                    groups: Vec::new(),
                });
            block.lease_ttl_ms = block.lease_ttl_ms.min(ttl_ms);
            block.groups.push(lease.read_group_reply());
        }
        let blocks = blocks
            .into_iter()
            .map(|block| {
                let mut block = block.ok_or(KvError::OpExpired)?;
                block
                    .groups
                    .sort_unstable_by_key(|group| group.layer_group_id);
                Ok(block)
            })
            .collect::<Result<_, KvError>>()?;
        Ok(LeaseBatchReply {
            contiguous_ready_blocks: block_count,
            blocks,
        })
    }

    fn replay_handoff(
        &self,
        session_id: &str,
        client_op_id: u64,
        read_lease_ids: &[u64],
    ) -> Result<Vec<HandoffLeaseReply>, KvError> {
        let lt = self.lease_table.lock();
        let now = self.now_mono_ms();
        read_lease_ids
            .iter()
            .map(|&id| {
                lt.replay_lease(id, session_id, client_op_id, LeaseKind::Read, now)
                    .map(|lease| lease.handoff_reply(now))
                    .ok_or(KvError::OpExpired)
            })
            .collect()
    }

    // ─── KVALLOC ──────────────────────────────────────────────────────────────

    pub fn kv_alloc(
        &self,
        peer: PeerCreds,
        session_id: &str,
        client_op_id: u64,
        namespace: &str,
        size_class_id: u8,
        count: usize,
    ) -> Result<Vec<AllocSlotReply>, KvError> {
        let mgr = self.require_arena_mgr()?;
        let (sess_arc, ns) = self.resolve_namespace_session(peer, session_id, namespace)?;
        if count == 0 || count > MAX_KV_BATCH_ITEMS {
            return Err(KvError::BatchLimitExceeded);
        }
        let slab_class = KvSlabClass::try_from(size_class_id).map_err(|_| KvError::InvalidKey)?;
        let Some(arena) = mgr.arena_by_class(slab_class) else {
            return Err(KvError::RamExhausted);
        };

        let fp = fingerprint_kvalloc(namespace, size_class_id, count);
        match self.claim_op(&sess_arc, client_op_id, fp)? {
            OpClaimDecision::Replay(OpReceipt::Alloc) => {
                return self.replay_alloc(session_id, client_op_id, count);
            }
            OpClaimDecision::Replay(_) => return Err(KvError::OpConflict),
            OpClaimDecision::Execute => {}
        }

        self.maybe_run_post_claim_hook(session_id, client_op_id);

        // In RAM-only or degraded NVMe mode, synchronously evict cold unheld `Ram` blocks
        // via the cursor-advancing Clock-LRU scan when `free_slots < count` (§3.5).
        let mut avail_before = arena.allocator.lock().kvalloc_available_slots() as usize;
        if avail_before < count {
            self.run_namespace_retirement_tick();
            avail_before = arena.allocator.lock().kvalloc_available_slots() as usize;
        }
        if avail_before < count && !self.is_nvme_active() {
            self.evict_ram_for_kvalloc(slab_class, count - avail_before);
        }

        // Lock order: LeaseTable (L5) -> ClassSlotAllocator (L6).
        let now = self.now_mono_ms();
        let expires_at = now.saturating_add(self.cfg.lease_ttl_ms);
        let mut spill_free_target = None;
        let allocated_result: Result<Vec<SlotLease>, KvError> = (|| {
            let active = ns.active.read();
            let mut lt = self.lease_table.lock();
            if lt.len().saturating_add(count) > self.cfg.max_active_leases {
                return Err(KvError::LeaseLimitExceeded);
            }
            let allocated = match arena.allocator.lock().alloc_for_kvalloc(count) {
                Ok(slots) => slots,
                Err(KvArenaError::RamExhausted { reserve, .. }) => {
                    self.metrics.offload_admission_drops.fetch_add(1);
                    let target = reserve.saturating_add(count as u32);
                    if target <= arena.slot_count {
                        spill_free_target = Some(target);
                    }
                    return Err(KvError::RamExhausted);
                }
                Err(_) => return Err(KvError::RamExhausted),
            };

            let mut leases = Vec::with_capacity(allocated.len());
            for (slot_idx, generation) in allocated {
                let lease_id = self.next_lease_id.fetch_add(1, Ordering::Relaxed);
                let lease = SlotLease {
                    lease_id,
                    holder_session_id: session_id.to_string(),
                    holder_client_op_id: client_op_id,
                    origin_session_id: session_id.to_string(),
                    origin_client_op_id: client_op_id,
                    handed_off: false,
                    namespace: namespace.to_string(),
                    namespace_generation: active.id,
                    slot_ref: RamSlotRef {
                        boot_epoch_id: mgr.boot_epoch_id(),
                        arena_id: arena.arena_id,
                        slot_index: slot_idx,
                    },
                    slot_generation: generation,
                    slab_class,
                    lease_kind: LeaseKind::Write,
                    manifest_gen: None,
                    logical_idx: None,
                    layer_group_id: None,
                    payload_bytes: 0,
                    crc32: 0,
                    entry: None,
                    expires_at_mono_ms: expires_at,
                    quarantine_state: QuarantineState::Active,
                };
                lt.insert(lease.clone());
                leases.push(lease);
            }
            self.metrics.active_leases.fetch_add(leases.len() as u64);
            self.metrics
                .tier2_held_bytes
                .fetch_add((leases.len() as u64) * slab_class.slot_stride());
            Ok(leases)
        })();

        let leases = match allocated_result {
            Ok(v) => v,
            Err(err) => {
                if let Some(target) = spill_free_target
                    && self.is_nvme_active()
                {
                    self.request_spill_capacity(slab_class.as_u8() as usize, target);
                }
                self.clear_inflight_on_error(&sess_arc, client_op_id);
                return Err(err);
            }
        };

        let reply = leases.iter().map(|lease| lease.alloc_reply(now)).collect();

        // Check concurrent `KVRELEASE_OP` cancel_requested before finalizing as Completed.
        let cancel_q = {
            let mut sess = sess_arc.lock();
            let cancel_q = sess
                .in_flight_ops
                .get(&client_op_id)
                .and_then(|r| match r.op_state {
                    OpState::InFlight {
                        cancel_requested_quiesced,
                    } => cancel_requested_quiesced,
                    _ => None,
                });
            if cancel_q.is_some() {
                sess.record_terminal(SessionOpRecord {
                    client_op_id,
                    cmd_fingerprint: fp,
                    op_state: OpState::CancelledByReleaseOp,
                });
            } else {
                sess.record_terminal(SessionOpRecord {
                    client_op_id,
                    cmd_fingerprint: fp,
                    op_state: OpState::Completed(OpReceipt::Alloc),
                });
            }
            cancel_q
        };

        if let Some(q) = cancel_q {
            let lease_ids: Vec<u64> = leases.iter().map(|l| l.lease_id).collect();
            self.abort_write_leases_internal(session_id, q != 0, &lease_ids)?;
            return Err(KvError::OpExpired);
        }

        Ok(reply)
    }

    // ─── KVCOMMIT ─────────────────────────────────────────────────────────────

    #[allow(clippy::too_many_arguments)]
    pub fn kv_commit(
        &self,
        peer: PeerCreds,
        session_id: &str,
        client_op_id: u64,
        namespace: &str,
        key_version: u8,
        logical_key_digest: [u8; 32],
        expected_groups: u16,
        manifest_meta_bytes: &[u8],
        groups: &[CommitGroupSpec],
    ) -> Result<u64, KvError> {
        let mgr = self.require_arena_mgr()?;
        let (sess_arc, ns) = self.resolve_namespace_session(peer, session_id, namespace)?;
        if groups.is_empty() || groups.len() > MAX_KV_BATCH_ITEMS {
            return Err(KvError::BatchLimitExceeded);
        }

        let fp = fingerprint_kvcommit(
            namespace,
            key_version,
            &logical_key_digest,
            expected_groups,
            manifest_meta_bytes,
            groups,
        );
        match self.claim_op(&sess_arc, client_op_id, fp)? {
            OpClaimDecision::Replay(OpReceipt::Commit(mgen)) => return Ok(mgen),
            OpClaimDecision::Replay(_) => return Err(KvError::OpConflict),
            OpClaimDecision::Execute => {}
        }

        self.maybe_run_post_claim_hook(session_id, client_op_id);

        let commit_res = self.execute_kv_commit(
            mgr,
            &sess_arc,
            &ns,
            session_id,
            client_op_id,
            namespace,
            key_version,
            logical_key_digest,
            expected_groups,
            manifest_meta_bytes,
            groups,
        );

        let manifest_gen = match commit_res {
            Ok(mgen) => mgen,
            Err(err) => {
                if err == KvError::NamespaceChanged {
                    self.metrics.namespace_stale_commits.fetch_add(1);
                }
                // On ANY failure, worker retains write leases so it can issue KVABORT (`C-03`).
                self.clear_inflight_on_error(&sess_arc, client_op_id);
                return Err(err);
            }
        };

        let mut sess = sess_arc.lock();
        sess.record_terminal(SessionOpRecord {
            client_op_id,
            cmd_fingerprint: fp,
            op_state: OpState::Completed(OpReceipt::Commit(manifest_gen)),
        });
        Ok(manifest_gen)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_kv_commit(
        &self,
        mgr: &Arc<KvShmArenaManager>,
        session: &Mutex<KvSession>,
        ns: &Arc<NamespaceState>,
        session_id: &str,
        client_op_id: u64,
        namespace: &str,
        key_version: u8,
        logical_key_digest: [u8; 32],
        expected_groups: u16,
        manifest_meta_bytes: &[u8],
        groups: &[CommitGroupSpec],
    ) -> Result<u64, KvError> {
        if expected_groups == 0 || groups.len() != usize::from(expected_groups) {
            return Err(KvError::LayerCoverageInvalid);
        }
        let generation = ns.generation();
        {
            let leases = self.lease_table.lock();
            if groups.iter().any(|g| {
                leases.leases.get(&g.write_lease_id).is_some_and(|lease| {
                    lease.lease_kind == LeaseKind::Write
                        && lease.holder_session_id == session_id
                        && lease.namespace == namespace
                        && lease.namespace_generation != generation
                })
            }) {
                return Err(KvError::NamespaceChanged);
            }
        }

        // 1. Validate canonical `manifest_meta_bytes` digest and namespace scope (`BR2.1`/`BR2.2`).
        let mut parent_manifest_key = None;
        let (
            parsed_meta,
            num_layers,
            expected_dtype,
            expected_layout,
            expected_block_size,
            expected_num_heads,
            expected_head_dim,
        ) = match key_version {
            1 => {
                let computed = LogicalBlockKey::digest_from_canonical(manifest_meta_bytes);
                if computed != logical_key_digest {
                    return Err(KvError::InvalidKey);
                }
                let key = LogicalBlockKey::decode_canonical(manifest_meta_bytes)
                    .map_err(|_| KvError::InvalidKey)?;
                if key.namespace != namespace {
                    return Err(KvError::InvalidKey);
                }
                // Verify parent chain when `position_start > 0` (`BR2.1`).
                if key.position_start > 0 {
                    let active = ns.active.read();
                    if active.id != generation {
                        return Err(KvError::NamespaceChanged);
                    }
                    let parent_key = ManifestKey {
                        namespace: namespace.to_string(),
                        namespace_generation: generation,
                        key_version: 1,
                        key_digest: key.parent_logical_digest,
                    };
                    let parent_shard = &self.shards[parent_key.shard_index()];
                    let parent_manifest = parent_shard
                        .map
                        .read()
                        .get(&parent_key)
                        .cloned()
                        .ok_or(KvError::ParentMismatch)?;
                    if parent_manifest.superseded.load(Ordering::Acquire) {
                        return Err(KvError::ParentMismatch);
                    }
                    let ParsedManifestMeta::V1(ref parent_meta) = parent_manifest.parsed_meta
                    else {
                        return Err(KvError::ParentMismatch);
                    };
                    let expected_pos = parent_meta
                        .position_start
                        .checked_add(parent_meta.tokens.len() as u64)
                        .ok_or(KvError::ParentMismatch)?;
                    if !parent_meta.same_config_and_rank(&key) || expected_pos != key.position_start
                    {
                        return Err(KvError::ParentMismatch);
                    }
                    parent_manifest_key = Some(parent_key);
                }
                let nl = key.num_layers;
                let dt = key.dtype;
                let ly = key.kv_layout;
                let bs = key.block_size;
                let nh = key.num_heads;
                let hd = key.head_dim;
                (
                    ParsedManifestMeta::V1(Box::new(key)),
                    nl,
                    dt,
                    ly,
                    bs,
                    nh,
                    hd,
                )
            }
            2 => {
                let computed = SglangOpaqueKey::digest_from_canonical(manifest_meta_bytes);
                if computed != logical_key_digest {
                    return Err(KvError::InvalidKey);
                }
                let key = SglangOpaqueKey::decode_canonical(manifest_meta_bytes)
                    .map_err(|_| KvError::InvalidKey)?;
                if key.namespace != namespace {
                    return Err(KvError::InvalidKey);
                }
                let nl = key.num_layers;
                let dt = key.dtype;
                let ly = key.kv_layout;
                let bs = key.page_size;
                let nh = key.num_heads;
                let hd = key.head_dim;
                (
                    ParsedManifestMeta::V2(Box::new(key)),
                    nl,
                    dt,
                    ly,
                    bs,
                    nh,
                    hd,
                )
            }
            _ => return Err(KvError::InvalidKey),
        };

        // 2. Verify contiguous group coverage `0..G-1` without duplicates and no duplicate leases.
        let mut seen_groups = vec![false; usize::from(expected_groups)];
        let mut seen_lease_ids = HashSet::with_capacity(groups.len());
        let mut ordered_specs: Vec<Option<CommitGroupSpec>> =
            vec![None; usize::from(expected_groups)];
        for &g in groups {
            let gid = usize::from(g.layer_group_id);
            if gid >= usize::from(expected_groups) || seen_groups[gid] {
                return Err(KvError::LayerCoverageInvalid);
            }
            if !seen_lease_ids.insert(g.write_lease_id) {
                return Err(KvError::LayerCoverageInvalid);
            }
            seen_groups[gid] = true;
            ordered_specs[gid] = Some(g);
        }

        // Pin the write leases during validation so abort/reclamation cannot recycle
        // their slots while the worker is reading shared memory.
        struct VerifiedGroup {
            spec: CommitGroupSpec,
            slot_ref: RamSlotRef,
            slot_generation: u64,
            slab_class: KvSlabClass,
            group_key_digest: [u8; 32],
        }

        let (verified_groups, _pins) = {
            let mut lt = self.lease_table.lock();
            let now = self.now_mono_ms();
            let mut snapshots = Vec::with_capacity(groups.len());
            for opt_spec in ordered_specs {
                let spec = opt_spec.ok_or(KvError::LayerCoverageInvalid)?;
                let lease = lt
                    .leases
                    .get(&spec.write_lease_id)
                    .ok_or(KvError::InvalidHeader)?;
                if lease.lease_kind != LeaseKind::Write
                    || lease.holder_session_id != session_id
                    || lease.namespace != namespace
                    || lease.quarantine_state != QuarantineState::Active
                    || now >= lease.expires_at_mono_ms
                {
                    return Err(KvError::InvalidHeader);
                }
                if lt.write_validation_pins.contains(&spec.write_lease_id) {
                    return Err(KvError::OpInProgress);
                }
                snapshots.push(VerifiedGroup {
                    spec,
                    slot_ref: lease.slot_ref,
                    slot_generation: lease.slot_generation,
                    slab_class: lease.slab_class,
                    group_key_digest: GroupBlockKey::digest(
                        logical_key_digest,
                        spec.layer_group_id,
                        expected_groups,
                    ),
                });
            }
            lt.write_validation_pins
                .extend(groups.iter().map(|group| group.write_lease_id));
            (
                snapshots,
                WriteValidationPins {
                    orchestrator: self,
                    groups,
                },
            )
        };

        #[cfg(test)]
        {
            let hook = self.pinned_validation_hook.lock().clone();
            if let Some(hook) = hook {
                hook(session_id, client_op_id);
            }
        }

        for vg in &verified_groups {
            let gid = vg.spec.layer_group_id;
            let (exp_start, exp_cnt) = compute_layer_group_range(num_layers, expected_groups, gid)
                .map_err(|_| KvError::LayerCoverageInvalid)?;
            // SAFETY: The write owner hands off a fully written frame at commit. The
            // pin keeps the slot from being recycled while its header and payload are read.
            let hdr = unsafe {
                mgr.verify_slot_kvb1(
                    vg.slot_ref.arena_id,
                    vg.slot_ref.slot_index,
                    vg.slot_generation,
                )
            }
            .map_err(|_| KvError::InvalidHeader)?;

            if hdr.key_digest != vg.group_key_digest
                || hdr.dtype != expected_dtype
                || hdr.kv_layout != expected_layout
                || hdr.layer_group_id != gid
                || hdr.expected_groups != expected_groups
                || hdr.layer_start != exp_start
                || hdr.num_layers_in_group != exp_cnt
                || hdr.block_size != expected_block_size
                || hdr.num_heads != expected_num_heads
                || hdr.head_dim != expected_head_dim
                || hdr.payload_bytes != vg.spec.payload_bytes
                || hdr.crc32 != vg.spec.crc32
            {
                return Err(KvError::InvalidHeader);
            }
        }

        #[cfg(test)]
        self.advance_clock_ms_for_test(self.commit_validation_delay_ms.load(Ordering::Relaxed));

        // 4. Reserve the manifest and the topology it will add, serialized with
        // radix publication and pruning. Retry after bounded namespace retirement,
        // then after ordinary GC, without holding the namespace or radix lock.
        let needed_meta =
            BlockManifest::compute_metadata_bytes(namespace, &parsed_meta, expected_groups);
        let radix_scope = match &parsed_meta {
            ParsedManifestMeta::V1(key) => Some(generation_radix_scope(
                compute_v1_radix_scope_key(key),
                generation,
            )),
            ParsedManifestMeta::V2(_) => None,
        };
        let mut admission_retries = 0;
        let (active, radix_guard, parent_radix_node, radix_bytes) = loop {
            let active = ns.active.read();
            if active.id != generation {
                return Err(KvError::NamespaceChanged);
            }
            let radix_guard = radix_scope.map(|_| self.radix_index.lock_writer());
            let parent_radix_node = if let Some(parent_key) = &parent_manifest_key {
                let parent_map = self.shards[parent_key.shard_index()].map.read();
                Some(
                    parent_map
                        .get(parent_key)
                        .filter(|parent| !parent.superseded.load(Ordering::Acquire))
                        .and_then(|parent| parent.radix_node.lock().upgrade())
                        .ok_or(KvError::ParentMismatch)?,
                )
            } else {
                None
            };
            let radix_bytes = match (&radix_guard, radix_scope, &parsed_meta) {
                (Some(guard), Some(scope), ParsedManifestMeta::V1(key)) => {
                    self.radix_index.child_insertion_bytes(
                        guard,
                        scope,
                        parent_radix_node.as_ref(),
                        key.engine_scheme as u8,
                        &key.tokens,
                    ) as u64
                }
                _ => 0,
            };
            if self.metrics.metadata_bytes.try_reserve_up_to(
                needed_meta.saturating_add(radix_bytes),
                self.cfg.metadata_max_bytes,
            ) {
                break (active, radix_guard, parent_radix_node, radix_bytes);
            }
            drop(parent_radix_node);
            drop(radix_guard);
            drop(active);
            match admission_retries {
                0 => {
                    self.run_namespace_retirement_tick();
                }
                1 => {
                    self.sweep_metadata();
                }
                _ => {
                    self.metrics.metadata_admission_drops.fetch_add(1);
                    return Err(KvError::MetadataExhausted);
                }
            }
            admission_retries += 1;
        };

        let mkey = ManifestKey {
            namespace: namespace.to_string(),
            namespace_generation: generation,
            key_version,
            key_digest: logical_key_digest,
        };
        let shard = &self.shards[mkey.shard_index()];
        let now_ns = self.now_mono_ns();

        // Radix writer (L1) -> manifest shard (L2) -> lease table (L5) -> allocator (L6).
        let (manifest_gen, old_manifest) = {
            let mut shard_map = shard.map.write();
            let mut lt = self.lease_table.lock();

            // Re-verify the pinned leases and decide cancellation at publication.
            let now = self.now_mono_ms();
            let all_live = verified_groups.iter().all(|vg| {
                lt.leases.get(&vg.spec.write_lease_id).is_some_and(|lease| {
                    lease.lease_kind == LeaseKind::Write
                        && lease.holder_session_id == session_id
                        && lease.namespace == namespace
                        && lease.namespace_generation == generation
                        && lease.slot_ref == vg.slot_ref
                        && lease.slot_generation == vg.slot_generation
                        && lease.quarantine_state == QuarantineState::Active
                        && now < lease.expires_at_mono_ms
                })
            });
            let result = if all_live {
                self.begin_commit_publication(session, client_op_id)
            } else {
                Err(KvError::InvalidHeader)
            };
            if let Err(err) = result {
                self.metrics
                    .metadata_bytes
                    .fetch_sub_sat(needed_meta.saturating_add(radix_bytes));
                return Err(err);
            }

            // Allocate the generation under the same shard lock that serializes publication.
            let manifest_gen = self.next_manifest_gen.fetch_add(1, Ordering::Relaxed);
            let metadata_charge = Arc::new(ManifestMetadataCharge {
                metrics: Arc::clone(&self.metrics),
                bytes: needed_meta,
            });
            let mut entries = Vec::with_capacity(verified_groups.len());
            for vg in &verified_groups {
                entries.push(Arc::new(BlockEntry {
                    entry_id: (manifest_gen, vg.spec.layer_group_id),
                    manifest_gen,
                    group_key_digest: vg.group_key_digest,
                    layer_group_id: vg.spec.layer_group_id,
                    slab_class: vg.slab_class,
                    payload_bytes: vg.spec.payload_bytes,
                    namespace: Arc::clone(ns),
                    namespace_generation: generation,
                    last_accessed_ns: AtomicU64::new(now_ns),
                    clock_ref: AtomicBool::new(true),
                    ever_in_nvme_ring: AtomicBool::new(false),
                    _metadata_charge: Arc::clone(&metadata_charge),
                    state: Mutex::new(BlockEntryState {
                        location: BlockLocation::Ram(RamSlotHandle {
                            slot_ref: vg.slot_ref,
                            slab_class: vg.slab_class,
                            generation: vg.slot_generation,
                            payload_bytes: vg.spec.payload_bytes,
                            crc32: vg.spec.crc32,
                        }),
                        in_flight_op_id: None,
                        unleased_promotion: false,
                        superseded: false,
                        retired_finalized: false,
                        hold_ids: SmallVec::new(),
                    }),
                }));
            }

            let new_manifest = Arc::new(BlockManifest {
                manifest_gen,
                namespace: namespace.to_string(),
                namespace_generation: Arc::clone(&active),
                key_version,
                key_digest: logical_key_digest,
                expected_groups,
                parsed_meta,
                entries,
                superseded: AtomicBool::new(false),
                total_metadata_bytes: needed_meta,
                _metadata_charge: metadata_charge,
                radix_node: Mutex::new(std::sync::Weak::new()),
            });

            // Link `key_version == 1` into `KvRadixIndex` BEFORE publishing `new_manifest` into
            // `shard_map` so concurrent child commits can upgrade the node reference.
            if let (Some(rg), Some(scope_key), ParsedManifestMeta::V1(v1_meta)) =
                (&radix_guard, radix_scope, &new_manifest.parsed_meta)
            {
                let (rnode, _, added_radix_bytes) = self.radix_index.upsert_child_with_guard(
                    rg,
                    scope_key,
                    parent_radix_node.as_ref(),
                    v1_meta.engine_scheme as u8,
                    &v1_meta.tokens,
                    logical_key_digest,
                    Arc::clone(&new_manifest),
                );
                *new_manifest.radix_node.lock() = Arc::downgrade(&rnode);
                debug_assert_eq!(radix_bytes, added_radix_bytes as u64);
            }

            // Transition every slot `Writing -> PublishedRam` and consume write leases.
            let mut published_bytes = 0u64;
            for vg in &verified_groups {
                if let Some(arena) = mgr.arena(vg.slot_ref.arena_id) {
                    let _ = arena.allocator.lock().transition_state(
                        vg.slot_ref.slot_index,
                        SlotAllocationState::Writing,
                        SlotAllocationState::PublishedRam,
                    );
                }
                if let Some(removed) = lt.remove(vg.spec.write_lease_id) {
                    self.metrics.active_leases.fetch_sub_sat(1);
                    self.metrics
                        .tier2_held_bytes
                        .fetch_sub_sat(removed.slab_class.slot_stride());
                }
                let c = vg.slab_class.as_u8() as usize;
                let stride = vg.slab_class.slot_stride();
                self.metrics.tier2_class_blocks[c].fetch_add(1);
                self.metrics.tier2_class_bytes[c].fetch_add(stride);
                published_bytes += stride;
            }

            self.metrics
                .tier2_blocks
                .fetch_add(verified_groups.len() as u64);
            self.metrics.tier2_bytes.fetch_add(published_bytes);

            // Register before releasing the shard write lock so no replacement or GC
            // can retire an entry before it is tracked.
            for entry in &new_manifest.entries {
                let c = entry.slab_class.as_u8() as usize;
                self.class_rings[c].lock().push(entry);
            }
            let prev = shard_map.insert(mkey.clone(), new_manifest);
            let mut gc_order = shard.gc_order.lock();
            if let Some(prior) = &prev {
                gc_order.remove(&prior.manifest_gen);
                prior
                    .namespace_generation
                    .remove(prior.manifest_gen, &self.metrics);
            }
            active.insert(
                manifest_gen,
                mkey.clone(),
                verified_groups
                    .iter()
                    .map(|group| u64::from(group.spec.payload_bytes))
                    .sum(),
            );
            gc_order.insert(manifest_gen, mkey);
            (manifest_gen, prev)
        };
        drop(radix_guard);
        drop(active);

        // Supersede any prior manifest and finalize entries that have zero active holds or in-flight I/O.
        // Detached handles are freed strictly outside `entry.state` (`C-04`).
        if let Some(prior) = old_manifest {
            prior.superseded.store(true, Ordering::Release);
            let mut detached = DetachedResources::default();
            for entry in &prior.entries {
                let mut st = entry.state.lock();
                st.superseded = true;
                self.try_finalize_if_retired_into(entry, &mut st, &mut detached);
            }
            detached.reclaim(self);
        }

        if self.is_nvme_active()
            && (self.any_class_below_reserve() || self.any_class_above_high_watermark())
        {
            self.notify_coordinator();
        }

        Ok(manifest_gen)
    }

    fn begin_commit_publication(
        &self,
        session: &Mutex<KvSession>,
        client_op_id: u64,
    ) -> Result<(), KvError> {
        let mut session = session.lock();
        if session.liveness_state != LivenessState::Alive {
            return Err(KvError::AuthRequired);
        }
        let record = session
            .in_flight_ops
            .get_mut(&client_op_id)
            .ok_or(KvError::OpExpired)?;
        if !matches!(
            record.op_state,
            OpState::InFlight {
                cancel_requested_quiesced: None
            }
        ) {
            return Err(KvError::OpExpired);
        }
        record.op_state = OpState::PublishingCommit;
        Ok(())
    }

    /// Bounds both the candidates inspected and the leaves removed by a commit.
    fn sweep_metadata(&self) -> usize {
        use std::ops::Bound::{Excluded, Unbounded};

        let mut cursor = self.metadata_gc_cursor.lock();
        let mut inspected = 0usize;
        let mut reclaimed_count = 0usize;
        for _ in 0..NUM_MANIFEST_SHARDS {
            if inspected == METADATA_GC_INSPECT_K || reclaimed_count == METADATA_GC_BOUND_K {
                break;
            }
            let shard = &self.shards[cursor.0];
            // Match publication's lock order and keep the radix writer through cleanup.
            let radix_guard = self.radix_index.lock_writer();
            let removed_batch = {
                let mut map = shard.map.write();
                let mut order = shard.gc_order.lock();
                let mut to_remove = Vec::new();
                for (&generation, key) in order.range((Excluded(cursor.1), Unbounded)) {
                    cursor.1 = generation;
                    inspected += 1;
                    if map.get(key).is_some_and(|manifest| {
                        manifest.is_empty_and_unheld() && manifest.is_radix_leaf_or_unlinked()
                    }) {
                        to_remove.push(generation);
                    }
                    if inspected == METADATA_GC_INSPECT_K
                        || reclaimed_count + to_remove.len() == METADATA_GC_BOUND_K
                    {
                        break;
                    }
                }
                if inspected < METADATA_GC_INSPECT_K
                    && reclaimed_count + to_remove.len() < METADATA_GC_BOUND_K
                {
                    *cursor = ((cursor.0 + 1) % NUM_MANIFEST_SHARDS, 0);
                }
                to_remove
                    .into_iter()
                    .filter_map(|generation| {
                        order.remove(&generation).and_then(|key| map.remove(&key))
                    })
                    .inspect(|manifest| {
                        manifest
                            .namespace_generation
                            .remove(manifest.manifest_gen, &self.metrics)
                    })
                    .collect::<Vec<_>>()
            };
            for removed in removed_batch {
                let node = removed.radix_node.lock().upgrade();
                let freed_radix = node.as_ref().map_or(0, |node| {
                    self.radix_index.clear_and_prune_node_with_guard(
                        &radix_guard,
                        node,
                        |current| Arc::ptr_eq(current, &removed),
                    )
                });
                for entry in &removed.entries {
                    self.untrack_clock_entry(entry.slab_class, entry.entry_id);
                }
                self.metrics.metadata_bytes.fetch_sub_sat(freed_radix);
                reclaimed_count += 1;
            }
        }
        inspected
    }

    // ─── KVABORT ──────────────────────────────────────────────────────────────

    pub fn kv_abort(
        &self,
        peer: PeerCreds,
        session_id: &str,
        namespace: &str,
        quiesced: bool,
        write_lease_ids: &[u64],
    ) -> Result<usize, KvError> {
        let _ = self.require_arena_mgr()?;
        let _ = self.resolve_session(peer, session_id, Some(namespace))?;
        if write_lease_ids.len() > MAX_KV_BATCH_ITEMS {
            return Err(KvError::BatchLimitExceeded);
        }
        self.abort_write_leases_internal(session_id, quiesced, write_lease_ids)
    }

    fn abort_write_leases_internal(
        &self,
        session_id: &str,
        quiesced: bool,
        write_lease_ids: &[u64],
    ) -> Result<usize, KvError> {
        let mgr = self.require_arena_mgr()?;
        let mut lt = self.lease_table.lock();
        if quiesced && Self::has_pinned_writes(&lt, session_id, write_lease_ids) {
            return Err(KvError::OpInProgress);
        }
        Ok(self.abort_write_leases_locked(mgr, &mut lt, session_id, quiesced, write_lease_ids))
    }

    fn has_pinned_writes(lt: &LeaseTable, session_id: &str, write_lease_ids: &[u64]) -> bool {
        write_lease_ids.iter().any(|id| {
            lt.write_validation_pins.contains(id)
                && lt
                    .leases
                    .get(id)
                    .is_some_and(|lease| lease.holder_session_id == session_id)
        })
    }

    fn abort_write_leases_locked(
        &self,
        mgr: &KvShmArenaManager,
        lt: &mut LeaseTable,
        session_id: &str,
        quiesced: bool,
        write_lease_ids: &[u64],
    ) -> usize {
        let mut count = 0usize;
        for &lease_id in write_lease_ids {
            let matches = lt.leases.get(&lease_id).is_some_and(|l| {
                l.lease_kind == LeaseKind::Write && l.holder_session_id == session_id
            });
            if !matches {
                continue;
            }
            if quiesced {
                if let Some((lease, released_last_q)) = lt.remove_with_quarantine_release(lease_id)
                {
                    self.metrics.active_leases.fetch_sub_sat(1);
                    let stride = lease.slab_class.slot_stride();
                    self.metrics.tier2_held_bytes.fetch_sub_sat(stride);
                    if released_last_q {
                        self.metrics.tier2_quarantined_bytes.fetch_sub_sat(stride);
                    }
                    if let Some(arena) = mgr.arena(lease.slot_ref.arena_id) {
                        let _ = arena.allocator.lock().free_slot(lease.slot_ref.slot_index);
                    }
                    count += 1;
                }
            } else {
                if let Some((first_on_slot, slot_ref, slab_class, _)) =
                    lt.mark_lease_quarantined(lease_id)
                {
                    if first_on_slot {
                        self.metrics
                            .tier2_quarantined_bytes
                            .fetch_add(slab_class.slot_stride());
                    }
                    if let Some(arena) = mgr.arena(slot_ref.arena_id) {
                        let _ = arena.allocator.lock().mark_quarantined(slot_ref.slot_index);
                    }
                }
                count += 1;
            }
        }
        count
    }

    // ─── KVLEASE ──────────────────────────────────────────────────────────────

    #[allow(clippy::too_many_arguments)]
    pub fn kv_lease(
        &self,
        peer: PeerCreds,
        session_id: &str,
        client_op_id: u64,
        namespace: &str,
        key_version: u8,
        expected_prev_digest: [u8; 32],
        expected_start_pos: u64,
        logical_key_digests: &[[u8; 32]],
    ) -> Result<LeaseBatchReply, KvError> {
        let _ = self.require_arena_mgr()?;
        let (sess_arc, ns) = self.resolve_namespace_session(peer, session_id, namespace)?;
        if logical_key_digests.len() > MAX_KV_BATCH_ITEMS {
            return Err(KvError::BatchLimitExceeded);
        }
        if key_version == 2 && (expected_prev_digest != [0u8; 32] || expected_start_pos != 0) {
            return Err(KvError::InvalidSentinel);
        }
        if key_version != 1 && key_version != 2 {
            return Err(KvError::InvalidKey);
        }

        let fp = fingerprint_kvlease(
            namespace,
            key_version,
            &expected_prev_digest,
            expected_start_pos,
            logical_key_digests,
        );
        match self.claim_op(&sess_arc, client_op_id, fp)? {
            OpClaimDecision::Replay(OpReceipt::Lease { blocks, groups }) => {
                return self.replay_lease_batch(session_id, client_op_id, blocks, groups);
            }
            OpClaimDecision::Replay(_) => return Err(KvError::OpConflict),
            OpClaimDecision::Execute => {}
        }

        self.maybe_run_post_claim_hook(session_id, client_op_id);

        let active = ns.active.read();
        let now = self.now_mono_ms();
        let now_ns = self.now_mono_ns();
        let expires_at = now.saturating_add(self.cfg.lease_ttl_ms);

        let mut prev_digest = expected_prev_digest;
        let mut next_pos = expected_start_pos;
        let mut prev_v1_meta: Option<LogicalBlockKey> = None;
        let mut leased_blocks = Vec::new();
        let mut created_lease_ids: Vec<u64> = Vec::new();

        for (logical_idx, &digest) in logical_key_digests.iter().enumerate() {
            let mkey = ManifestKey {
                namespace: namespace.to_string(),
                namespace_generation: active.id,
                key_version,
                key_digest: digest,
            };
            let manifest = {
                let shard = &self.shards[mkey.shard_index()];
                shard.map.read().get(&mkey).cloned()
            };
            let Some(manifest) = manifest else {
                break;
            };
            if manifest.superseded.load(Ordering::Acquire) {
                break;
            }

            // Key-version 1 chain adjacency validation (`BR2.1`).
            if key_version == 1 {
                let ParsedManifestMeta::V1(ref meta) = manifest.parsed_meta else {
                    break;
                };
                if meta.parent_logical_digest != prev_digest || meta.position_start != next_pos {
                    break;
                }
                if let Some(ref prev_meta) = prev_v1_meta
                    && !prev_meta.same_config_and_rank(meta)
                {
                    break;
                }
            }

            // Acquire holds across all `0..G-1` entries of this block (ascending `entry_id`, then `LeaseTable`).
            let mut block_entries: Vec<Arc<BlockEntry>> = manifest.entries.clone();
            block_entries.sort_by_key(|e| e.entry_id);

            let mut entry_guards: Vec<_> = block_entries.iter().map(|e| e.state.lock()).collect();
            let all_ram = entry_guards
                .iter()
                .all(|st| !st.superseded && st.peek_leaseable_ram().is_some());
            if !all_ram {
                break;
            }

            let group_count = entry_guards.len();
            let mut lt = self.lease_table.lock();
            if lt.len().saturating_add(group_count) > self.cfg.max_active_leases {
                drop(lt);
                drop(entry_guards);
                if leased_blocks.is_empty() {
                    self.clear_inflight_on_error(&sess_arc, client_op_id);
                    return Err(KvError::LeaseLimitExceeded);
                }
                break;
            }

            let mut group_replies = Vec::with_capacity(group_count);
            for (idx, st) in entry_guards.iter_mut().enumerate() {
                let Some((ram_handle, was_unleased_promo)) = st.lease_ram_cancelling_spill() else {
                    break;
                };
                if was_unleased_promo {
                    self.metrics.promotions_leased_total.fetch_add(1);
                }
                block_entries[idx].touch(now_ns);

                let slab_class = ram_handle.slab_class;
                let lease_id = self.next_lease_id.fetch_add(1, Ordering::Relaxed);
                let had_holds = !st.hold_ids.is_empty();
                st.hold_ids.push(lease_id);
                if !had_holds {
                    self.metrics
                        .tier2_held_bytes
                        .fetch_add(slab_class.slot_stride());
                }

                let lease = SlotLease {
                    lease_id,
                    holder_session_id: session_id.to_string(),
                    holder_client_op_id: client_op_id,
                    origin_session_id: session_id.to_string(),
                    origin_client_op_id: client_op_id,
                    handed_off: false,
                    namespace: namespace.to_string(),
                    namespace_generation: active.id,
                    slot_ref: ram_handle.slot_ref,
                    slot_generation: ram_handle.generation,
                    slab_class,
                    lease_kind: LeaseKind::Read,
                    manifest_gen: Some(manifest.manifest_gen),
                    logical_idx: Some(logical_idx),
                    layer_group_id: Some(block_entries[idx].layer_group_id),
                    payload_bytes: ram_handle.payload_bytes,
                    crc32: ram_handle.crc32,
                    entry: Some(Arc::clone(&block_entries[idx])),
                    expires_at_mono_ms: expires_at,
                    quarantine_state: QuarantineState::Active,
                };
                group_replies.push(lease.read_group_reply());
                lt.insert(lease);
                created_lease_ids.push(lease_id);
            }
            self.metrics.active_leases.fetch_add(group_count as u64);
            drop(lt);
            drop(entry_guards);

            group_replies.sort_by_key(|g| g.layer_group_id);
            leased_blocks.push(LeasedBlockReply {
                logical_idx,
                manifest_gen: manifest.manifest_gen,
                lease_ttl_ms: self.cfg.lease_ttl_ms,
                groups: group_replies,
            });

            if key_version == 1
                && let ParsedManifestMeta::V1(ref meta) = manifest.parsed_meta
            {
                prev_digest = digest;
                next_pos = meta.position_start.saturating_add(meta.tokens.len() as u64);
                prev_v1_meta = Some((**meta).clone());
            }
        }

        drop(active);
        let reply = LeaseBatchReply {
            contiguous_ready_blocks: leased_blocks.len(),
            blocks: leased_blocks,
        };

        // Check concurrent `KVRELEASE_OP` cancel_requested before finalizing as Completed.
        let cancel_q = {
            let mut sess = sess_arc.lock();
            let cancel_q = sess
                .in_flight_ops
                .get(&client_op_id)
                .and_then(|r| match r.op_state {
                    OpState::InFlight {
                        cancel_requested_quiesced,
                    } => cancel_requested_quiesced,
                    _ => None,
                });
            if cancel_q.is_some() {
                sess.record_terminal(SessionOpRecord {
                    client_op_id,
                    cmd_fingerprint: fp,
                    op_state: OpState::CancelledByReleaseOp,
                });
            } else {
                sess.record_terminal(SessionOpRecord {
                    client_op_id,
                    cmd_fingerprint: fp,
                    op_state: OpState::Completed(OpReceipt::Lease {
                        blocks: reply.contiguous_ready_blocks,
                        groups: created_lease_ids.len(),
                    }),
                });
            }
            cancel_q
        };

        if let Some(q) = cancel_q {
            if q != 0 {
                self.release_read_leases_internal(
                    session_id,
                    Some(client_op_id),
                    &created_lease_ids,
                );
            } else {
                self.quarantine_leases_internal(session_id, client_op_id, &created_lease_ids);
            }
            return Err(KvError::OpExpired);
        }

        Ok(reply)
    }

    // ─── KVHANDOFF ────────────────────────────────────────────────────────────

    pub fn kv_handoff(
        &self,
        peer: PeerCreds,
        to_worker_session_id: &str,
        client_op_id: u64,
        namespace: &str,
        from_session_id: &str,
        read_lease_ids: &[u64],
    ) -> Result<Vec<HandoffLeaseReply>, KvError> {
        let _ = self.require_arena_mgr()?;
        let sess_arc = self.resolve_session(peer, to_worker_session_id, Some(namespace))?;
        if read_lease_ids.is_empty() || read_lease_ids.len() > MAX_KV_BATCH_ITEMS {
            return Err(KvError::BatchLimitExceeded);
        }

        // Reject duplicate lease IDs in a single handoff batch.
        let mut uniq = HashSet::with_capacity(read_lease_ids.len());
        if read_lease_ids.iter().any(|id| !uniq.insert(*id)) {
            return Err(KvError::HandoffRejected);
        }

        let fp = fingerprint_kvhandoff(namespace, from_session_id, read_lease_ids);
        match self.claim_op(&sess_arc, client_op_id, fp)? {
            OpClaimDecision::Replay(OpReceipt::Handoff) => {
                return self.replay_handoff(to_worker_session_id, client_op_id, read_lease_ids);
            }
            OpClaimDecision::Replay(_) => return Err(KvError::OpConflict),
            OpClaimDecision::Execute => {}
        }

        self.maybe_run_post_claim_hook(to_worker_session_id, client_op_id);

        // Two-phase lock acquisition (`BlockEntry` ascending -> `LeaseTable`) for deadlock freedom!
        let snapshot_entries: Vec<Arc<BlockEntry>> = {
            let lt = self.lease_table.lock();
            let mut entries = Vec::with_capacity(read_lease_ids.len());
            for &id in read_lease_ids {
                let Some(lease) = lt.leases.get(&id) else {
                    drop(lt);
                    self.clear_inflight_on_error(&sess_arc, client_op_id);
                    return Err(KvError::HandoffRejected);
                };
                if let Some(ref e) = lease.entry {
                    entries.push(Arc::clone(e));
                }
            }
            entries
        };

        let mut unique_entries = dedup_and_sort_entries(snapshot_entries);
        let entry_guards: Vec<_> = unique_entries.iter().map(|e| e.state.lock()).collect();

        let now = self.now_mono_ms();
        let mut lt = self.lease_table.lock();

        // Phase 2 strict all-or-nothing validation under ascending entry locks + LeaseTable lock.
        for &id in read_lease_ids {
            let valid = lt.leases.get(&id).is_some_and(|l| {
                l.lease_kind == LeaseKind::Read
                    && l.holder_session_id == from_session_id
                    && l.namespace == namespace
                    && l.quarantine_state == QuarantineState::Active
                    && now < l.expires_at_mono_ms
                    && l.entry.as_ref().is_some_and(|entry| {
                        unique_entries
                            .binary_search_by_key(&entry.entry_id, |e| e.entry_id)
                            .is_ok_and(|idx| {
                                !matches!(entry_guards[idx].location, BlockLocation::InvalidRam(_))
                            })
                    })
            });
            if !valid {
                drop(lt);
                drop(entry_guards);
                self.clear_inflight_on_error(&sess_arc, client_op_id);
                return Err(KvError::HandoffRejected);
            }
        }

        // Atomically rebind every lease to `to_worker_session_id`, preserving `read_lease_id`.
        let mut replies = Vec::with_capacity(read_lease_ids.len());
        for &id in read_lease_ids {
            if let Some(rebound) = lt.rebind_holder(id, to_worker_session_id, client_op_id) {
                replies.push(rebound.handoff_reply(now));
            }
        }
        drop(lt);
        drop(entry_guards);
        unique_entries.clear();

        // Check concurrent `KVRELEASE_OP` cancel_requested.
        let cancel_q = {
            let mut sess = sess_arc.lock();
            let cancel_q = sess
                .in_flight_ops
                .get(&client_op_id)
                .and_then(|r| match r.op_state {
                    OpState::InFlight {
                        cancel_requested_quiesced,
                    } => cancel_requested_quiesced,
                    _ => None,
                });
            if cancel_q.is_some() {
                sess.record_terminal(SessionOpRecord {
                    client_op_id,
                    cmd_fingerprint: fp,
                    op_state: OpState::CancelledByReleaseOp,
                });
            } else {
                sess.record_terminal(SessionOpRecord {
                    client_op_id,
                    cmd_fingerprint: fp,
                    op_state: OpState::Completed(OpReceipt::Handoff),
                });
            }
            cancel_q
        };

        if let Some(q) = cancel_q {
            if q != 0 {
                self.release_read_leases_internal(
                    to_worker_session_id,
                    Some(client_op_id),
                    read_lease_ids,
                );
            } else {
                self.quarantine_leases_internal(to_worker_session_id, client_op_id, read_lease_ids);
            }
            return Err(KvError::OpExpired);
        }

        Ok(replies)
    }

    // ─── KVRELEASE ────────────────────────────────────────────────────────────

    pub fn kv_release(
        &self,
        peer: PeerCreds,
        session_id: &str,
        namespace: &str,
        read_lease_ids: &[u64],
    ) -> Result<usize, KvError> {
        let _ = self.require_arena_mgr()?;
        let _ = self.resolve_session(peer, session_id, Some(namespace))?;
        if read_lease_ids.len() > MAX_KV_BATCH_ITEMS {
            return Err(KvError::BatchLimitExceeded);
        }
        Ok(self.release_read_leases_internal(session_id, None, read_lease_ids))
    }

    fn release_read_leases_internal(
        &self,
        session_id: &str,
        holder_op: Option<u64>,
        read_lease_ids: &[u64],
    ) -> usize {
        if self.arena_mgr.is_none() {
            return 0;
        }
        // Phase 1: snapshot `BlockEntry` for EVERY requested read `lease_id` regardless of current
        // `holder_session_id` so a concurrent `KVHANDOFF` into `session_id` between Phase 1 and
        // Phase 2 can never orphan a hold ID in `BlockEntryState::hold_ids` (`F-01`).
        let snapshot_entries: Vec<Arc<BlockEntry>> = {
            let lt = self.lease_table.lock();
            read_lease_ids
                .iter()
                .filter_map(|id| {
                    lt.leases
                        .get(id)
                        .filter(|l| l.lease_kind == LeaseKind::Read)
                        .and_then(|l| l.entry.clone())
                })
                .collect()
        };

        let unique_entries = dedup_and_sort_entries(snapshot_entries);
        let mut entry_guards: Vec<_> = unique_entries.iter().map(|e| e.state.lock()).collect();
        let entry_idx_map: HashMap<(u64, u16), usize> = unique_entries
            .iter()
            .enumerate()
            .map(|(i, e)| (e.entry_id, i))
            .collect();

        // Phase 2: lock LeaseTable under ascending entry locks and remove matching leases whose
        // target `BlockEntry` lock is held (retrying if a brand-new lease appeared concurrently).
        let mut removed_leases = Vec::new();
        let mut retry_ids = Vec::new();
        {
            let mut lt = self.lease_table.lock();
            for &id in read_lease_ids {
                if let Some(l) = lt.leases.get(&id)
                    && l.lease_kind == LeaseKind::Read
                    && l.holder_session_id == session_id
                    && holder_op.is_none_or(|op| l.holder_client_op_id == op)
                {
                    let entry_locked = l
                        .entry
                        .as_ref()
                        .is_none_or(|e| entry_idx_map.contains_key(&e.entry_id));
                    if !entry_locked {
                        retry_ids.push(id);
                        continue;
                    }
                    if let Some((lease, released_last_q)) = lt.remove_with_quarantine_release(id) {
                        removed_leases.push((lease, released_last_q));
                    }
                }
            }
        }

        let mut released_count = removed_leases.len();
        let mut detached = DetachedResources::default();
        for (lease, released_last_q) in removed_leases {
            self.metrics.active_leases.fetch_sub_sat(1);
            let stride = lease.slab_class.slot_stride();
            if released_last_q {
                self.metrics.tier2_quarantined_bytes.fetch_sub_sat(stride);
            }
            if let Some(ref entry) = lease.entry
                && let Some(&idx) = entry_idx_map.get(&entry.entry_id)
            {
                let st = &mut entry_guards[idx];
                if let Some(pos) = st.hold_ids.iter().position(|&hid| hid == lease.lease_id) {
                    st.hold_ids.swap_remove(pos);
                }
                if st.hold_ids.is_empty() {
                    self.metrics.tier2_held_bytes.fetch_sub_sat(stride);
                    self.try_finalize_if_retired_into(entry, st, &mut detached);
                }
            }
        }
        drop(entry_guards);
        detached.reclaim(self);

        if !retry_ids.is_empty() {
            released_count += self.release_read_leases_internal(session_id, holder_op, &retry_ids);
        }

        released_count
    }

    fn quarantine_leases_internal(
        &self,
        session_id: &str,
        holder_op: u64,
        lease_ids: &[u64],
    ) -> usize {
        let Some(mgr) = self.arena_mgr.as_ref() else {
            return 0;
        };
        let mut lt = self.lease_table.lock();
        let mut count = 0usize;
        for &id in lease_ids {
            if lt.leases.get(&id).is_some_and(|l| {
                l.holder_session_id == session_id && l.holder_client_op_id == holder_op
            }) {
                if let Some((first_on_slot, slot_ref, slab_class, lease_kind)) =
                    lt.mark_lease_quarantined(id)
                {
                    if first_on_slot {
                        self.metrics
                            .tier2_quarantined_bytes
                            .fetch_add(slab_class.slot_stride());
                    }
                    if lease_kind == LeaseKind::Write
                        && let Some(arena) = mgr.arena(slot_ref.arena_id)
                    {
                        let _ = arena.allocator.lock().mark_quarantined(slot_ref.slot_index);
                    }
                }
                count += 1;
            }
        }
        count
    }

    // ─── KVRECOVER ────────────────────────────────────────────────────────────

    /// Canonical 5-state `KVRECOVER` (`active`, `committed`, `in_progress`, `handed_off`, `expired`).
    pub fn kv_recover(
        &self,
        peer: PeerCreds,
        session_id: &str,
        client_op_id: u64,
    ) -> Result<RecoverReply, KvError> {
        self.kv_recover_with_queued_op(peer, session_id, client_op_id, false)
    }

    /// Includes work admitted by the Unix listener but not yet claimed by a worker.
    pub fn kv_recover_with_queued_op(
        &self,
        peer: PeerCreds,
        session_id: &str,
        client_op_id: u64,
        queued: bool,
    ) -> Result<RecoverReply, KvError> {
        let _ = self.require_arena_mgr()?;
        let sess_arc = self.resolve_session(peer, session_id, None)?;
        if client_op_id == 0 {
            return Err(KvError::InvalidOpId);
        }

        if queued || sess_arc.lock().in_flight_ops.contains_key(&client_op_id) {
            return Ok(RecoverReply::InProgress);
        }

        // 1. Check live leases held by `(session_id, client_op_id)` independently of `op_table` eviction!
        let now = self.now_mono_ms();
        let (live_active, was_handed_off) = {
            let lt = self.lease_table.lock();
            let ids = lt.lease_ids_for_holder_op(session_id, client_op_id);
            let mut active = Vec::new();
            for id in ids {
                if let Some(l) = lt.leases.get(&id)
                    && l.holder_session_id == session_id
                    && l.quarantine_state == QuarantineState::Active
                    && now < l.expires_at_mono_ms
                {
                    active.push(AllocSlotReply {
                        boot_epoch_id: l.slot_ref.boot_epoch_id,
                        arena_id: l.slot_ref.arena_id,
                        slot_idx: l.slot_ref.slot_index,
                        generation: l.slot_generation,
                        lease_id: l.lease_id,
                        lease_ttl_ms: l.expires_at_mono_ms.saturating_sub(now),
                    });
                }
            }
            active.sort_by_key(|a| a.lease_id);
            let handed = lt.was_origin_handed_off(session_id, client_op_id);
            (active, handed)
        };

        // 2. Check session `op_table` for `InFlight` or `Completed(Commit)`.
        let sess = sess_arc.lock();
        if sess.in_flight_ops.contains_key(&client_op_id) {
            return Ok(RecoverReply::InProgress);
        }
        if let Some(rec) = sess.terminal_ops.get(&client_op_id) {
            match &rec.op_state {
                OpState::Completed(OpReceipt::Commit(mgen)) => {
                    return Ok(RecoverReply::Committed(*mgen));
                }
                OpState::CancelledByReleaseOp | OpState::CancelledBeforeClaim => {
                    return Ok(RecoverReply::Expired);
                }
                _ => {}
            }
        }
        drop(sess);

        if !live_active.is_empty() {
            return Ok(RecoverReply::Active(live_active));
        }
        if was_handed_off {
            return Ok(RecoverReply::HandedOff);
        }

        Ok(RecoverReply::Expired)
    }

    // ─── KVRELEASE_OP ─────────────────────────────────────────────────────────

    pub fn kv_release_op(
        &self,
        peer: PeerCreds,
        session_id: &str,
        client_op_id: u64,
        quiesced: bool,
    ) -> Result<usize, KvError> {
        let _ = self.require_arena_mgr()?;
        let sess_arc = self.resolve_session(peer, session_id, None)?;
        if client_op_id == 0 {
            return Err(KvError::InvalidOpId);
        }

        // If `InFlight`, atomically set `cancel_requested_quiesced = Some(q)` and return retryable error.
        {
            let mut sess = sess_arc.lock();
            if let Some(rec) = sess.in_flight_ops.get_mut(&client_op_id) {
                if let OpState::InFlight {
                    ref mut cancel_requested_quiesced,
                } = rec.op_state
                {
                    let q = u8::from(quiesced);
                    // Once an owner reports unquiesced access, retain the conservative result.
                    *cancel_requested_quiesced = match *cancel_requested_quiesced {
                        Some(0) => Some(0),
                        _ => Some(q),
                    };
                }
                // PublishingCommit has already crossed its cancellation boundary.
                return Err(KvError::OpInProgress);
            }
            if !sess.terminal_ops.contains_key(&client_op_id)
                && client_op_id > sess.retired_before_op_id
                && sess.max_seen_op_id.saturating_sub(client_op_id) <= OP_WINDOW_W
            {
                // A request still queued on another socket must see this cancellation
                // before it can claim the ID and allocate holds.
                sess.record_terminal(SessionOpRecord {
                    client_op_id,
                    cmd_fingerprint: [0; 32],
                    op_state: OpState::CancelledBeforeClaim,
                });
            }
        }

        // Not InFlight: release or quarantine all live holds for `(session_id, client_op_id)`.
        let (write_ids, read_ids) = {
            let lt = self.lease_table.lock();
            let ids = lt.lease_ids_for_holder_op(session_id, client_op_id);
            let mut writes = Vec::new();
            let mut reads = Vec::new();
            for id in ids {
                if let Some(l) = lt.leases.get(&id)
                    && l.holder_session_id == session_id
                {
                    match l.lease_kind {
                        LeaseKind::Write => writes.push(id),
                        LeaseKind::Read => reads.push(id),
                    }
                }
            }
            (writes, reads)
        };

        let mut total = 0usize;
        if !write_ids.is_empty() {
            total += self.abort_write_leases_internal(session_id, quiesced, &write_ids)?;
        }
        if !read_ids.is_empty() {
            if quiesced {
                total +=
                    self.release_read_leases_internal(session_id, Some(client_op_id), &read_ids);
            } else {
                total += self.quarantine_leases_internal(session_id, client_op_id, &read_ids);
            }
        }
        Ok(total)
    }

    // ─── Maintenance Tick & Process-Death Reclamation ─────────────────────────

    /// 1-second TTL quarantine sweep (`BR1.4`, `reliability-design.md`).
    /// Expired `Active` leases transition to `Quarantined` without freeing slots while holder is `Alive`.
    pub fn sweep_expired_leases(&self) -> usize {
        let Some(mgr) = self.arena_mgr.as_ref() else {
            return 0;
        };
        let now = self.now_mono_ms();
        let mut lt = self.lease_table.lock();
        let expired_ids: Vec<u64> = lt
            .leases
            .values()
            .filter(|l| {
                l.quarantine_state == QuarantineState::Active && now >= l.expires_at_mono_ms
            })
            .map(|l| l.lease_id)
            .collect();
        let mut quarantined_now = 0usize;
        for id in expired_ids {
            if let Some((first_on_slot, slot_ref, slab_class, lease_kind)) =
                lt.mark_lease_quarantined(id)
            {
                if first_on_slot {
                    self.metrics
                        .tier2_quarantined_bytes
                        .fetch_add(slab_class.slot_stride());
                }
                if lease_kind == LeaseKind::Write
                    && let Some(arena) = mgr.arena(slot_ref.arena_id)
                {
                    let _ = arena.allocator.lock().mark_quarantined(slot_ref.slot_index);
                }
                quarantined_now += 1;
            }
        }
        quarantined_now
    }

    /// Marks a specific `session_id` as `ProcessDead`, reclaims all `Active` and `Quarantined`
    /// holds owned by it, and evicts its dead session record + origin-handoff history (`NFR2.1`).
    pub fn reclaim_dead_session(&self, session_id: &str) -> usize {
        {
            let sessions = self.sessions.lock();
            if let Some(sess_arc) = sessions.get(session_id) {
                let mut sess = sess_arc.lock();
                if sess.liveness_state != LivenessState::ProcessDead {
                    sess.liveness_state = LivenessState::ProcessDead;
                    self.metrics.active_sessions.fetch_sub_sat(1);
                }
            }
        }
        let reclaimed = self.reclaim_holds_for_session(session_id);
        self.lease_table.lock().purge_session(session_id);
        self.sessions.lock().remove(session_id);
        reclaimed
    }

    /// Marks every `Alive` session matching `dead_pid` as `ProcessDead`, reclaims all holds,
    /// and evicts dead session records + origin-handoff history (`NFR2.1`).
    pub fn reclaim_dead_pid(&self, dead_pid: u32) -> usize {
        let dead_session_ids: Vec<String> = {
            let sessions = self.sessions.lock();
            sessions
                .iter()
                .filter_map(|(sid, arc)| {
                    let mut sess = arc.lock();
                    if sess.peer_pid == dead_pid && sess.liveness_state == LivenessState::Alive {
                        sess.liveness_state = LivenessState::ProcessDead;
                        self.metrics.active_sessions.fetch_sub_sat(1);
                        Some(sid.clone())
                    } else {
                        None
                    }
                })
                .collect()
        };

        let mut reclaimed = 0usize;
        for sid in dead_session_ids {
            reclaimed += self.reclaim_holds_for_session(&sid);
            self.lease_table.lock().purge_session(&sid);
            self.sessions.lock().remove(&sid);
        }
        reclaimed
    }

    fn reclaim_holds_for_session(&self, session_id: &str) -> usize {
        let Some(mgr) = self.arena_mgr.as_ref() else {
            return 0;
        };

        // Phase 1: snapshot all leases and associated BlockEntries held by `session_id`.
        let (write_ids, read_ids, entries) = {
            let lt = self.lease_table.lock();
            let mut writes = Vec::new();
            let mut reads = Vec::new();
            let mut entries = Vec::new();
            for lease in lt.leases.values() {
                if lease.holder_session_id == session_id {
                    match lease.lease_kind {
                        LeaseKind::Write => writes.push(lease.lease_id),
                        LeaseKind::Read => {
                            reads.push(lease.lease_id);
                            if let Some(ref e) = lease.entry {
                                entries.push(Arc::clone(e));
                            }
                        }
                    }
                }
            }
            (writes, reads, entries)
        };

        let mut total = 0usize;
        if !write_ids.is_empty() {
            // Process is verified dead -> safe to quiesce=1 and free write/quarantined slots!
            let mut lt = self.lease_table.lock();
            while Self::has_pinned_writes(&lt, session_id, &write_ids) {
                self.write_validation_done.wait(&mut lt);
            }
            total += self.abort_write_leases_locked(mgr, &mut lt, session_id, true, &write_ids);
        }

        if !read_ids.is_empty() {
            let unique_entries = dedup_and_sort_entries(entries);
            let mut entry_guards: Vec<_> = unique_entries.iter().map(|e| e.state.lock()).collect();
            let entry_idx_map: HashMap<(u64, u16), usize> = unique_entries
                .iter()
                .enumerate()
                .map(|(i, e)| (e.entry_id, i))
                .collect();

            let mut removed = Vec::new();
            {
                let mut lt = self.lease_table.lock();
                for id in read_ids {
                    if lt
                        .leases
                        .get(&id)
                        .is_some_and(|l| l.holder_session_id == session_id)
                        && let Some((l, released_last_q)) = lt.remove_with_quarantine_release(id)
                    {
                        removed.push((l, released_last_q));
                    }
                }
            }

            total += removed.len();
            let mut detached = DetachedResources::default();
            for (lease, released_last_q) in removed {
                self.metrics.active_leases.fetch_sub_sat(1);
                let stride = lease.slab_class.slot_stride();
                if released_last_q {
                    self.metrics.tier2_quarantined_bytes.fetch_sub_sat(stride);
                }
                if let Some(ref entry) = lease.entry
                    && let Some(&idx) = entry_idx_map.get(&entry.entry_id)
                {
                    let st = &mut entry_guards[idx];
                    if let Some(pos) = st.hold_ids.iter().position(|&hid| hid == lease.lease_id) {
                        st.hold_ids.swap_remove(pos);
                    }
                    if st.hold_ids.is_empty() {
                        self.metrics.tier2_held_bytes.fetch_sub_sat(stride);
                        self.try_finalize_if_retired_into(entry, st, &mut detached);
                    }
                }
            }
            drop(entry_guards);
            detached.reclaim(self);
        }

        total
    }
}

/// Validates path-safe `<session_id>` (`[A-Za-z0-9_.-]{1,128}`, rejecting `.` and `..`).
pub fn validate_kv_session_id(session_id: &str) -> Result<(), KvError> {
    if session_id.is_empty()
        || session_id.len() > 128
        || session_id == "."
        || session_id == ".."
        || !session_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
    {
        return Err(KvError::InvalidKey);
    }
    Ok(())
}

/// Validates `<ns>` length and characters (`1..=256`, no NUL or ASCII whitespace).
pub fn validate_kv_namespace(namespace: &str) -> Result<(), KvError> {
    validate_namespace(namespace).map_err(|_| KvError::InvalidKey)
}

fn dedup_and_sort_entries(mut entries: Vec<Arc<BlockEntry>>) -> Vec<Arc<BlockEntry>> {
    entries.sort_by_key(|e| e.entry_id);
    entries.dedup_by_key(|e| e.entry_id);
    entries
}

fn fingerprint_kvalloc(namespace: &str, size_class: u8, count: usize) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"KVALLOC\0");
    h.update(namespace.as_bytes());
    h.update(&[0, size_class]);
    h.update(&(count as u64).to_le_bytes());
    *h.finalize().as_bytes()
}

fn fingerprint_kvcommit(
    namespace: &str,
    key_version: u8,
    logical_key_digest: &[u8; 32],
    expected_groups: u16,
    manifest_meta_bytes: &[u8],
    groups: &[CommitGroupSpec],
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"KVCOMMIT\0");
    h.update(namespace.as_bytes());
    h.update(&[0, key_version]);
    h.update(logical_key_digest);
    h.update(&expected_groups.to_le_bytes());
    h.update(&(manifest_meta_bytes.len() as u64).to_le_bytes());
    h.update(manifest_meta_bytes);
    for g in groups {
        h.update(&g.write_lease_id.to_le_bytes());
        h.update(&g.layer_group_id.to_le_bytes());
        h.update(&g.payload_bytes.to_le_bytes());
        h.update(&g.crc32.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

fn fingerprint_kvlease(
    namespace: &str,
    key_version: u8,
    expected_prev_digest: &[u8; 32],
    expected_start_pos: u64,
    digests: &[[u8; 32]],
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"KVLEASE\0");
    h.update(namespace.as_bytes());
    h.update(&[0, key_version]);
    h.update(expected_prev_digest);
    h.update(&expected_start_pos.to_le_bytes());
    for d in digests {
        h.update(d);
    }
    *h.finalize().as_bytes()
}

fn fingerprint_kvhandoff(
    namespace: &str,
    from_session_id: &str,
    read_lease_ids: &[u64],
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"KVHANDOFF\0");
    h.update(namespace.as_bytes());
    h.update(&[0]);
    h.update(from_session_id.as_bytes());
    h.update(&[0]);
    for &id in read_lease_ids {
        h.update(&id.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    use kachedb_proto_tensor::{
        EngineScheme, ExecConfigInput, KvLayout, KvTensorDType, Kvb1Header,
    };
    use kachedb_shm::KvShmArenaConfig;
    use std::path::PathBuf;
    use std::sync::Barrier;
    use std::sync::atomic::AtomicUsize;

    static TEST_SEQ: AtomicUsize = AtomicUsize::new(0);

    struct TestEnv {
        dir: PathBuf,
        mgr: Arc<KvShmArenaManager>,
        orch: Arc<KvCacheOrchestrator>,
    }

    impl TestEnv {
        fn new(tag: &str, cfg: KvOrchestratorConfig) -> Self {
            let n = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "kdb_u1_kv_{}_{}_{}",
                std::process::id(),
                tag,
                n
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let arena_cfg = KvShmArenaConfig {
                instance_id: format!("kv{n}"),
                shm_dir: dir.clone(),
                ram_max_mb: 2,
                class_weights: [100, 0, 0], // Kv64KB only (~30 slots)
                high_watermark: 80,
                low_watermark: 65,
                promotion_reserve_pct: 10,
                nvme_active: false,
            };
            let mgr = Arc::new(KvShmArenaManager::create(arena_cfg).unwrap());
            let orch = Arc::new(KvCacheOrchestrator::new(Arc::clone(&mgr), cfg));
            Self { dir, mgr, orch }
        }
    }

    impl Drop for TestEnv {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn peer(pid: u32) -> PeerCreds {
        PeerCreds {
            uid: 1000,
            gid: 1000,
            pid,
        }
    }

    fn sample_v1_key(pos: u64, parent: [u8; 32], tokens: Vec<u32>) -> LogicalBlockKey {
        let ec = ExecConfigInput {
            rope_type: "llama3".into(),
            rope_base: 500_000.0,
            rope_factors: vec![1],
            sliding_window: 0,
            softcap: 0.0,
            attn_variant: 1,
            pos_emb_scheme: 1,
            kv_scale_mode: 0,
            static_scales: vec![],
        };
        LogicalBlockKey {
            namespace: "default".into(),
            engine_scheme: EngineScheme::VllmFixedBlock,
            model_id: "test-model".into(),
            weights_revision: "rev1".into(),
            adapter_id: String::new(),
            adapter_revision: String::new(),
            exec_config_digest: ec.digest().unwrap(),
            multimodal_hash: [0u8; 32],
            dtype: KvTensorDType::FP16,
            kv_layout: KvLayout::VllmV1,
            num_layers: 2,
            num_heads: 1,
            head_dim: 2,
            block_size: 2,
            tp_rank: 0,
            tp_world_size: 1,
            pp_rank: 0,
            pp_world_size: 1,
            position_start: pos,
            parent_logical_digest: parent,
            tokens,
        }
    }

    fn sample_v2_key(page_hash: &str) -> SglangOpaqueKey {
        SglangOpaqueKey {
            namespace: "default".into(),
            model_id: "test-model".into(),
            weights_revision: "rev1".into(),
            adapter_id: String::new(),
            adapter_revision: String::new(),
            exec_config_digest: [0x11u8; 32],
            dtype: KvTensorDType::FP16,
            kv_layout: KvLayout::SglangHiCache,
            num_layers: 1,
            num_heads: 1,
            head_dim: 2,
            page_size: 2,
            tp_rank: 0,
            tp_world_size: 1,
            pp_rank: 0,
            pp_world_size: 1,
            sglang_page_hash: page_hash.to_string(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn write_valid_group_slot(
        mgr: &KvShmArenaManager,
        alloc: &AllocSlotReply,
        logical_digest: [u8; 32],
        group_id: u16,
        expected_groups: u16,
        num_layers: u16,
        layout: KvLayout,
        fill_byte: u8,
    ) -> CommitGroupSpec {
        let (layer_start, layer_cnt) =
            compute_layer_group_range(num_layers, expected_groups, group_id).unwrap();
        let group_digest = GroupBlockKey::digest(logical_digest, group_id, expected_groups);
        let payload_len = Kvb1Header::checked_payload_bytes(layer_cnt, 1, 2, 2, KvTensorDType::FP16)
            .unwrap() as usize;
        let payload = vec![fill_byte; payload_len];
        let hdr = Kvb1Header::new_with_payload(
            group_digest,
            KvTensorDType::FP16,
            layout,
            group_id,
            expected_groups,
            layer_start,
            layer_cnt,
            2,
            1,
            2,
            alloc.boot_epoch_id,
            alloc.generation,
            &payload,
        )
        .unwrap();
        // SAFETY: The test owns this allocated slot and has not submitted it to a commit.
        unsafe {
            mgr.arena(alloc.arena_id)
                .unwrap()
                .write_slot_frame(alloc.slot_idx, &hdr, &payload)
                .unwrap();
        }
        CommitGroupSpec {
            write_lease_id: alloc.lease_id,
            layer_group_id: group_id,
            payload_bytes: hdr.payload_bytes,
            crc32: hdr.crc32,
        }
    }

    #[test]
    fn commit_failure_retains_write_leases_and_kvabort_quiesced_0_and_1() {
        let env = TestEnv::new("abort", KvOrchestratorConfig::default());
        env.orch.kv_hello(peer(10), 1, "w1", "default").unwrap();

        let allocs = env
            .orch
            .kv_alloc(peer(10), "w1", 1, "default", 0, 2)
            .unwrap();
        assert_eq!(allocs.len(), 2);

        let key = sample_v1_key(0, [0u8; 32], vec![1, 2]);
        let meta = key.encode_canonical().unwrap();
        let digest = key.digest().unwrap();

        // Attempt commit WITHOUT writing valid KVB1 header -> must fail with InvalidHeader
        let bad_groups = vec![CommitGroupSpec {
            write_lease_id: allocs[0].lease_id,
            layer_group_id: 0,
            payload_bytes: 32,
            crc32: 0xDEADBEEF,
        }];
        let err = env
            .orch
            .kv_commit(
                peer(10),
                "w1",
                2,
                "default",
                1,
                digest,
                1,
                &meta,
                &bad_groups,
            )
            .unwrap_err();
        assert_eq!(err, KvError::InvalidHeader);

        // Worker still owns both write leases!
        let rec = env.orch.kv_recover(peer(10), "w1", 1).unwrap();
        assert!(matches!(rec, RecoverReply::Active(ref v) if v.len() == 2));

        // Abort slot 0 with quiesced=0 -> Quarantined (slot stays off free list!)
        let free_before = env.mgr.arena(0).unwrap().allocator.lock().free_slots();
        assert_eq!(
            env.orch
                .kv_abort(peer(10), "w1", "default", false, &[allocs[0].lease_id])
                .unwrap(),
            1
        );
        assert_eq!(
            env.mgr.arena(0).unwrap().allocator.lock().free_slots(),
            free_before
        );
        assert!(env.orch.metrics_snapshot().kv_tier2_quarantined_bytes > 0);

        // Abort slot 1 with quiesced=1 -> freed immediately!
        assert_eq!(
            env.orch
                .kv_abort(peer(10), "w1", "default", true, &[allocs[1].lease_id])
                .unwrap(),
            1
        );
        assert_eq!(
            env.mgr.arena(0).unwrap().allocator.lock().free_slots(),
            free_before + 1
        );

        // ProcessDeath of pid 10 frees quarantined slot 0 as well!
        assert_eq!(env.orch.reclaim_dead_pid(10), 1);
        assert_eq!(
            env.mgr.arena(0).unwrap().allocator.lock().free_slots(),
            free_before + 2
        );
        assert_eq!(env.orch.metrics_snapshot().kv_tier2_quarantined_bytes, 0);
    }

    #[test]
    fn v1_parent_chain_and_v2_sentinel_validation() {
        let env = TestEnv::new("chains", KvOrchestratorConfig::default());
        env.orch.kv_hello(peer(11), 1, "w1", "default").unwrap();

        // Commit root block (pos=0, 2 tokens)
        let k0 = sample_v1_key(0, [0u8; 32], vec![10, 20]);
        let m0 = k0.encode_canonical().unwrap();
        let d0 = k0.digest().unwrap();
        let a0 = env
            .orch
            .kv_alloc(peer(11), "w1", 1, "default", 0, 1)
            .unwrap();
        let g0 = write_valid_group_slot(&env.mgr, &a0[0], d0, 0, 1, 2, KvLayout::VllmV1, 0x11);
        let gen0 = env
            .orch
            .kv_commit(peer(11), "w1", 2, "default", 1, d0, 1, &m0, &[g0])
            .unwrap();
        assert_eq!(gen0, 1);

        // Child with wrong position_start (gap: pos=3 instead of 2) -> ParentMismatch
        let k_gap = sample_v1_key(3, d0, vec![30, 40]);
        let m_gap = k_gap.encode_canonical().unwrap();
        let d_gap = k_gap.digest().unwrap();
        let a1 = env
            .orch
            .kv_alloc(peer(11), "w1", 3, "default", 0, 1)
            .unwrap();
        let g_gap =
            write_valid_group_slot(&env.mgr, &a1[0], d_gap, 0, 1, 2, KvLayout::VllmV1, 0x22);
        assert_eq!(
            env.orch
                .kv_commit(peer(11), "w1", 4, "default", 1, d_gap, 1, &m_gap, &[g_gap])
                .unwrap_err(),
            KvError::ParentMismatch
        );

        // Valid child at pos=2 commits cleanly using the retained write lease!
        let k1 = sample_v1_key(2, d0, vec![30, 40]);
        let m1 = k1.encode_canonical().unwrap();
        let d1 = k1.digest().unwrap();
        let g1 = write_valid_group_slot(&env.mgr, &a1[0], d1, 0, 1, 2, KvLayout::VllmV1, 0x33);
        let gen1 = env
            .orch
            .kv_commit(peer(11), "w1", 5, "default", 1, d1, 1, &m1, &[g1])
            .unwrap();
        assert_eq!(gen1, 2);

        // KVLEASE v1 leases both contiguous blocks
        let leased = env
            .orch
            .kv_lease(peer(11), "w1", 6, "default", 1, [0u8; 32], 0, &[d0, d1])
            .unwrap();
        assert_eq!(leased.contiguous_ready_blocks, 2);

        // v2 commit + non-zero sentinel rejection
        let s2 = sample_v2_key("page-001");
        let ms2 = s2.encode_canonical().unwrap();
        let ds2 = s2.digest().unwrap();
        let a2 = env
            .orch
            .kv_alloc(peer(11), "w1", 7, "default", 0, 1)
            .unwrap();
        let gs2 = write_valid_group_slot(
            &env.mgr,
            &a2[0],
            ds2,
            0,
            1,
            1,
            KvLayout::SglangHiCache,
            0x44,
        );
        env.orch
            .kv_commit(peer(11), "w1", 8, "default", 2, ds2, 1, &ms2, &[gs2])
            .unwrap();

        assert_eq!(
            env.orch
                .kv_lease(peer(11), "w1", 9, "default", 2, [1u8; 32], 0, &[ds2])
                .unwrap_err(),
            KvError::InvalidSentinel
        );
        let v2_ok = env
            .orch
            .kv_lease(peer(11), "w1", 10, "default", 2, [0u8; 32], 0, &[ds2])
            .unwrap();
        assert_eq!(v2_ok.contiguous_ready_blocks, 1);
    }

    #[test]
    fn overlapping_same_worker_leases_and_supersede_finalization() {
        let env = TestEnv::new("overlap", KvOrchestratorConfig::default());
        env.orch.kv_hello(peer(12), 1, "w1", "default").unwrap();

        let k0 = sample_v1_key(0, [0u8; 32], vec![1, 2]);
        let m0 = k0.encode_canonical().unwrap();
        let d0 = k0.digest().unwrap();

        let a0 = env
            .orch
            .kv_alloc(peer(12), "w1", 1, "default", 0, 1)
            .unwrap();
        let g0 = write_valid_group_slot(&env.mgr, &a0[0], d0, 0, 1, 2, KvLayout::VllmV1, 0x10);
        env.orch
            .kv_commit(peer(12), "w1", 2, "default", 1, d0, 1, &m0, &[g0])
            .unwrap();

        // Two overlapping read leases by the SAME worker session
        let l1 = env
            .orch
            .kv_lease(peer(12), "w1", 3, "default", 1, [0u8; 32], 0, &[d0])
            .unwrap();
        let l2 = env
            .orch
            .kv_lease(peer(12), "w1", 4, "default", 1, [0u8; 32], 0, &[d0])
            .unwrap();
        let lid1 = l1.blocks[0].groups[0].read_lease_id;
        let lid2 = l2.blocks[0].groups[0].read_lease_id;
        assert_ne!(lid1, lid2);

        // Supersede the manifest with a second commit of the same key
        let a1 = env
            .orch
            .kv_alloc(peer(12), "w1", 5, "default", 0, 1)
            .unwrap();
        let g1 = write_valid_group_slot(&env.mgr, &a1[0], d0, 0, 1, 2, KvLayout::VllmV1, 0x20);
        env.orch
            .kv_commit(peer(12), "w1", 6, "default", 1, d0, 1, &m0, &[g1])
            .unwrap();

        let free_after_supersede = env.mgr.arena(0).unwrap().allocator.lock().free_slots();

        // Releasing lease 1 leaves lease 2 pinning the old slot (not freed yet!)
        assert_eq!(
            env.orch
                .kv_release(peer(12), "w1", "default", &[lid1])
                .unwrap(),
            1
        );
        assert_eq!(
            env.mgr.arena(0).unwrap().allocator.lock().free_slots(),
            free_after_supersede
        );

        // Releasing lease 2 triggers `try_finalize_if_retired` and frees the superseded slot!
        assert_eq!(
            env.orch
                .kv_release(peer(12), "w1", "default", &[lid2])
                .unwrap(),
            1
        );
        assert_eq!(
            env.mgr.arena(0).unwrap().allocator.lock().free_slots(),
            free_after_supersede + 1
        );
    }

    #[test]
    fn atomic_kvhandoff_post_handoff_recover_and_from_session_death_isolation() {
        let env = TestEnv::new("handoff", KvOrchestratorConfig::default());
        env.orch.kv_hello(peer(20), 1, "sched", "default").unwrap();
        env.orch.kv_hello(peer(21), 1, "worker", "default").unwrap();

        let k0 = sample_v1_key(0, [0u8; 32], vec![5, 6]);
        let m0 = k0.encode_canonical().unwrap();
        let d0 = k0.digest().unwrap();
        let allocs = env
            .orch
            .kv_alloc(peer(20), "sched", 1, "default", 0, 2)
            .unwrap();
        let g0 = write_valid_group_slot(&env.mgr, &allocs[0], d0, 0, 2, 2, KvLayout::VllmV1, 0xAA);
        let g1 = write_valid_group_slot(&env.mgr, &allocs[1], d0, 1, 2, 2, KvLayout::VllmV1, 0xBB);
        env.orch
            .kv_commit(peer(20), "sched", 2, "default", 1, d0, 2, &m0, &[g0, g1])
            .unwrap();

        let leased = env
            .orch
            .kv_lease(peer(20), "sched", 3, "default", 1, [0u8; 32], 0, &[d0])
            .unwrap();
        let lid0 = leased.blocks[0].groups[0].read_lease_id;
        let lid1 = leased.blocks[0].groups[1].read_lease_id;

        // Atomic all-or-nothing rejection when one lease ID is invalid
        assert_eq!(
            env.orch
                .kv_handoff(peer(21), "worker", 1, "default", "sched", &[lid0, 999_999])
                .unwrap_err(),
            KvError::HandoffRejected
        );

        // Valid atomic handoff preserves lease_id values
        let handed = env
            .orch
            .kv_handoff(peer(21), "worker", 2, "default", "sched", &[lid0, lid1])
            .unwrap();
        assert_eq!(handed.len(), 2);
        assert_eq!(handed[0].read_lease_id, lid0);
        assert_eq!(handed[1].read_lease_id, lid1);

        // Post-handoff KVRECOVER: origin sees `HandedOff`, worker sees `Active(2)`
        assert_eq!(
            env.orch.kv_recover(peer(20), "sched", 3).unwrap(),
            RecoverReply::HandedOff
        );
        let w_rec = env.orch.kv_recover(peer(21), "worker", 2).unwrap();
        assert!(matches!(w_rec, RecoverReply::Active(ref v) if v.len() == 2));

        // Death of `sched` (pid 20) does NOT affect `worker`'s holds!
        assert_eq!(env.orch.reclaim_dead_pid(20), 0);
        assert_eq!(env.orch.metrics_snapshot().kv_active_leases, 2);

        // Worker can release via `KVRELEASE_OP(worker, 2, quiesced=1)`
        assert_eq!(
            env.orch.kv_release_op(peer(21), "worker", 2, true).unwrap(),
            2
        );
        assert_eq!(env.orch.metrics_snapshot().kv_active_leases, 0);
    }

    #[test]
    fn op_table_1025_eviction_preserves_independent_live_kvrecover() {
        let env = TestEnv::new("evict1025", KvOrchestratorConfig::default());
        env.orch.kv_hello(peer(30), 1, "w1", "default").unwrap();

        // op 1 acquires a live write lease
        let kept = env
            .orch
            .kv_alloc(peer(30), "w1", 1, "default", 0, 1)
            .unwrap();
        assert_eq!(kept.len(), 1);

        // Perform 1,025 subsequent completed alloc + immediate abort cycles to evict op 1 from `terminal_ops`
        for op_id in 2u64..=1026 {
            let a = env
                .orch
                .kv_alloc(peer(30), "w1", op_id, "default", 0, 1)
                .unwrap();
            env.orch
                .kv_abort(peer(30), "w1", "default", true, &[a[0].lease_id])
                .unwrap();
        }

        // Replaying evicted op 1 must fail with OpExpired
        assert_eq!(
            env.orch
                .kv_alloc(peer(30), "w1", 1, "default", 0, 1)
                .unwrap_err(),
            KvError::OpExpired
        );

        // Yet KVRECOVER(w1, 1) STILL returns `Active([kept])` via the independent live-lease index!
        let rec = env.orch.kv_recover(peer(30), "w1", 1).unwrap();
        assert!(
            matches!(rec, RecoverReply::Active(ref v) if v.len() == 1 && v[0].lease_id == kept[0].lease_id)
        );
    }

    #[test]
    fn release_op_before_claim_prevents_late_allocation() {
        let env = TestEnv::new("early_release", KvOrchestratorConfig::default());
        let worker = peer(40);
        env.orch.kv_hello(worker, 1, "w1", "default").unwrap();

        assert_eq!(env.orch.kv_release_op(worker, "w1", 1, true).unwrap(), 0);
        assert_eq!(
            env.orch
                .kv_alloc(worker, "w1", 1, "default", 0, 1)
                .unwrap_err(),
            KvError::OpExpired,
        );
        assert_eq!(
            env.orch.kv_recover(worker, "w1", 1).unwrap(),
            RecoverReply::Expired
        );
        assert_eq!(env.orch.metrics_snapshot().kv_active_leases, 0);
        assert!(env.orch.kv_alloc(worker, "w1", 2, "default", 0, 1).is_ok());
    }

    #[test]
    fn inflight_kvrelease_op_cancel_race_leaves_zero_orphaned_leases() {
        let env = TestEnv::new("race", KvOrchestratorConfig::default());
        env.orch.kv_hello(peer(40), 1, "w1", "default").unwrap();

        let entered = Arc::new(Barrier::new(2));
        let proceed = Arc::new(Barrier::new(2));
        let entered_c = Arc::clone(&entered);
        let proceed_c = Arc::clone(&proceed);
        env.orch
            .set_post_claim_hook(Some(Arc::new(move |_sid, op_id| {
                if op_id == 77 {
                    entered_c.wait();
                    proceed_c.wait();
                }
            })));

        let orch_t = Arc::clone(&env.orch);
        let handle =
            std::thread::spawn(move || orch_t.kv_alloc(peer(40), "w1", 77, "default", 0, 2));

        // Wait until thread 1 has claimed `InFlight(77)`
        entered.wait();

        // Duplicate op 77 with same args -> OpInProgress; altered args -> OpConflict
        assert_eq!(
            env.orch
                .kv_alloc(peer(40), "w1", 77, "default", 0, 2)
                .unwrap_err(),
            KvError::OpInProgress
        );
        assert_eq!(
            env.orch
                .kv_alloc(peer(40), "w1", 77, "default", 0, 1)
                .unwrap_err(),
            KvError::OpConflict
        );
        assert_eq!(
            env.orch.kv_recover(peer(40), "w1", 77).unwrap(),
            RecoverReply::InProgress
        );

        // Concurrent `KVRELEASE_OP(w1, 77, quiesced=1)` sets `cancel_requested = Some(1)` and returns retryable OpInProgress
        assert_eq!(
            env.orch
                .kv_release_op(peer(40), "w1", 77, true)
                .unwrap_err(),
            KvError::OpInProgress
        );

        // Release thread 1 -> handler aborts its newly created leases and records CancelledByReleaseOp
        proceed.wait();
        assert_eq!(handle.join().unwrap().unwrap_err(), KvError::OpExpired);

        // Retry of `KVRELEASE_OP` now converges cleanly with `:0` and zero leaked slots/leases!
        assert_eq!(env.orch.kv_release_op(peer(40), "w1", 77, true).unwrap(), 0);
        assert_eq!(
            env.orch.kv_recover(peer(40), "w1", 77).unwrap(),
            RecoverReply::Expired
        );
        assert_eq!(env.orch.metrics_snapshot().kv_active_leases, 0);
    }

    #[test]
    fn metadata_cap_rejection_and_ttl_quarantine_sweep() {
        let baseline = TestEnv::new("metacap-baseline", KvOrchestratorConfig::default());
        baseline
            .orch
            .kv_hello(peer(50), 1, "w1", "default")
            .unwrap();
        let registration_bytes = baseline.orch.metrics.metadata_bytes.load();
        let tiny_cfg = KvOrchestratorConfig {
            metadata_max_bytes: registration_bytes,
            lease_ttl_ms: 500,
            ..KvOrchestratorConfig::default()
        };
        let env = TestEnv::new("metacap", tiny_cfg);
        env.orch.kv_hello(peer(50), 1, "w1", "default").unwrap();

        let alloc = env
            .orch
            .kv_alloc(peer(50), "w1", 1, "default", 0, 1)
            .unwrap();
        let k0 = sample_v1_key(0, [0u8; 32], vec![1, 2]);
        let m0 = k0.encode_canonical().unwrap();
        let d0 = k0.digest().unwrap();
        let g0 = write_valid_group_slot(&env.mgr, &alloc[0], d0, 0, 1, 2, KvLayout::VllmV1, 0x55);

        assert_eq!(
            env.orch
                .kv_commit(peer(50), "w1", 2, "default", 1, d0, 1, &m0, &[g0])
                .unwrap_err(),
            KvError::MetadataExhausted
        );
        assert_eq!(env.orch.metrics_snapshot().kv_metadata_admission_drops, 1);

        // Advance clock past 500ms TTL and run maintenance sweep -> lease quarantined!
        env.orch.advance_clock_ms_for_test(600);
        assert_eq!(env.orch.sweep_expired_leases(), 1);
        assert!(env.orch.metrics_snapshot().kv_tier2_quarantined_bytes > 0);
        assert_eq!(
            env.orch.kv_recover(peer(50), "w1", 1).unwrap(),
            RecoverReply::Expired
        );
    }

    #[test]
    fn disabled_mode_reports_disabled_and_rejects_mutating_ops() {
        let orch = KvCacheOrchestrator::new_disabled(KvOrchestratorConfig::default());
        let hello = orch.kv_hello(peer(60), 1, "w1", "default").unwrap();
        assert_eq!(hello.kv_mode, "disabled");
        assert!(hello.arenas.is_empty());
        assert_eq!(
            orch.kv_alloc(peer(60), "w1", 1, "default", 0, 1)
                .unwrap_err(),
            KvError::Disabled
        );
    }

    #[test]
    fn cross_pid_session_spoofing_and_session_limit_enforced() {
        let cfg = KvOrchestratorConfig {
            max_sessions: 1,
            ..KvOrchestratorConfig::default()
        };
        let env = TestEnv::new("auth", cfg);
        env.orch.kv_hello(peer(70), 1, "w1", "default").unwrap();

        // Different PID attempting to spoof session "w1" -> AuthRequired
        assert_eq!(
            env.orch.kv_hello(peer(71), 1, "w1", "default").unwrap_err(),
            KvError::AuthRequired
        );
        assert_eq!(
            env.orch
                .kv_alloc(peer(71), "w1", 1, "default", 0, 1)
                .unwrap_err(),
            KvError::AuthRequired
        );

        // Second distinct session exceeds max_sessions=1
        assert_eq!(
            env.orch.kv_hello(peer(71), 1, "w2", "default").unwrap_err(),
            KvError::SessionLimitExceeded
        );
    }

    #[test]
    fn completed_op_replay_revalidates_live_holds_and_window_w128() {
        let env = TestEnv::new("replay", KvOrchestratorConfig::default());
        env.orch.kv_hello(peer(80), 1, "w1", "default").unwrap();

        // Replay of live Completed KVALLOC succeeds with identical lease_id
        let first = env
            .orch
            .kv_alloc(peer(80), "w1", 200, "default", 0, 1)
            .unwrap();
        let replay = env
            .orch
            .kv_alloc(peer(80), "w1", 200, "default", 0, 1)
            .unwrap();
        assert_eq!(first[0].lease_id, replay[0].lease_id);

        // Out-of-window op_id (200 - 129 = 71) -> OpExpired; op_id == 0 -> InvalidOpId
        assert_eq!(
            env.orch
                .kv_alloc(peer(80), "w1", 0, "default", 0, 1)
                .unwrap_err(),
            KvError::InvalidOpId
        );
        assert_eq!(
            env.orch
                .kv_alloc(peer(80), "w1", 71, "default", 0, 1)
                .unwrap_err(),
            KvError::OpExpired
        );

        // Once the lease is aborted, replaying Completed op 200 fails live-hold revalidation -> OpExpired
        env.orch
            .kv_abort(peer(80), "w1", "default", true, &[first[0].lease_id])
            .unwrap();
        assert_eq!(
            env.orch
                .kv_alloc(peer(80), "w1", 200, "default", 0, 1)
                .unwrap_err(),
            KvError::OpExpired
        );
    }

    #[test]
    fn replay_reconstructs_large_live_read_replies_and_checks_holder_operation() {
        let env = TestEnv::new("replay_live", KvOrchestratorConfig::default());
        let first = peer(80);
        let second = peer(81);
        let orch = &env.orch;
        orch.kv_hello(first, 1, "first", "default").unwrap();
        orch.kv_hello(second, 1, "second", "default").unwrap();
        let alloc = orch.kv_alloc(first, "first", 1, "default", 0, 1).unwrap();
        let key = sample_v2_key("replay");
        let digest = key.digest().unwrap();
        let meta = key.encode_canonical().unwrap();
        let group = write_valid_group_slot(
            &env.mgr,
            &alloc[0],
            digest,
            0,
            1,
            1,
            KvLayout::SglangHiCache,
            7,
        );
        let generation = orch
            .kv_commit(first, "first", 2, "default", 2, digest, 1, &meta, &[group])
            .unwrap();
        let keys = vec![digest; MAX_KV_BATCH_ITEMS];
        let acquire = |op| orch.kv_lease(first, "first", op, "default", 2, [0; 32], 0, &keys);
        let original = acquire(3).unwrap();
        // The former reply cache would have discarded this operation's payload.
        for op in 4..40 {
            assert_eq!(acquire(op).unwrap().contiguous_ready_blocks, keys.len());
        }
        let replay = acquire(3).unwrap();
        assert_eq!(
            replay.contiguous_ready_blocks,
            original.contiguous_ready_blocks
        );
        for (a, b) in original.blocks.iter().zip(&replay.blocks) {
            assert_eq!(a.logical_idx, b.logical_idx);
            assert_eq!(a.manifest_gen, b.manifest_gen);
            assert_eq!(a.groups, b.groups);
            assert!(b.lease_ttl_ms <= a.lease_ttl_ms);
        }
        assert_eq!(
            orch.kv_recover(first, "first", 2),
            Ok(RecoverReply::Committed(generation))
        );

        let reversed = [
            original.blocks[1].groups[0].read_lease_id,
            original.blocks[0].groups[0].read_lease_id,
        ];
        let transfer = |op| orch.kv_handoff(second, "second", op, "default", "first", &reversed);
        transfer(1).unwrap();
        let replayed_ids: Vec<_> = transfer(1)
            .unwrap()
            .iter()
            .map(|item| item.read_lease_id)
            .collect();
        assert_eq!(replayed_ids, reversed);
        orch.kv_handoff(first, "first", 40, "default", "second", &reversed)
            .unwrap();
        assert_eq!(acquire(3), Err(KvError::OpExpired));
        transfer(2).unwrap();
        assert_eq!(transfer(1), Err(KvError::OpExpired));
    }

    #[test]
    fn pinned_commit_validation_allows_other_operations_and_cancellation() {
        use std::sync::mpsc::sync_channel;
        use std::time::Duration;

        let env = TestEnv::new("cancel_commit", KvOrchestratorConfig::default());
        let orch = &env.orch;
        let first = peer(81);
        let second = peer(82);
        orch.kv_hello(first, 1, "first", "default").unwrap();
        orch.kv_hello(second, 1, "second", "default").unwrap();
        let alloc = orch.kv_alloc(first, "first", 1, "default", 0, 1).unwrap();
        let key = sample_v1_key(0, [0; 32], vec![7, 8]);
        let digest = key.digest().unwrap();
        let meta = key.encode_canonical().unwrap();
        let group =
            write_valid_group_slot(&env.mgr, &alloc[0], digest, 0, 1, 2, KvLayout::VllmV1, 7);
        let (pinned, count) = sync_channel(1);
        let (resume, resumed) = sync_channel(1);
        let resumed = Mutex::new(resumed);
        *orch.pinned_validation_hook.lock() = Some(Arc::new(move |sid, op| {
            if sid == "first" && op == 2 {
                pinned.send(()).unwrap();
                resumed.lock().recv_timeout(Duration::from_secs(5)).unwrap();
            }
        }));
        let groups = [group];
        let commit = || orch.kv_commit(first, "first", 2, "default", 1, digest, 1, &meta, &groups);
        std::thread::scope(|scope| {
            let worker = scope.spawn(commit);
            count.recv_timeout(Duration::from_secs(5)).unwrap();
            let other = orch.kv_alloc(second, "second", 1, "default", 0, 1);
            let abort = orch.kv_abort(first, "first", "default", true, &[alloc[0].lease_id]);
            let cancel = orch.kv_release_op(first, "first", 2, true);
            resume.send(()).unwrap();
            assert!(other.is_ok());
            assert_eq!(abort, Err(KvError::OpInProgress));
            assert_eq!(cancel, Err(KvError::OpInProgress));
            assert_eq!(worker.join().unwrap(), Err(KvError::OpExpired));
        });
        assert_eq!(commit(), Err(KvError::OpExpired));
        assert_eq!(
            orch.kv_recover(first, "first", 2),
            Ok(RecoverReply::Expired)
        );
        assert!(matches!(
            orch.kv_recover(first, "first", 1),
            Ok(RecoverReply::Active(_))
        ));
        assert_eq!(orch.metrics_snapshot().kv_tier2_blocks, 0);
        assert_eq!(
            orch.kv_abort(first, "first", "default", true, &[alloc[0].lease_id]),
            Ok(1)
        );
    }

    #[test]
    fn concurrent_commits_number_manifests_in_publication_order() {
        use std::sync::mpsc::sync_channel;
        use std::time::Duration;

        let env = TestEnv::new("publication_order", KvOrchestratorConfig::default());
        let orch = &env.orch;
        let worker = peer(81);
        orch.kv_hello(worker, 1, "worker", "default").unwrap();
        let slots = orch.kv_alloc(worker, "worker", 1, "default", 0, 2).unwrap();
        let key = sample_v1_key(0, [0; 32], vec![7, 8]);
        let digest = key.digest().unwrap();
        let meta = key.encode_canonical().unwrap();
        let slow =
            write_valid_group_slot(&env.mgr, &slots[0], digest, 0, 1, 2, KvLayout::VllmV1, 7);
        let fast =
            write_valid_group_slot(&env.mgr, &slots[1], digest, 0, 1, 2, KvLayout::VllmV1, 8);
        let (pinned, count) = sync_channel(1);
        let (resume, resumed) = sync_channel(1);
        let resumed = Mutex::new(resumed);
        *orch.pinned_validation_hook.lock() = Some(Arc::new(move |_, op| {
            if op == 2 {
                pinned.send(()).unwrap();
                resumed.lock().recv_timeout(Duration::from_secs(5)).unwrap();
            }
        }));
        let (first, second) = std::thread::scope(|scope| {
            let pending = scope.spawn(|| {
                orch.kv_commit(worker, "worker", 2, "default", 1, digest, 1, &meta, &[slow])
            });
            count.recv_timeout(Duration::from_secs(5)).unwrap();
            let first =
                orch.kv_commit(worker, "worker", 3, "default", 1, digest, 1, &meta, &[fast]);
            resume.send(()).unwrap();
            (first.unwrap(), pending.join().unwrap().unwrap())
        });
        assert!(first < second);
        let lease = orch
            .kv_lease(worker, "worker", 4, "default", 1, [0; 32], 0, &[digest])
            .unwrap();
        assert_eq!(lease.blocks[0].manifest_gen, second);
    }

    #[test]
    fn child_commit_rejects_parent_pruned_during_payload_validation() {
        use std::sync::mpsc::sync_channel;

        let env = TestEnv::new("pruned_parent", KvOrchestratorConfig::default());
        let orch = &env.orch;
        let worker = peer(82);
        orch.kv_hello(worker, 1, "worker", "default").unwrap();
        let initial_metadata_bytes = orch.metrics.metadata_bytes.load();
        let slots = orch.kv_alloc(worker, "worker", 1, "default", 0, 2).unwrap();
        let parent = sample_v1_key(0, [0; 32], vec![1, 2]);
        let parent_digest = parent.digest().unwrap();
        let parent_group = write_valid_group_slot(
            &env.mgr,
            &slots[0],
            parent_digest,
            0,
            1,
            2,
            KvLayout::VllmV1,
            1,
        );
        orch.kv_commit(
            worker,
            "worker",
            2,
            "default",
            1,
            parent_digest,
            1,
            &parent.encode_canonical().unwrap(),
            &[parent_group],
        )
        .unwrap();

        let child = sample_v1_key(2, parent_digest, vec![3, 4]);
        let child_digest = child.digest().unwrap();
        let child_meta = child.encode_canonical().unwrap();
        let child_group = write_valid_group_slot(
            &env.mgr,
            &slots[1],
            child_digest,
            0,
            1,
            2,
            KvLayout::VllmV1,
            2,
        );
        let (pinned, validation_started) = sync_channel(1);
        let (resume, resume_rx) = sync_channel(1);
        let resume_rx = Mutex::new(resume_rx);
        *orch.pinned_validation_hook.lock() = Some(Arc::new(move |_, op| {
            if op == 3 {
                pinned.send(()).unwrap();
                resume_rx
                    .lock()
                    .recv_timeout(Duration::from_secs(5))
                    .unwrap();
            }
        }));
        std::thread::scope(|scope| {
            let pending = scope.spawn(|| {
                orch.kv_commit(
                    worker,
                    "worker",
                    3,
                    "default",
                    1,
                    child_digest,
                    1,
                    &child_meta,
                    &[child_group],
                )
            });
            validation_started
                .recv_timeout(Duration::from_secs(5))
                .unwrap();
            assert_eq!(orch.evict_ram_for_kvalloc(KvSlabClass::Kv64KB, 1), 1);
            orch.sweep_metadata();
            assert_eq!(orch.radix_index.topology_node_count(), 0);
            resume.send(()).unwrap();
            assert_eq!(pending.join().unwrap(), Err(KvError::ParentMismatch));
        });
        assert_eq!(orch.metrics.metadata_bytes.load(), initial_metadata_bytes);
        assert_eq!(orch.class_rings[0].lock().len(), 0);
        assert_eq!(
            orch.kv_abort(worker, "worker", "default", true, &[slots[1].lease_id]),
            Ok(1)
        );
    }

    #[test]
    fn repeated_replacement_below_watermark_keeps_clock_ring_bounded() {
        let env = TestEnv::new("bounded_clock_ring", KvOrchestratorConfig::default());
        let orch = &env.orch;
        let worker = peer(83);
        orch.kv_hello(worker, 1, "worker", "default").unwrap();
        let key = sample_v1_key(0, [0; 32], vec![1, 2]);
        let digest = key.digest().unwrap();
        let meta = key.encode_canonical().unwrap();

        for id in (1..200).step_by(2) {
            let slots = orch
                .kv_alloc(worker, "worker", id, "default", 0, 1)
                .unwrap();
            let group =
                write_valid_group_slot(&env.mgr, &slots[0], digest, 0, 1, 2, KvLayout::VllmV1, 1);
            orch.kv_commit(
                worker,
                "worker",
                id + 1,
                "default",
                1,
                digest,
                1,
                &meta,
                &[group],
            )
            .unwrap();
            assert_eq!(orch.class_rings[0].lock().len(), 1);
        }
    }

    #[test]
    fn kvcommit_recover_returns_committed_manifest_gen() {
        let env = TestEnv::new("rec_commit", KvOrchestratorConfig::default());
        env.orch.kv_hello(peer(81), 1, "w1", "default").unwrap();

        let alloc = env
            .orch
            .kv_alloc(peer(81), "w1", 1, "default", 0, 1)
            .unwrap();
        let k0 = sample_v1_key(0, [0u8; 32], vec![7, 8]);
        let m0 = k0.encode_canonical().unwrap();
        let d0 = k0.digest().unwrap();
        let g0 = write_valid_group_slot(&env.mgr, &alloc[0], d0, 0, 1, 2, KvLayout::VllmV1, 0x77);
        let mgen = env
            .orch
            .kv_commit(peer(81), "w1", 2, "default", 1, d0, 1, &m0, &[g0])
            .unwrap();

        assert_eq!(
            env.orch.kv_recover(peer(81), "w1", 2).unwrap(),
            RecoverReply::Committed(mgen)
        );
        // Idempotent KVCOMMIT replay returns same manifest_gen
        assert_eq!(
            env.orch
                .kv_commit(peer(81), "w1", 2, "default", 1, d0, 1, &m0, &[g0])
                .unwrap(),
            mgen
        );
    }

    #[test]
    fn cutover_during_pinned_commit_preserves_receipts_holds_and_new_radix_scope() {
        use std::sync::mpsc::sync_channel;

        let env = TestEnv::new("namespace-fence", KvOrchestratorConfig::default());
        let orch = &env.orch;
        let worker = peer(41);
        let consumer = peer(42);
        let hello = orch.kv_hello(worker, 1, "writer", "default").unwrap();
        orch.kv_hello(consumer, 1, "reader", "default").unwrap();

        let key = sample_v1_key(0, [0; 32], vec![1, 2]);
        let digest = key.digest().unwrap();
        let meta = key.encode_canonical().unwrap();
        let slots = orch.kv_alloc(worker, "writer", 1, "default", 0, 2).unwrap();
        let old =
            write_valid_group_slot(&env.mgr, &slots[0], digest, 0, 1, 2, KvLayout::VllmV1, 11);
        let receipt = orch
            .kv_commit(worker, "writer", 2, "default", 1, digest, 1, &meta, &[old])
            .unwrap();
        let lease = || {
            orch.kv_lease(worker, "writer", 3, "default", 1, [0; 32], 0, &[digest])
                .unwrap()
        };
        let held = lease();
        let hold = &held.blocks[0].groups[0];
        let snapshot = orch.kv_namespace_info("default").unwrap();
        assert_eq!(snapshot.boot_epoch_id, hello.boot_epoch_id);
        assert_eq!(snapshot.manifest_count, 1);
        assert_eq!(snapshot.logical_payload_bytes, u64::from(old.payload_bytes));

        let child = sample_v1_key(2, digest, vec![3, 4]);
        let child_id = child.digest().unwrap();
        let child_meta = child.encode_canonical().unwrap();
        let pending =
            write_valid_group_slot(&env.mgr, &slots[1], child_id, 0, 1, 2, KvLayout::VllmV1, 12);
        let (pinned, reach_validation) = sync_channel(1);
        let (resume, resume_rx) = sync_channel(1);
        let resume_rx = Mutex::new(resume_rx);
        *orch.pinned_validation_hook.lock() = Some(Arc::new(move |_, op| {
            if op == 4 {
                pinned.send(()).unwrap();
                resume_rx
                    .lock()
                    .recv_timeout(Duration::from_secs(5))
                    .unwrap();
            }
        }));

        std::thread::scope(|scope| {
            let publishing = scope.spawn(|| {
                orch.kv_commit(
                    worker,
                    "writer",
                    4,
                    "default",
                    1,
                    child_id,
                    1,
                    &child_meta,
                    &[pending],
                )
            });
            reach_validation
                .recv_timeout(Duration::from_secs(5))
                .unwrap();
            let cutoff = orch
                .kv_namespace_invalidate(worker, "default", &snapshot.boot_token, 1, "cutoff")
                .unwrap();
            assert_eq!((cutoff.previous_generation, cutoff.new_generation), (1, 2));
            assert_eq!(
                orch.kv_status("default", &[digest]).unwrap(),
                vec![crate::KvBlockTierStatus::Miss]
            );
            assert_eq!(orch.kv_namespace_info("default").unwrap().manifest_count, 0);
            assert_eq!(
                orch.radix_lookup_ready_prefix(
                    "default",
                    compute_v1_radix_scope_key(&key),
                    1,
                    &[1, 2],
                    2
                )
                .matched_tokens,
                0
            );
            assert_eq!(
                lease().blocks[0].groups[0].read_lease_id,
                hold.read_lease_id
            );
            let still_held = unsafe {
                // SAFETY: The read lease is active and has never been released.
                env.mgr
                    .verify_slot_kvb1(hold.arena_id, hold.slot_idx, hold.generation)
            }
            .unwrap();
            assert_eq!(still_held.crc32, old.crc32);
            assert_eq!(
                orch.kv_recover(worker, "writer", 2).unwrap(),
                RecoverReply::Committed(receipt)
            );
            resume.send(()).unwrap();
            assert_eq!(publishing.join().unwrap(), Err(KvError::NamespaceChanged));
        });

        let fresh = orch.kv_alloc(worker, "writer", 5, "default", 0, 1).unwrap();
        assert_eq!(
            orch.kv_commit(
                worker,
                "writer",
                6,
                "default",
                1,
                child_id,
                1,
                &child_meta,
                &[write_valid_group_slot(
                    &env.mgr,
                    &fresh[0],
                    child_id,
                    0,
                    1,
                    2,
                    KvLayout::VllmV1,
                    13
                )]
            ),
            Err(KvError::ParentMismatch)
        );
        let mixed = [
            write_valid_group_slot(&env.mgr, &slots[1], digest, 0, 2, 2, KvLayout::VllmV1, 14),
            write_valid_group_slot(&env.mgr, &fresh[0], digest, 1, 2, 2, KvLayout::VllmV1, 15),
        ];
        assert_eq!(
            orch.kv_commit(worker, "writer", 7, "default", 1, digest, 2, &meta, &mixed),
            Err(KvError::NamespaceChanged)
        );
        assert_eq!(
            orch.kv_abort(worker, "writer", "default", true, &[slots[1].lease_id]),
            Ok(1)
        );

        orch.kv_handoff(
            consumer,
            "reader",
            1,
            "default",
            "writer",
            &[hold.read_lease_id],
        )
        .unwrap();
        orch.advance_clock_ms_for_test(orch.cfg.lease_ttl_ms + 1);
        assert_eq!(orch.sweep_expired_leases(), 2);
        // Quarantine cannot recycle the handed-off slot. Verified holder death can.
        assert!(
            env.mgr
                .arena(0)
                .unwrap()
                .allocator
                .lock()
                .slot(hold.slot_idx)
                .unwrap()
                .allocation_state
                != kachedb_shm::SlotAllocationState::Free
        );
        assert_eq!(orch.reclaim_dead_session("reader"), 1);
        assert_eq!(
            env.mgr
                .arena(0)
                .unwrap()
                .allocator
                .lock()
                .slot(hold.slot_idx)
                .unwrap()
                .allocation_state,
            kachedb_shm::SlotAllocationState::Free
        );
        assert_eq!(
            orch.kv_abort(worker, "writer", "default", true, &[fresh[0].lease_id]),
            Ok(1)
        );
    }

    #[test]
    fn namespace_retirement_spreads_radix_work_and_preserves_foreign_entries() {
        let env = TestEnv::new("namespace-budget", KvOrchestratorConfig::default());
        let orch = &env.orch;
        let worker = peer(53);
        let other = peer(54);
        orch.kv_hello(worker, 1, "target", "default").unwrap();
        orch.kv_hello(other, 1, "foreign", "foreign").unwrap();
        // Drive retirement ticks explicitly to inspect the queue mid-pass.
        orch.shutdown(Duration::from_secs(1));

        let mut foreign = sample_v2_key("foreign");
        foreign.namespace = "foreign".into();
        let foreign_digest = foreign.digest().unwrap();
        let slot = orch.kv_alloc(other, "foreign", 1, "foreign", 0, 1).unwrap();
        let foreign_group = write_valid_group_slot(
            &env.mgr,
            &slot[0],
            foreign_digest,
            0,
            1,
            1,
            KvLayout::SglangHiCache,
            1,
        );
        orch.kv_commit(
            other,
            "foreign",
            2,
            "foreign",
            2,
            foreign_digest,
            1,
            &foreign.encode_canonical().unwrap(),
            &[foreign_group],
        )
        .unwrap();

        let mut parent = [0; 32];
        for pos in 0..24 {
            let key = sample_v1_key(2 * pos, parent, vec![1, 2]);
            parent = key.digest().unwrap();
            let slots = orch
                .kv_alloc(worker, "target", pos * 2 + 1, "default", 0, 1)
                .unwrap();
            let spec =
                write_valid_group_slot(&env.mgr, &slots[0], parent, 0, 1, 2, KvLayout::VllmV1, 1);
            orch.kv_commit(
                worker,
                "target",
                pos * 2 + 2,
                "default",
                1,
                parent,
                1,
                &key.encode_canonical().unwrap(),
                &[spec],
            )
            .unwrap();
        }
        let before = orch.kv_namespace_info("default").unwrap();
        assert_eq!(before.manifest_count, 24);
        orch.kv_namespace_invalidate(worker, "default", &before.boot_token, 1, "first-cutoff")
            .unwrap();
        orch.advance_clock_ms_for_test(100);
        assert_eq!(orch.metrics.namespace_retirement_pending.load(), 24);
        assert!(orch.info_kvcache_section().lines().any(|line| {
            line.strip_prefix("kv_namespace_retirement_oldest_ms:")
                .and_then(|age| age.parse::<u64>().ok())
                .is_some_and(|age| age >= 100)
        }));
        assert!(orch.run_maintenance_tick());
        assert!((1..24).contains(&orch.metrics.namespace_retirement_pending.load()));

        let root = sample_v1_key(0, [0; 32], vec![1, 2]);
        let digest = root.digest().unwrap();
        let slot = orch
            .kv_alloc(worker, "target", 49, "default", 0, 1)
            .unwrap();
        let spec = write_valid_group_slot(&env.mgr, &slot[0], digest, 0, 1, 2, KvLayout::VllmV1, 2);
        orch.kv_commit(
            worker,
            "target",
            50,
            "default",
            1,
            digest,
            1,
            &root.encode_canonical().unwrap(),
            &[spec],
        )
        .unwrap();
        orch.kv_namespace_invalidate(worker, "default", &before.boot_token, 2, "second-cutoff")
            .unwrap();
        for _ in 0..4 {
            if !orch.run_maintenance_tick() {
                break;
            }
        }
        assert_eq!(orch.metrics.namespace_retirement_pending.load(), 0);
        assert!(
            orch.info_kvcache_section()
                .contains("kv_namespace_retirement_oldest_ms:0\r\n")
        );
        assert_eq!(orch.radix_index.topology_node_count(), 0);
        assert_eq!(orch.kv_namespace_info("foreign").unwrap().manifest_count, 1);
        assert_eq!(
            orch.kv_status("foreign", &[foreign_digest]).unwrap(),
            [crate::KvBlockTierStatus::Ram]
        );
        assert_eq!(orch.metrics_snapshot().kv_tier2_blocks, 1);
        assert!(!orch.run_maintenance_tick());
    }

    #[test]
    fn namespace_rewarm_near_metadata_cap_prioritizes_retired_manifests() {
        let writer = peer(73);
        let commit_page = |env: &TestEnv, session, key: &SglangOpaqueKey, alloc_op| {
            let orch = &env.orch;
            let digest = key.digest().unwrap();
            let namespace = key.namespace.as_str();
            let slots = orch
                .kv_alloc(writer, session, alloc_op, namespace, 0, 1)
                .unwrap();
            let group = write_valid_group_slot(
                &env.mgr,
                &slots[0],
                digest,
                0,
                1,
                1,
                KvLayout::SglangHiCache,
                1,
            );
            let result = orch.kv_commit(
                writer,
                session,
                alloc_op + 1,
                namespace,
                2,
                digest,
                1,
                &key.encode_canonical().unwrap(),
                &[group],
            );
            if result.is_err() {
                assert_eq!(
                    orch.kv_abort(writer, session, namespace, true, &[slots[0].lease_id]),
                    Ok(1)
                );
            }
            result
        };

        let pages: Vec<_> = (0..8)
            .map(|i| sample_v2_key(&format!("page-{i}")))
            .collect();
        let mut foreign = sample_v2_key("foreign");
        foreign.namespace = "foreign".into();
        let seed = |env: &TestEnv| {
            // The test controls retirement. Admission can still run a synchronous pass.
            env.orch.shutdown(Duration::from_secs(1));
            env.orch.kv_hello(writer, 1, "target", "default").unwrap();
            env.orch.kv_hello(writer, 1, "foreign", "foreign").unwrap();
            commit_page(env, "foreign", &foreign, 1).unwrap();
            for (i, page) in (1..).step_by(2).zip(&pages) {
                commit_page(env, "target", page, i).unwrap();
            }
        };
        let invalidate = |env: &TestEnv| {
            let info = env.orch.kv_namespace_info("default").unwrap();
            env.orch
                .kv_namespace_invalidate(writer, "default", &info.boot_token, 1, "rewarm")
                .unwrap();
        };

        let calibration = TestEnv::new("rewarm-calibration", KvOrchestratorConfig::default());
        seed(&calibration);
        invalidate(&calibration);
        // Allow the generation change itself. The first replacement must free old metadata.
        let cap = calibration.orch.metrics_snapshot().kv_metadata_bytes;
        drop(calibration);

        for (tag, pause, pin) in [
            ("rewarm-priority", false, false),
            ("rewarm-paused", true, false),
            ("rewarm-pinned", false, true),
        ] {
            let env = TestEnv::new(
                tag,
                KvOrchestratorConfig {
                    metadata_max_bytes: cap,
                    ..KvOrchestratorConfig::default()
                },
            );
            let orch = &env.orch;
            seed(&env);
            let old_leases = if pin {
                let digests: Vec<_> = pages.iter().map(|key| key.digest().unwrap()).collect();
                let leased = orch
                    .kv_lease(writer, "target", 31, "default", 2, [0; 32], 0, &digests)
                    .unwrap();
                assert_eq!(leased.blocks.len(), pages.len());
                leased
                    .blocks
                    .iter()
                    .map(|block| block.groups[0].read_lease_id)
                    .collect::<Vec<_>>()
            } else {
                vec![]
            };
            invalidate(&env);
            assert_eq!(orch.metrics_snapshot().kv_metadata_bytes, cap, "{tag}");
            assert_eq!(
                orch.metrics.namespace_retirement_pending.load(),
                pages.len() as u64
            );

            let paused = pause.then(|| orch.namespaces.pause_retirement_for_test());
            let first = commit_page(&env, "target", &pages[0], 33);
            drop(paused);
            let drops = u64::from(pause || pin);
            assert_eq!(
                orch.metrics_snapshot().kv_metadata_admission_drops,
                drops,
                "{tag}"
            );
            if pause || pin {
                assert_eq!(first, Err(KvError::MetadataExhausted), "{tag}");
                if pause {
                    // Ordinary GC could not make room. One retirement pass restores capacity.
                    assert_eq!(
                        orch.metrics.namespace_retirement_pending.load(),
                        pages.len() as u64
                    );
                    assert!(!orch.run_maintenance_tick());
                } else {
                    assert_eq!(orch.metrics.namespace_retirement_pending.load(), 0);
                    assert_eq!(
                        orch.kv_release(writer, "target", "default", &old_leases),
                        Ok(pages.len())
                    );
                }
                commit_page(&env, "target", &pages[0], 35).unwrap();
            } else {
                first.unwrap();
            }

            assert_eq!(orch.metrics.namespace_retirement_pending.load(), 0);
            let stats = orch.metrics_snapshot();
            assert_eq!(stats.kv_metadata_admission_drops, drops);
            assert!(stats.kv_metadata_bytes <= cap);
            assert_eq!(stats.kv_evictions_ram_total, 0);
            for (namespace, key) in [("default", &pages[0]), ("foreign", &foreign)] {
                assert_eq!(
                    orch.kv_status(namespace, &[key.digest().unwrap()]).unwrap(),
                    [crate::KvBlockTierStatus::Ram]
                );
            }
        }
    }

    #[test]
    fn namespace_generation_exhaustion_preserves_current_state() {
        let env = TestEnv::new("namespace-overflow", KvOrchestratorConfig::default());
        let orch = &env.orch;
        let worker = peer(21);
        orch.kv_hello(worker, 1, "worker", "default").unwrap();
        let state = orch.namespaces.get("default").unwrap();
        state.set_empty_generation_for_test(u64::MAX);
        let before = orch.kv_namespace_info("default").unwrap();
        let bytes = orch.metrics_snapshot().kv_metadata_bytes;

        let err = orch
            .kv_namespace_invalidate(worker, "default", &before.boot_token, u64::MAX, "overflow")
            .unwrap_err();
        assert_eq!(err, KvError::NamespaceGenerationExhausted);
        assert_eq!(err.code(), "kv_namespace_generation_exhausted");
        let after = orch.kv_namespace_info("default").unwrap();
        assert_eq!(after.generation, u64::MAX);
        assert_eq!(state.generation(), u64::MAX);
        assert_eq!(after.boot_token, before.boot_token);
        assert_eq!(orch.metrics_snapshot().kv_metadata_bytes, bytes);
        assert_eq!(orch.metrics.namespace_invalidations.load(), 0);
        assert_eq!(orch.metrics.namespace_retirement_wakes.load(), 0);
    }

    #[test]
    fn namespace_cas_cap_and_nonce_are_boot_local() {
        let cfg = KvOrchestratorConfig {
            max_namespaces: 1,
            max_sessions: 2,
            ..KvOrchestratorConfig::default()
        };
        let env = TestEnv::new("namespace-cas", cfg.clone());
        let orch = &env.orch;
        let p = peer(21);
        assert!(matches!(
            orch.kv_namespace_info("missing"),
            Err(KvError::NamespaceNotFound)
        ));
        orch.kv_hello(p, 1, "first", "retained").unwrap();
        assert!(matches!(
            orch.kv_hello(p, 1, "second", "excess"),
            Err(KvError::NamespaceLimitExceeded)
        ));
        orch.kv_hello(p, 1, "second", "retained").unwrap();
        assert!(matches!(
            orch.kv_hello(p, 1, "third", "other"),
            Err(KvError::SessionLimitExceeded)
        ));
        let info = orch.kv_namespace_info("retained").unwrap();
        let race = Barrier::new(2);
        let counts = std::thread::scope(|scope| {
            let invalidate = |id| {
                race.wait();
                orch.kv_namespace_invalidate(p, "retained", &info.boot_token, 1, id)
            };
            let first = scope.spawn(move || invalidate("first"));
            let second = scope.spawn(move || invalidate("second"));
            [first.join().unwrap(), second.join().unwrap()]
        });
        assert_eq!(counts.iter().filter(|r| r.is_ok()).count(), 1);
        assert_eq!(
            counts
                .iter()
                .filter(|r| matches!(r, Err(KvError::NamespaceConflict)))
                .count(),
            1
        );
        assert_eq!(orch.kv_namespace_info("retained").unwrap().generation, 2);
        assert!(
            orch.info_kvcache_section()
                .contains("kv_namespaces_registered:1\r\n")
        );

        // Both coordinators receive the exact same arena epoch, reproducing a
        // wall-clock collision without depending on process restart timing.
        let replacement = KvCacheOrchestrator::new(Arc::clone(&env.mgr), cfg);
        replacement.kv_hello(p, 1, "first", "retained").unwrap();
        let changed = replacement.kv_namespace_info("retained").unwrap();
        assert_eq!(changed.boot_epoch_id, info.boot_epoch_id);
        assert_eq!(changed.generation, 1);
        assert_ne!(changed.boot_token, info.boot_token);
        assert!(matches!(
            replacement.kv_namespace_invalidate(p, "retained", &info.boot_token, 1, "first"),
            Err(KvError::NamespaceConflict)
        ));
    }

    #[test]
    fn kvcommit_rejects_a_write_lease_that_expires_during_validation() {
        let cfg = KvOrchestratorConfig {
            lease_ttl_ms: 10_000,
            ..KvOrchestratorConfig::default()
        };
        let env = TestEnv::new("commit_expired", cfg);
        let worker = peer(81);
        env.orch.kv_hello(worker, 1, "w1", "default").unwrap();
        let initial_metadata_bytes = env.orch.metrics.metadata_bytes.load();
        let alloc = env.orch.kv_alloc(worker, "w1", 1, "default", 0, 1).unwrap();
        let k0 = sample_v1_key(0, [0; 32], vec![7, 8]);
        let meta = k0.encode_canonical().unwrap();
        let digest = k0.digest().unwrap();
        let group =
            write_valid_group_slot(&env.mgr, &alloc[0], digest, 0, 1, 2, KvLayout::VllmV1, 0x77);
        env.orch
            .commit_validation_delay_ms
            .store(10_000, Ordering::Relaxed);
        assert_eq!(
            env.orch
                .kv_commit(worker, "w1", 2, "default", 1, digest, 1, &meta, &[group]),
            Err(KvError::InvalidHeader)
        );
        assert_eq!(
            env.orch.metrics.metadata_bytes.load(),
            initial_metadata_bytes
        );
        assert_eq!(env.orch.metrics.active_leases.load(), 1);
        assert_eq!(
            env.orch.kv_recover(worker, "w1", 2).unwrap(),
            RecoverReply::Expired
        );
    }

    #[test]
    fn bounded_metadata_gc_reclaims_empty_manifests_before_rejecting() {
        let k0 = sample_v2_key("page-empty-1");
        let m0 = k0.encode_canonical().unwrap();
        let d0 = k0.digest().unwrap();
        let one_meta = BlockManifest::compute_metadata_bytes(
            "default",
            &ParsedManifestMeta::V2(Box::new(SglangOpaqueKey::decode_canonical(&m0).unwrap())),
            1,
        );
        let baseline = TestEnv::new("metagc-baseline", KvOrchestratorConfig::default());
        baseline
            .orch
            .kv_hello(peer(82), 1, "w1", "default")
            .unwrap();
        let registration_bytes = baseline.orch.metrics.metadata_bytes.load();
        // Set cap just large enough for 1 manifest (not 2)
        let cfg = KvOrchestratorConfig {
            metadata_max_bytes: registration_bytes + one_meta + 16,
            ..KvOrchestratorConfig::default()
        };
        let env = TestEnv::new("metagc", cfg);
        env.orch.kv_hello(peer(82), 1, "w1", "default").unwrap();

        // Commit manifest 1
        let a0 = env
            .orch
            .kv_alloc(peer(82), "w1", 1, "default", 0, 1)
            .unwrap();
        let g0 = write_valid_group_slot(&env.mgr, &a0[0], d0, 0, 1, 1, KvLayout::SglangHiCache, 1);
        env.orch
            .kv_commit(peer(82), "w1", 2, "default", 2, d0, 1, &m0, &[g0])
            .unwrap();

        // Mark manifest 1's entry Empty (simulating eviction) so bounded GC can reclaim it
        {
            let mkey = ManifestKey {
                namespace: "default".into(),
                namespace_generation: 1,
                key_version: 2,
                key_digest: d0,
            };
            let shard = &env.orch.shards[mkey.shard_index()];
            let manifest = shard.map.read().get(&mkey).cloned().unwrap();
            let mut st = manifest.entries[0].state.lock();
            st.location = BlockLocation::Empty;
        }

        // Committing manifest 2 succeeds by synchronously GC'ing the empty manifest 1!
        let k1 = sample_v2_key("page-fresh-2");
        let m1 = k1.encode_canonical().unwrap();
        let d1 = k1.digest().unwrap();
        let a1 = env
            .orch
            .kv_alloc(peer(82), "w1", 3, "default", 0, 1)
            .unwrap();
        let g1 = write_valid_group_slot(&env.mgr, &a1[0], d1, 0, 1, 1, KvLayout::SglangHiCache, 2);
        let gen2 = env
            .orch
            .kv_commit(peer(82), "w1", 4, "default", 2, d1, 1, &m1, &[g1])
            .unwrap();
        assert_eq!(gen2, 2);
    }

    #[test]
    fn metadata_gc_resumes_after_its_inspection_budget() {
        let env = TestEnv::new("metacursor", KvOrchestratorConfig::default());
        let worker = peer(83);
        env.orch.kv_hello(worker, 1, "w1", "default").unwrap();
        let key = sample_v2_key("live-page");
        let digest = key.digest().unwrap();
        let alloc = env.orch.kv_alloc(worker, "w1", 1, "default", 0, 1).unwrap();
        let group = write_valid_group_slot(
            &env.mgr,
            &alloc[0],
            digest,
            0,
            1,
            1,
            KvLayout::SglangHiCache,
            1,
        );
        env.orch
            .kv_commit(
                worker,
                "w1",
                2,
                "default",
                2,
                digest,
                1,
                &key.encode_canonical().unwrap(),
                &[group],
            )
            .unwrap();

        let live_key = ManifestKey {
            namespace: "default".into(),
            namespace_generation: 1,
            key_version: 2,
            key_digest: digest,
        };
        let shard_idx = live_key.shard_index();
        let shard = &env.orch.shards[shard_idx];
        let mut tail_key = live_key.clone();
        {
            let mut map = shard.map.write();
            let mut order = shard.gc_order.lock();
            let live = Arc::clone(&map[&live_key]);
            // Put a reclaimable record after a full batch of occupied candidates in one shard.
            for generation in 2..=(METADATA_GC_INSPECT_K as u64 + 1) {
                let mut mkey = live_key.clone();
                mkey.key_digest[1..9].copy_from_slice(&generation.to_le_bytes());
                assert_ne!(mkey, live_key);
                let entries = if generation <= METADATA_GC_INSPECT_K as u64 {
                    live.entries.clone()
                } else {
                    tail_key = mkey.clone();
                    Vec::new()
                };
                map.insert(
                    mkey.clone(),
                    Arc::new(BlockManifest {
                        manifest_gen: generation,
                        namespace: mkey.namespace.clone(),
                        namespace_generation: Arc::clone(&live.namespace_generation),
                        key_version: mkey.key_version,
                        key_digest: mkey.key_digest,
                        expected_groups: entries.len() as u16,
                        parsed_meta: ParsedManifestMeta::V2(Box::new(key.clone())),
                        entries,
                        superseded: AtomicBool::new(false),
                        total_metadata_bytes: 0,
                        _metadata_charge: Arc::new(ManifestMetadataCharge {
                            metrics: Arc::clone(&env.orch.metrics),
                            bytes: 0,
                        }),
                        radix_node: Mutex::new(std::sync::Weak::new()),
                    }),
                );
                order.insert(generation, mkey);
            }
        }
        assert_eq!(env.orch.sweep_metadata(), METADATA_GC_INSPECT_K);
        assert!(shard.map.read().contains_key(&tail_key));
        assert_eq!(
            *env.orch.metadata_gc_cursor.lock(),
            (shard_idx, METADATA_GC_INSPECT_K as u64)
        );
        assert!(env.orch.sweep_metadata() <= METADATA_GC_INSPECT_K);
        assert!(!shard.map.read().contains_key(&tail_key));
    }

    #[test]
    fn release_read_leases_concurrent_handoff_and_superseded_reclaim() {
        let env = TestEnv::new("handoff_rel", KvOrchestratorConfig::default());
        env.orch.kv_hello(peer(91), 1, "sched", "default").unwrap();
        env.orch.kv_hello(peer(92), 1, "worker", "default").unwrap();

        let registered_bytes = env.orch.metrics.metadata_bytes.load();
        let k0 = sample_v2_key("page-race");
        let m0 = k0.encode_canonical().unwrap();
        let d0 = k0.digest().unwrap();

        // Publish manifest gen 1
        let a0 = env
            .orch
            .kv_alloc(peer(91), "sched", 1, "default", 0, 1)
            .unwrap();
        let g0 = write_valid_group_slot(&env.mgr, &a0[0], d0, 0, 1, 1, KvLayout::SglangHiCache, 1);
        env.orch
            .kv_commit(peer(91), "sched", 2, "default", 2, d0, 1, &m0, &[g0])
            .unwrap();

        // Scheduler acquires read lease, then supersedes manifest with gen 2 while read lease is active.
        let leased = env
            .orch
            .kv_lease(peer(91), "sched", 3, "default", 2, [0u8; 32], 0, &[d0])
            .unwrap();
        let read_id = leased.blocks[0].groups[0].read_lease_id;
        let meta_with_gen1 = env.orch.metrics_snapshot().kv_metadata_bytes;

        let a1 = env
            .orch
            .kv_alloc(peer(91), "sched", 4, "default", 0, 1)
            .unwrap();
        let g1 = write_valid_group_slot(&env.mgr, &a1[0], d0, 0, 1, 1, KvLayout::SglangHiCache, 2);
        env.orch
            .kv_commit(peer(91), "sched", 5, "default", 2, d0, 1, &m0, &[g1])
            .unwrap();
        // Superseded manifest gen 1 is still read-held, so metadata reflects BOTH live + retired (`F-03`).
        assert_eq!(
            env.orch.metrics_snapshot().kv_metadata_bytes,
            registered_bytes + 2 * (meta_with_gen1 - registered_bytes)
        );

        // Concurrent handoff + release loop: worker releases the handed-off lease and superseded slot + metadata finalize cleanly (`F-01`, `F-03`).
        env.orch
            .kv_handoff(peer(92), "worker", 1, "default", "sched", &[read_id])
            .unwrap();
        let released = env
            .orch
            .kv_release(peer(92), "worker", "default", &[read_id])
            .unwrap();
        assert_eq!(released, 1);
        assert_eq!(env.orch.metrics_snapshot().kv_active_leases, 0);
        assert_eq!(env.orch.metrics_snapshot().kv_tier2_blocks, 1);
        assert_eq!(
            env.orch.metrics_snapshot().kv_metadata_bytes,
            meta_with_gen1
        );
    }

    #[test]
    fn dead_session_evicted_and_handed_off_origins_bounded() {
        let env = TestEnv::new("bound_ctrl", KvOrchestratorConfig::default());
        env.orch.kv_hello(peer(93), 1, "sched", "default").unwrap();
        env.orch.kv_hello(peer(94), 1, "worker", "default").unwrap();

        let k0 = sample_v2_key("page-bound");
        let m0 = k0.encode_canonical().unwrap();
        let d0 = k0.digest().unwrap();
        let a0 = env
            .orch
            .kv_alloc(peer(93), "sched", 1, "default", 0, 1)
            .unwrap();
        let g0 = write_valid_group_slot(&env.mgr, &a0[0], d0, 0, 1, 1, KvLayout::SglangHiCache, 1);
        env.orch
            .kv_commit(peer(93), "sched", 2, "default", 2, d0, 1, &m0, &[g0])
            .unwrap();

        // Perform 1,030 lease + handoff + release cycles to verify `handed_off_origins` stays <= 1,024 (`F-02`).
        for i in 0..1_030u64 {
            let sched_op = 10 + i;
            let worker_op = 1 + i;
            let leased = env
                .orch
                .kv_lease(
                    peer(93),
                    "sched",
                    sched_op,
                    "default",
                    2,
                    [0u8; 32],
                    0,
                    &[d0],
                )
                .unwrap();
            let lid = leased.blocks[0].groups[0].read_lease_id;
            env.orch
                .kv_handoff(peer(94), "worker", worker_op, "default", "sched", &[lid])
                .unwrap();
            env.orch
                .kv_release(peer(94), "worker", "default", &[lid])
                .unwrap();
        }
        {
            let lt = env.orch.lease_table.lock();
            assert_eq!(
                lt.handed_off_origins.get("sched").map(|s| s.len()),
                Some(crate::OP_TERMINAL_CACHE_CAP)
            );
        }

        // Killing `sched` removes both its `KvSession` map entry and its `handed_off_origins` entry (`F-02`).
        env.orch.reclaim_dead_pid(93);
        assert!(!env.orch.sessions.lock().contains_key("sched"));
        assert!(
            !env.orch
                .lease_table
                .lock()
                .handed_off_origins
                .contains_key("sched")
        );
        assert_eq!(env.orch.metrics_snapshot().kv_active_sessions, 1);
    }

    #[test]
    fn overlapping_read_leases_single_charge_quarantined_bytes() {
        let cfg = KvOrchestratorConfig {
            lease_ttl_ms: 500,
            ..KvOrchestratorConfig::default()
        };
        let env = TestEnv::new("q_overlap", cfg);
        env.orch.kv_hello(peer(95), 1, "w1", "default").unwrap();
        env.orch.kv_hello(peer(96), 1, "w2", "default").unwrap();

        let k0 = sample_v2_key("page-q-overlap");
        let m0 = k0.encode_canonical().unwrap();
        let d0 = k0.digest().unwrap();
        let a0 = env
            .orch
            .kv_alloc(peer(95), "w1", 1, "default", 0, 1)
            .unwrap();
        let g0 = write_valid_group_slot(&env.mgr, &a0[0], d0, 0, 1, 1, KvLayout::SglangHiCache, 9);
        env.orch
            .kv_commit(peer(95), "w1", 2, "default", 2, d0, 1, &m0, &[g0])
            .unwrap();

        // Two overlapping read leases on the SAME physical slot.
        let l1 = env
            .orch
            .kv_lease(peer(95), "w1", 3, "default", 2, [0u8; 32], 0, &[d0])
            .unwrap();
        let l2 = env
            .orch
            .kv_lease(peer(96), "w2", 1, "default", 2, [0u8; 32], 0, &[d0])
            .unwrap();
        let r1 = l1.blocks[0].groups[0].read_lease_id;
        let r2 = l2.blocks[0].groups[0].read_lease_id;
        let stride = KvSlabClass::Kv64KB.slot_stride();
        assert_eq!(env.orch.metrics_snapshot().kv_tier2_held_bytes, stride);
        assert_eq!(env.orch.metrics_snapshot().kv_tier2_quarantined_bytes, 0);

        // Expire both overlapping leases simultaneously via TTL sweep: quarantined_bytes must be 1x stride!
        {
            let mut lt = env.orch.lease_table.lock();
            lt.leases.get_mut(&r1).unwrap().expires_at_mono_ms = 0;
            lt.leases.get_mut(&r2).unwrap().expires_at_mono_ms = 0;
        }
        assert_eq!(env.orch.sweep_expired_leases(), 2);
        assert_eq!(
            env.orch.metrics_snapshot().kv_tier2_quarantined_bytes,
            stride
        );

        // Releasing only w1's lease keeps the slot quarantined because w2 still holds a quarantined lease.
        assert_eq!(
            env.orch
                .kv_release(peer(95), "w1", "default", &[r1])
                .unwrap(),
            1
        );
        assert_eq!(
            env.orch.metrics_snapshot().kv_tier2_quarantined_bytes,
            stride
        );
        assert_eq!(env.orch.metrics_snapshot().kv_tier2_held_bytes, stride);

        // Reclaiming dead w2 drops quarantined_bytes and held_bytes cleanly to 0 without underflow.
        assert_eq!(env.orch.reclaim_dead_pid(96), 1);
        let _ = r2;
        assert_eq!(env.orch.metrics_snapshot().kv_tier2_quarantined_bytes, 0);
        assert_eq!(env.orch.metrics_snapshot().kv_tier2_held_bytes, 0);
        assert_eq!(env.orch.metrics_snapshot().kv_active_leases, 0);
    }
}

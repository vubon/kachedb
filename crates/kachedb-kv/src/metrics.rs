//! Lock-free `KvMetrics` registry, Tier 2 + Tier 3 snapshot, and `# KVCache` `INFO`/`KVSTATS` formatter (§3.8).

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

/// Cache-line-padded atomic counter/gauge to avoid false sharing across threads.
#[repr(align(64))]
#[derive(Debug, Default)]
pub struct PaddedAtomicU64(AtomicU64);

impl PaddedAtomicU64 {
    #[inline]
    pub const fn new(val: u64) -> Self {
        Self(AtomicU64::new(val))
    }

    #[inline]
    pub fn load(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn store(&self, val: u64) {
        self.0.store(val, Ordering::Relaxed);
    }

    #[inline]
    pub fn fetch_add(&self, delta: u64) -> u64 {
        self.0.fetch_add(delta, Ordering::Relaxed)
    }

    /// Atomically reserves `delta` if `current + delta <= limit`, returning `true` on success.
    #[inline]
    pub fn try_reserve_up_to(&self, delta: u64, limit: u64) -> bool {
        let mut cur = self.0.load(Ordering::Acquire);
        loop {
            let Some(next) = cur.checked_add(delta) else {
                return false;
            };
            if next > limit {
                return false;
            }
            match self
                .0
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return true,
                Err(obs) => cur = obs,
            }
        }
    }

    #[inline]
    pub fn fetch_sub_sat(&self, delta: u64) {
        let mut cur = self.0.load(Ordering::Relaxed);
        loop {
            let next = cur.saturating_sub(delta);
            match self
                .0
                .compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed)
            {
                Ok(_) => break,
                Err(obs) => cur = obs,
            }
        }
    }
}

/// Lock-free internal metrics updated at allocation, commit, lease, spill, promote, eviction,
/// quarantine, and release boundaries (§3.8).
#[derive(Debug, Default)]
pub struct KvMetrics {
    pub namespace_invalidations: PaddedAtomicU64,
    pub namespace_conflicts: PaddedAtomicU64,
    pub namespace_stale_commits: PaddedAtomicU64,
    pub namespace_retirement_wakes: PaddedAtomicU64,
    pub namespace_retirement_pending: PaddedAtomicU64,
    pub namespace_retired_ram_bytes: PaddedAtomicU64,
    pub namespace_retired_nvme_bytes: PaddedAtomicU64,
    pub tier2_blocks: PaddedAtomicU64,
    pub tier2_bytes: PaddedAtomicU64,
    pub tier2_class_blocks: [PaddedAtomicU64; 3],
    pub tier2_class_bytes: [PaddedAtomicU64; 3],
    pub tier2_held_bytes: PaddedAtomicU64,
    pub tier2_quarantined_bytes: PaddedAtomicU64,
    pub metadata_bytes: PaddedAtomicU64,
    pub active_sessions: PaddedAtomicU64,
    pub active_leases: PaddedAtomicU64,

    pub tier3_blocks: PaddedAtomicU64,
    pub tier3_bytes: PaddedAtomicU64,

    pub spills_total: PaddedAtomicU64,
    pub spills_cancelled_total: PaddedAtomicU64,
    pub promotions_total: PaddedAtomicU64,
    pub promotions_leased_total: PaddedAtomicU64,
    pub promotions_unused_evictions: PaddedAtomicU64,
    pub prefetch_hints_queued: PaddedAtomicU64,
    pub prefetch_deduped: PaddedAtomicU64,

    pub evictions_ram_total: PaddedAtomicU64,
    pub evictions_nvme_total: PaddedAtomicU64,
    pub nvme_old_epoch_detached: PaddedAtomicU64,
    pub evict_noprogress_pinned: PaddedAtomicU64,
    pub evict_noprogress_inflight: PaddedAtomicU64,
    pub evict_noprogress_queue_full: PaddedAtomicU64,

    pub offload_admission_drops: PaddedAtomicU64,
    pub metadata_admission_drops: PaddedAtomicU64,
    pub promotion_oom_drops: PaddedAtomicU64,
}

/// Point-in-time snapshot returned by `KvCacheOrchestrator::metrics_snapshot()` (§3.8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvCacheMetricsSnapshot {
    pub kv_proto_version: u8,
    pub kv_mode: &'static str,
    pub kv_nvme_active_backend: &'static str,
    pub kv_nvme_backend_gen: u64,

    pub kv_tier2_blocks: u64,
    pub kv_tier2_bytes: u64,
    pub kv_tier2_blocks_by_class: [u64; 3],
    pub kv_tier2_bytes_by_class: [u64; 3],
    pub kv_tier2_held_bytes: u64,
    pub kv_tier2_quarantined_bytes: u64,
    pub kv_tier2_reserve_free_slots: u64,
    pub kv_tier2_reserve_free_slots_by_class: [u32; 3],

    pub kv_metadata_bytes: u64,
    pub kv_active_sessions: u64,
    pub kv_active_leases: u64,

    pub kv_tier3_blocks: u64,
    pub kv_tier3_bytes: u64,
    pub kv_nvme_reserved_disk_bytes: u64,
    pub kv_nvme_draining_disk_bytes: u64,

    pub kv_inflight_spill_ops: u64,
    pub kv_inflight_spill_bytes: u64,
    pub kv_inflight_promote_ops: u64,
    pub kv_inflight_promote_bytes: u64,

    pub kv_spills_total: u64,
    pub kv_spills_cancelled_total: u64,
    pub kv_promotions_total: u64,
    pub kv_promotions_leased_total: u64,
    pub kv_promotions_unused_evictions: u64,
    pub kv_prefetch_hints_queued: u64,
    pub kv_prefetch_deduped: u64,

    pub kv_spill_queue_rejections: u64,
    pub kv_promote_queue_rejections: u64,
    pub kv_degraded_mode_rejections: u64,

    pub kv_evictions_ram_total: u64,
    pub kv_evictions_nvme_total: u64,
    pub kv_nvme_old_epoch_detached: u64,
    pub kv_evict_noprogress_pinned: u64,
    pub kv_evict_noprogress_inflight: u64,
    pub kv_evict_noprogress_queue_full: u64,

    pub kv_offload_admission_drops: u64,
    pub kv_metadata_admission_drops: u64,
    pub kv_promotion_oom_drops: u64,

    pub kv_nvme_runtime_io_errors: u64,
    pub kv_nvme_read_errors: u64,
    pub kv_nvme_write_errors: u64,
    pub kv_nvme_crc_errors: u64,

    pub kv_nvme_device_read_us_p50: u64,
    pub kv_nvme_device_read_us_p95: u64,
    pub kv_nvme_device_read_us_p99: u64,
    pub kv_promote_e2e_us_p50: u64,
    pub kv_promote_e2e_us_p95: u64,
    pub kv_promote_e2e_us_p99: u64,
}

impl Default for KvCacheMetricsSnapshot {
    fn default() -> Self {
        Self {
            kv_proto_version: 1,
            kv_mode: "disabled",
            kv_nvme_active_backend: "disabled",
            kv_nvme_backend_gen: 0,
            kv_tier2_blocks: 0,
            kv_tier2_bytes: 0,
            kv_tier2_blocks_by_class: [0; 3],
            kv_tier2_bytes_by_class: [0; 3],
            kv_tier2_held_bytes: 0,
            kv_tier2_quarantined_bytes: 0,
            kv_tier2_reserve_free_slots: 0,
            kv_tier2_reserve_free_slots_by_class: [0; 3],
            kv_metadata_bytes: 0,
            kv_active_sessions: 0,
            kv_active_leases: 0,
            kv_tier3_blocks: 0,
            kv_tier3_bytes: 0,
            kv_nvme_reserved_disk_bytes: 0,
            kv_nvme_draining_disk_bytes: 0,
            kv_inflight_spill_ops: 0,
            kv_inflight_spill_bytes: 0,
            kv_inflight_promote_ops: 0,
            kv_inflight_promote_bytes: 0,
            kv_spills_total: 0,
            kv_spills_cancelled_total: 0,
            kv_promotions_total: 0,
            kv_promotions_leased_total: 0,
            kv_promotions_unused_evictions: 0,
            kv_prefetch_hints_queued: 0,
            kv_prefetch_deduped: 0,
            kv_spill_queue_rejections: 0,
            kv_promote_queue_rejections: 0,
            kv_degraded_mode_rejections: 0,
            kv_evictions_ram_total: 0,
            kv_evictions_nvme_total: 0,
            kv_nvme_old_epoch_detached: 0,
            kv_evict_noprogress_pinned: 0,
            kv_evict_noprogress_inflight: 0,
            kv_evict_noprogress_queue_full: 0,
            kv_offload_admission_drops: 0,
            kv_metadata_admission_drops: 0,
            kv_promotion_oom_drops: 0,
            kv_nvme_runtime_io_errors: 0,
            kv_nvme_read_errors: 0,
            kv_nvme_write_errors: 0,
            kv_nvme_crc_errors: 0,
            kv_nvme_device_read_us_p50: 0,
            kv_nvme_device_read_us_p95: 0,
            kv_nvme_device_read_us_p99: 0,
            kv_promote_e2e_us_p50: 0,
            kv_promote_e2e_us_p95: 0,
            kv_promote_e2e_us_p99: 0,
        }
    }
}

impl KvCacheMetricsSnapshot {
    /// Formats the canonical `# KVCache` section with `\r\n` line endings for `KVSTATS` and
    /// `INFO kvcache` (`C-08`, §3.8).
    pub fn format_info_section(&self) -> String {
        let mut s = String::with_capacity(2048);
        let _ = write!(
            s,
            "# KVCache\r\n\
             kv_proto_version:{}\r\n\
             kv_mode:{}\r\n\
             kv_nvme_active_backend:{}\r\n\
             kv_nvme_backend_gen:{}\r\n\
             kv_tier2_blocks:{}\r\n\
             kv_tier2_blocks_64kb:{}\r\n\
             kv_tier2_blocks_256kb:{}\r\n\
             kv_tier2_blocks_2mb:{}\r\n\
             kv_tier2_bytes:{}\r\n\
             kv_tier2_bytes_64kb:{}\r\n\
             kv_tier2_bytes_256kb:{}\r\n\
             kv_tier2_bytes_2mb:{}\r\n\
             kv_tier2_held_bytes:{}\r\n\
             kv_tier2_quarantined_bytes:{}\r\n\
             kv_tier2_reserve_free_slots:{}\r\n\
             kv_tier2_reserve_free_slots_64kb:{}\r\n\
             kv_tier2_reserve_free_slots_256kb:{}\r\n\
             kv_tier2_reserve_free_slots_2mb:{}\r\n\
             kv_metadata_bytes:{}\r\n\
             kv_active_sessions:{}\r\n\
             kv_active_leases:{}\r\n\
             kv_tier3_blocks:{}\r\n\
             kv_tier3_bytes:{}\r\n\
             kv_nvme_reserved_disk_bytes:{}\r\n\
             kv_nvme_draining_disk_bytes:{}\r\n\
             kv_inflight_spill_ops:{}\r\n\
             kv_inflight_spill_bytes:{}\r\n\
             kv_inflight_promote_ops:{}\r\n\
             kv_inflight_promote_bytes:{}\r\n\
             kv_spills_total:{}\r\n\
             kv_spills_cancelled_total:{}\r\n\
             kv_promotions_total:{}\r\n\
             kv_promotions_leased_total:{}\r\n\
             kv_promotions_unused_evictions:{}\r\n\
             kv_prefetch_hints_queued:{}\r\n\
             kv_prefetch_deduped:{}\r\n\
             kv_spill_queue_rejections:{}\r\n\
             kv_promote_queue_rejections:{}\r\n\
             kv_degraded_mode_rejections:{}\r\n\
             kv_evictions_ram_total:{}\r\n\
             kv_evictions_nvme_total:{}\r\n\
             kv_nvme_old_epoch_detached:{}\r\n\
             kv_evict_noprogress_pinned:{}\r\n\
             kv_evict_noprogress_inflight:{}\r\n\
             kv_evict_noprogress_queue_full:{}\r\n\
             kv_offload_admission_drops:{}\r\n\
             kv_metadata_admission_drops:{}\r\n\
             kv_promotion_oom_drops:{}\r\n\
             kv_nvme_runtime_io_errors:{}\r\n\
             kv_nvme_read_errors:{}\r\n\
             kv_nvme_write_errors:{}\r\n\
             kv_nvme_crc_errors:{}\r\n\
             kv_nvme_device_read_us_p50:{}\r\n\
             kv_nvme_device_read_us_p95:{}\r\n\
             kv_nvme_device_read_us_p99:{}\r\n\
             kv_promote_e2e_us_p50:{}\r\n\
             kv_promote_e2e_us_p95:{}\r\n\
             kv_promote_e2e_us_p99:{}\r\n",
            self.kv_proto_version,
            self.kv_mode,
            self.kv_nvme_active_backend,
            self.kv_nvme_backend_gen,
            self.kv_tier2_blocks,
            self.kv_tier2_blocks_by_class[0],
            self.kv_tier2_blocks_by_class[1],
            self.kv_tier2_blocks_by_class[2],
            self.kv_tier2_bytes,
            self.kv_tier2_bytes_by_class[0],
            self.kv_tier2_bytes_by_class[1],
            self.kv_tier2_bytes_by_class[2],
            self.kv_tier2_held_bytes,
            self.kv_tier2_quarantined_bytes,
            self.kv_tier2_reserve_free_slots,
            self.kv_tier2_reserve_free_slots_by_class[0],
            self.kv_tier2_reserve_free_slots_by_class[1],
            self.kv_tier2_reserve_free_slots_by_class[2],
            self.kv_metadata_bytes,
            self.kv_active_sessions,
            self.kv_active_leases,
            self.kv_tier3_blocks,
            self.kv_tier3_bytes,
            self.kv_nvme_reserved_disk_bytes,
            self.kv_nvme_draining_disk_bytes,
            self.kv_inflight_spill_ops,
            self.kv_inflight_spill_bytes,
            self.kv_inflight_promote_ops,
            self.kv_inflight_promote_bytes,
            self.kv_spills_total,
            self.kv_spills_cancelled_total,
            self.kv_promotions_total,
            self.kv_promotions_leased_total,
            self.kv_promotions_unused_evictions,
            self.kv_prefetch_hints_queued,
            self.kv_prefetch_deduped,
            self.kv_spill_queue_rejections,
            self.kv_promote_queue_rejections,
            self.kv_degraded_mode_rejections,
            self.kv_evictions_ram_total,
            self.kv_evictions_nvme_total,
            self.kv_nvme_old_epoch_detached,
            self.kv_evict_noprogress_pinned,
            self.kv_evict_noprogress_inflight,
            self.kv_evict_noprogress_queue_full,
            self.kv_offload_admission_drops,
            self.kv_metadata_admission_drops,
            self.kv_promotion_oom_drops,
            self.kv_nvme_runtime_io_errors,
            self.kv_nvme_read_errors,
            self.kv_nvme_write_errors,
            self.kv_nvme_crc_errors,
            self.kv_nvme_device_read_us_p50,
            self.kv_nvme_device_read_us_p95,
            self.kv_nvme_device_read_us_p99,
            self.kv_promote_e2e_us_p50,
            self.kv_promote_e2e_us_p95,
            self.kv_promote_e2e_us_p99,
        );
        s
    }
}

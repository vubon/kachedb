//! Lock-free `KvMetrics` registry and Milestone 0 snapshot getter (`NFR5.1.1`).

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

/// Lock-free internal metrics updated at allocation, commit, lease, quarantine, and release boundaries.
#[derive(Debug, Default)]
pub struct KvMetrics {
    pub tier2_blocks: PaddedAtomicU64,
    pub tier2_bytes: PaddedAtomicU64,
    pub tier2_held_bytes: PaddedAtomicU64,
    pub tier2_quarantined_bytes: PaddedAtomicU64,
    pub metadata_bytes: PaddedAtomicU64,
    pub active_sessions: PaddedAtomicU64,
    pub active_leases: PaddedAtomicU64,
    pub offload_admission_drops: PaddedAtomicU64,
    pub metadata_admission_drops: PaddedAtomicU64,
}

/// Point-in-time snapshot returned by `KvCacheOrchestrator::metrics_snapshot()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvCacheMetricsSnapshot {
    pub kv_tier2_blocks: u64,
    pub kv_tier2_bytes: u64,
    pub kv_tier2_held_bytes: u64,
    pub kv_tier2_quarantined_bytes: u64,
    pub kv_tier2_reserve_free_slots: u64,
    pub kv_metadata_bytes: u64,
    pub kv_active_sessions: u64,
    pub kv_active_leases: u64,
    pub kv_offload_admission_drops: u64,
    pub kv_metadata_admission_drops: u64,
}

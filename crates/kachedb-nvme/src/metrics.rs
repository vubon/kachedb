//! Tier 3 NVMe atomic gauges, counters, and 60-second sliding latency histograms (§3.8).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use crate::backend::NvmeBackendKind;

const HISTOGRAM_WINDOW: Duration = Duration::from_secs(60);
const HISTOGRAM_MAX_SAMPLES: usize = 4096;

/// Saturating atomic gauge helper.
#[derive(Debug, Default)]
pub struct SatGauge(AtomicU64);

impl SatGauge {
    #[inline]
    pub fn get(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn fetch_add(&self, n: u64) -> u64 {
        self.0.fetch_add(n, Ordering::Relaxed)
    }

    #[inline]
    pub fn fetch_sub_sat(&self, n: u64) -> u64 {
        let mut cur = self.0.load(Ordering::Relaxed);
        loop {
            let next = cur.saturating_sub(n);
            match self
                .0
                .compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed)
            {
                Ok(prev) => return prev,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Atomically reserves `delta` if `current + delta <= limit`.
    pub fn try_reserve_up_to(&self, delta: u64, limit: u64) -> bool {
        let mut cur = self.0.load(Ordering::Relaxed);
        loop {
            let Some(next) = cur.checked_add(delta) else {
                return false;
            };
            if next > limit {
                return false;
            }
            match self
                .0
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }
}

/// Bounded 60-second sliding-window latency percentile tracker (in microseconds).
#[derive(Debug, Default)]
pub struct SlidingLatencyWindow {
    samples: Mutex<VecDeque<(Instant, u64)>>,
}

impl SlidingLatencyWindow {
    pub fn record_us(&self, us: u64) {
        let now = Instant::now();
        let mut q = self.samples.lock();
        while let Some(&(ts, _)) = q.front() {
            if now.saturating_duration_since(ts) > HISTOGRAM_WINDOW {
                q.pop_front();
            } else {
                break;
            }
        }
        if q.len() >= HISTOGRAM_MAX_SAMPLES {
            q.pop_front();
        }
        q.push_back((now, us));
    }

    /// Returns `(p50, p95, p99)` over samples from the last 60 seconds.
    pub fn percentiles_us(&self) -> (u64, u64, u64) {
        let now = Instant::now();
        let mut vals: Vec<u64> = {
            let mut q = self.samples.lock();
            while let Some(&(ts, _)) = q.front() {
                if now.saturating_duration_since(ts) > HISTOGRAM_WINDOW {
                    q.pop_front();
                } else {
                    break;
                }
            }
            q.iter().map(|&(_, v)| v).collect()
        };
        if vals.is_empty() {
            return (0, 0, 0);
        }
        vals.sort_unstable();
        let pick = |pct: usize| -> u64 {
            let idx = ((vals.len() - 1) * pct) / 100;
            vals[idx]
        };
        (pick(50), pick(95), pick(99))
    }
}

/// Atomic metrics owned by [`crate::NvmeStore`].
#[derive(Debug, Default)]
pub struct NvmeMetrics {
    pub inflight_spill_ops: SatGauge,
    pub inflight_spill_bytes: SatGauge,
    pub inflight_promote_ops: SatGauge,
    pub inflight_promote_bytes: SatGauge,
    pub total_inflight_bytes: SatGauge,

    pub spill_queue_rejections: AtomicU64,
    pub promote_queue_rejections: AtomicU64,
    pub degraded_mode_rejections: AtomicU64,
    pub nvme_runtime_io_errors: AtomicU64,
    pub nvme_read_errors: AtomicU64,
    pub nvme_write_errors: AtomicU64,
    pub nvme_crc_errors: AtomicU64,

    pub device_read_us: SlidingLatencyWindow,
    pub promote_e2e_us: SlidingLatencyWindow,
}

/// Point-in-time Tier 3 NVMe metrics snapshot for `INFO kvcache` / `KVSTATS` (§3.8).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NvmeMetricsSnapshot {
    pub kv_nvme_active_backend: NvmeBackendKind,
    pub kv_nvme_backend_gen: u64,
    pub kv_nvme_reserved_disk_bytes: u64,
    pub kv_nvme_draining_disk_bytes: u64,
    pub kv_inflight_spill_ops: u64,
    pub kv_inflight_spill_bytes: u64,
    pub kv_inflight_promote_ops: u64,
    pub kv_inflight_promote_bytes: u64,
    pub kv_spill_queue_rejections: u64,
    pub kv_promote_queue_rejections: u64,
    pub kv_degraded_mode_rejections: u64,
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

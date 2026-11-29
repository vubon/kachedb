//! Device I/O circuit breaker for Tier 3 NVMe (`C-04`, §3.4).
//!
//! Trips on **real device I/O errors** (never queue-full or degraded-mode rejections):
//! - `>= error_threshold` consecutive errors (default `16`), OR
//! - `> 50%` error rate over `>= 10` device operations within a sliding 30-second window.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

const WINDOW_DURATION: Duration = Duration::from_secs(30);
const MIN_WINDOW_OPS: usize = 10;
/// Upper bound on retained samples inside the 30s sliding window so memory stays `O(1)` at high NVMe IOPS.
pub const MAX_WINDOW_SAMPLES: usize = 4096;

/// Stateful device I/O circuit breaker synchronized under a lightweight mutex.
#[derive(Debug)]
pub struct DeviceCircuitBreaker {
    epoch_gen: u64,
    consecutive_threshold: u32,
    consecutive_errors: u32,
    window: VecDeque<(Instant, bool)>,
    window_errors: usize,
    tripped: bool,
}

impl DeviceCircuitBreaker {
    pub fn new(consecutive_threshold: u32) -> Self {
        Self {
            epoch_gen: 1,
            consecutive_threshold: consecutive_threshold.max(1),
            consecutive_errors: 0,
            window: VecDeque::with_capacity(64),
            window_errors: 0,
            tripped: false,
        }
    }

    /// Records one real device I/O outcome (`ok == true` for success, `false` for device/short/CRC error)
    /// against the currently armed `epoch_gen`.
    pub fn record(&mut self, ok: bool, now: Instant) -> bool {
        let current = self.epoch_gen;
        self.record_for_gen(current, ok, now)
    }

    /// Records one real device I/O outcome scoped to `op_epoch_gen`.
    ///
    /// Outcomes from retired epochs (`op_epoch_gen != self.epoch_gen`) are ignored so late
    /// completions from a previous tripped epoch cannot trip a freshly reopened epoch.
    /// Returns `true` on the exact transition `healthy -> tripped`.
    pub fn record_for_gen(&mut self, op_epoch_gen: u64, ok: bool, now: Instant) -> bool {
        if self.tripped || op_epoch_gen != self.epoch_gen {
            return false;
        }
        self.evict_expired(now);
        while self.window.len() >= MAX_WINDOW_SAMPLES {
            if let Some((_, old_ok)) = self.window.pop_front()
                && !old_ok
            {
                self.window_errors = self.window_errors.saturating_sub(1);
            }
        }
        self.window.push_back((now, ok));
        if ok {
            self.consecutive_errors = 0;
        } else {
            self.consecutive_errors = self.consecutive_errors.saturating_add(1);
            self.window_errors += 1;
        }

        let consecutive_tripped = self.consecutive_errors >= self.consecutive_threshold;
        let window_total = self.window.len();
        let ratio_tripped = window_total >= MIN_WINDOW_OPS && self.window_errors * 2 > window_total;

        if consecutive_tripped || ratio_tripped {
            self.tripped = true;
            true
        } else {
            false
        }
    }

    /// Resets the breaker for the current epoch generation.
    pub fn reset(&mut self) {
        let current = self.epoch_gen;
        self.reset_for_gen(current);
    }

    /// Resets and arms the breaker for `new_epoch_gen` BEFORE publishing the reopened epoch.
    pub fn reset_for_gen(&mut self, new_epoch_gen: u64) {
        self.epoch_gen = new_epoch_gen;
        self.consecutive_errors = 0;
        self.window.clear();
        self.window_errors = 0;
        self.tripped = false;
    }

    pub fn epoch_gen(&self) -> u64 {
        self.epoch_gen
    }

    pub fn is_tripped(&self) -> bool {
        self.tripped
    }

    pub fn consecutive_errors(&self) -> u32 {
        self.consecutive_errors
    }

    pub fn window_len(&self) -> usize {
        self.window.len()
    }

    fn evict_expired(&mut self, now: Instant) {
        while let Some(&(ts, ok)) = self.window.front() {
            if now.saturating_duration_since(ts) > WINDOW_DURATION {
                self.window.pop_front();
                if !ok {
                    self.window_errors = self.window_errors.saturating_sub(1);
                }
            } else {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trips_on_consecutive_threshold() {
        let mut cb = DeviceCircuitBreaker::new(3);
        let t0 = Instant::now();
        assert!(!cb.record(false, t0));
        assert!(!cb.record(false, t0));
        assert!(cb.record(false, t0));
        assert!(cb.is_tripped());
        // Already tripped -> idempotent false on further errors
        assert!(!cb.record(false, t0));
        cb.reset_for_gen(2);
        assert!(!cb.is_tripped());
        assert_eq!(cb.epoch_gen(), 2);
        assert_eq!(cb.consecutive_errors(), 0);
        // Late error from epoch 1 is ignored!
        assert!(!cb.record_for_gen(1, false, t0));
        assert_eq!(cb.consecutive_errors(), 0);
    }

    #[test]
    fn trips_on_sliding_window_over_50_percent_with_at_least_10_ops() {
        let mut cb = DeviceCircuitBreaker::new(16);
        let t0 = Instant::now();
        for _ in 0..4 {
            assert!(!cb.record(true, t0));
        }
        for _ in 0..5 {
            assert!(!cb.record(false, t0));
        }
        assert!(cb.record(false, t0 + Duration::from_secs(1)));
    }

    #[test]
    fn expired_errors_outside_30s_window_do_not_trip() {
        let mut cb = DeviceCircuitBreaker::new(16);
        let t0 = Instant::now();
        for _ in 0..5 {
            assert!(!cb.record(false, t0));
        }
        let t1 = t0 + Duration::from_secs(31);
        for _ in 0..9 {
            assert!(!cb.record(true, t1));
        }
        assert!(!cb.record(false, t1));
        assert!(!cb.is_tripped());
    }

    #[test]
    fn caps_window_length_at_max_samples() {
        let mut cb = DeviceCircuitBreaker::new(16);
        let t0 = Instant::now();
        for i in 0..(MAX_WINDOW_SAMPLES * 2 + 100) {
            let ok = i % 10 != 0;
            assert!(!cb.record(ok, t0));
        }
        assert_eq!(cb.window_len(), MAX_WINDOW_SAMPLES);
        assert!(!cb.is_tripped());
    }
}

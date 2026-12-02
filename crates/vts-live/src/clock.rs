//! Time for the runtime: one clock that the playout's playback clock, the
//! latencies and the tests share. The system clock in the app; a manual one
//! in tests, so a test decides when time passes.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Monotonic seconds since the clock's start.
pub trait Clock: Send + Sync + fmt::Debug {
    fn now(&self) -> f64;
}

/// The machine's monotonic clock.
#[derive(Debug, Clone, Copy)]
pub struct SystemClock {
    epoch: Instant,
}

impl SystemClock {
    pub fn new() -> Self {
        Self { epoch: Instant::now() }
    }

    /// The clock's reading at `instant` (negative before the clock
    /// started), e.g. when speech recognition heard a turn end.
    pub fn at(&self, instant: Instant) -> f64 {
        match instant.checked_duration_since(self.epoch) {
            Some(after) => after.as_secs_f64(),
            None => -self.epoch.duration_since(instant).as_secs_f64(),
        }
    }
}

impl Default for SystemClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for SystemClock {
    fn now(&self) -> f64 {
        self.epoch.elapsed().as_secs_f64()
    }
}

/// A clock that moves only when told to (tests).
#[derive(Debug, Default)]
pub struct ManualClock {
    nanos: AtomicU64,
}

impl ManualClock {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn advance(&self, by: Duration) {
        let nanos = u64::try_from(by.as_nanos()).unwrap_or(u64::MAX);
        self.nanos.fetch_add(nanos, Ordering::SeqCst);
    }

    pub fn set(&self, seconds: f64) {
        self.nanos.store((seconds.max(0.0) * 1e9) as u64, Ordering::SeqCst);
    }
}

impl Clock for ManualClock {
    fn now(&self) -> f64 {
        self.nanos.load(Ordering::SeqCst) as f64 / 1e9
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clocks_count_seconds() {
        let manual = ManualClock::new();
        assert_eq!(manual.now(), 0.0);
        manual.advance(Duration::from_millis(1500));
        assert_eq!(manual.now(), 1.5);
        manual.set(0.25);
        assert_eq!(manual.now(), 0.25);
        let system = SystemClock::new();
        let later = Instant::now() + Duration::from_secs(2);
        assert!((system.at(later) - 2.0).abs() < 0.1);
        assert!(system.now() >= 0.0);
    }
}

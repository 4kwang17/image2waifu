//! When to send a failed request again.

use std::time::Duration;

/// Exponential backoff for rate limits (429) and server errors (5xx). A
/// `Retry-After` from the server wins, up to `max_wait`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetryPolicy {
    /// Retries after the first attempt.
    pub max_retries: u32,
    /// The pause before the first retry; each later one doubles it.
    pub initial: Duration,
    /// The longest pause the client takes, also for `Retry-After`.
    pub max_wait: Duration,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self { max_retries: 3, initial: Duration::from_millis(800), max_wait: Duration::from_secs(20) }
    }
}

impl RetryPolicy {
    /// No retries.
    pub fn none() -> Self {
        Self { max_retries: 0, ..Self::default() }
    }

    /// The pause before retry number `retry` (0 for the first).
    pub fn delay(&self, retry: u32, retry_after: Option<Duration>) -> Duration {
        let backoff = self.initial.saturating_mul(1u32.checked_shl(retry.min(16)).unwrap_or(u32::MAX));
        retry_after.unwrap_or(backoff).min(self.max_wait)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doubles_up_to_the_cap() {
        let p = RetryPolicy { max_retries: 5, initial: Duration::from_secs(1), max_wait: Duration::from_secs(5) };
        let delays: Vec<u64> = (0..5).map(|r| p.delay(r, None).as_secs()).collect();
        assert_eq!(delays, [1, 2, 4, 5, 5]);
        assert_eq!(p.delay(0, Some(Duration::from_millis(1500))), Duration::from_millis(1500));
        assert_eq!(p.delay(0, Some(Duration::from_secs(60))), Duration::from_secs(5));
        assert_eq!(p.delay(40, None), Duration::from_secs(5));
    }
}

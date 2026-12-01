//! Background jobs: long work (decoding a picture, importing and mapping
//! layers, rigging, an external command) runs on a thread of its own; the
//! UI polls for the result every frame and shows the job's progress lines.
//! A job that panics comes back as an error, never as a crash.

use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use eframe::egui;

/// How many progress lines a job keeps.
const LOG_LINES: usize = 200;

/// A running job whose result is a `T`.
pub struct Job<T> {
    label: String,
    started: Instant,
    log: Arc<Mutex<Vec<String>>>,
    cancel: Arc<AtomicBool>,
    receiver: Receiver<anyhow::Result<T>>,
    /// Whether Stop may drop the job at once, ignoring its result, rather
    /// than wait for it to notice ([`Job::abandonable`]).
    abandonable: bool,
}

/// What a job's work gets: progress lines for the UI, and whether the user
/// asked it to stop.
#[derive(Clone)]
pub struct Progress {
    log: Arc<Mutex<Vec<String>>>,
    cancel: Arc<AtomicBool>,
    ctx: egui::Context,
}

impl Progress {
    /// Adds a progress line and wakes the UI to show it.
    pub fn line(&self, line: impl Into<String>) {
        let mut log = self.log.lock().unwrap_or_else(|e| e.into_inner());
        log.push(line.into());
        let excess = log.len().saturating_sub(LOG_LINES);
        log.drain(..excess);
        self.ctx.request_repaint();
    }

    /// Whether the user asked the job to stop.
    pub fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
}

impl<T: Send + 'static> Job<T> {
    /// Starts `work` on a new thread. The UI is woken when it ends.
    pub fn spawn(
        ctx: &egui::Context,
        label: impl Into<String>,
        work: impl FnOnce(&Progress) -> anyhow::Result<T> + Send + 'static,
    ) -> Self {
        let (sender, receiver) = mpsc::channel();
        let progress = Progress { log: Arc::default(), cancel: Arc::new(AtomicBool::new(false)), ctx: ctx.clone() };
        let job = Self {
            label: label.into(),
            started: Instant::now(),
            log: Arc::clone(&progress.log),
            cancel: Arc::clone(&progress.cancel),
            receiver,
            abandonable: false,
        };
        let spawned = std::thread::Builder::new().name("vts-studio job".to_owned()).spawn(move || {
            let result = panic::catch_unwind(AssertUnwindSafe(|| work(&progress))).unwrap_or_else(|payload| {
                Err(anyhow::anyhow!("the job stopped on a bug: {}", panic_message(payload.as_ref())))
            });
            // The UI may have dropped the job (the project was closed).
            let _ = sender.send(result);
            progress.ctx.request_repaint();
        });
        if let Err(error) = spawned {
            // The closure, and with it the sender, is gone: `poll` reports it.
            log::error!("cannot start a job thread: {error}");
        }
        job
    }

    /// The result, once the job has ended.
    pub fn poll(&self) -> Option<anyhow::Result<T>> {
        match self.receiver.try_recv() {
            Ok(result) => Some(result),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => Some(Err(anyhow::anyhow!("the job ended without a result"))),
        }
    }

    /// Waits up to `timeout` for the job to end; returns its result if it
    /// did.
    pub fn wait(&self, timeout: Duration) -> Option<anyhow::Result<T>> {
        let start = Instant::now();
        loop {
            if let Some(result) = self.poll() {
                return Some(result);
            }
            if start.elapsed() >= timeout {
                return None;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

impl<T> Job<T> {
    /// Marks a job that holds nothing but a request to a server (an LLM
    /// draft can take minutes to answer and cannot be interrupted): Stop
    /// drops it at once and its answer is ignored, so the wizard is free
    /// again.
    #[must_use]
    pub fn abandonable(mut self) -> Self {
        self.abandonable = true;
        self
    }

    pub fn is_abandonable(&self) -> bool {
        self.abandonable
    }

    pub fn label(&self) -> &str {
        &self.label
    }

    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    /// The last `n` progress lines, oldest first.
    pub fn tail(&self, n: usize) -> Vec<String> {
        let log = self.log.lock().unwrap_or_else(|e| e.into_inner());
        log[log.len().saturating_sub(n)..].to_vec()
    }

    /// Asks the job to stop; work that checks [`Progress::cancelled`] does.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    pub fn cancelling(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "no message".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wait<T: Send + 'static>(job: &Job<T>) -> anyhow::Result<T> {
        let start = Instant::now();
        loop {
            if let Some(result) = job.poll() {
                return result;
            }
            assert!(start.elapsed() < Duration::from_secs(10), "the job did not end");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn a_job_reports_progress_and_its_result() {
        let ctx = egui::Context::default();
        let job = Job::spawn(&ctx, "adding", |progress| {
            for i in 0..3 {
                progress.line(format!("step {i}"));
            }
            Ok(42)
        });
        assert_eq!(wait(&job).unwrap(), 42);
        assert_eq!(job.tail(2), ["step 1", "step 2"]);
        assert_eq!(job.label(), "adding");
    }

    #[test]
    fn a_panicking_job_is_an_error() {
        let ctx = egui::Context::default();
        let job: Job<()> = Job::spawn(&ctx, "panicking", |_| panic!("a bug in the rigger"));
        let error = wait(&job).unwrap_err().to_string();
        assert_eq!(error, "the job stopped on a bug: a bug in the rigger");
    }

    #[test]
    fn a_job_can_be_asked_to_stop() {
        let ctx = egui::Context::default();
        let job: Job<()> = Job::spawn(&ctx, "waiting", |progress| {
            while !progress.cancelled() {
                std::thread::sleep(Duration::from_millis(1));
            }
            anyhow::bail!("stopped")
        });
        assert!(job.poll().is_none() && !job.cancelling());
        assert!(job.wait(Duration::from_millis(20)).is_none(), "still running");
        job.cancel();
        assert_eq!(job.wait(Duration::from_secs(10)).unwrap().unwrap_err().to_string(), "stopped");
    }
}

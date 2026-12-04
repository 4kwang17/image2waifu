//! Long work off the request threads: the layer split (minutes), the rig,
//! a persona draft, a voice design. One job at a time for the whole app:
//! they share the GPU, and a character's stages build on each other. A
//! page starts a job and then asks for its progress; the job's end is a
//! note for its character, shown on the next page.

use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// What a job's work gets: a progress line for the page, and whether the
/// user asked it to stop.
#[derive(Clone, Default)]
pub struct Progress {
    line: Arc<Mutex<String>>,
    cancel: Arc<AtomicBool>,
}

impl Progress {
    /// Sets the progress line.
    pub fn line(&self, line: impl Into<String>) {
        *lock(&self.line) = line.into();
    }

    /// The last progress line.
    pub fn last(&self) -> String {
        lock(&self.line).clone()
    }

    /// Whether the user asked the job to stop.
    pub fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    /// Asks the job to stop.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// How a job ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finished {
    /// The character it worked on.
    pub character: String,
    pub label: String,
    pub ok: bool,
    /// What to tell the user: what was made, or why not.
    pub message: String,
}

/// The job running now, for a page.
#[derive(Debug, Clone, PartialEq)]
pub struct Running {
    pub character: String,
    pub label: String,
    pub line: String,
    pub seconds: f64,
    pub stopping: bool,
}

struct Slot {
    character: String,
    label: String,
    started: Instant,
    progress: Progress,
}

#[derive(Default)]
struct State {
    running: Option<Slot>,
    /// Jobs ended so far: a page that saw a smaller number shows its
    /// character again.
    finished: u64,
    /// Ends not yet shown, oldest first.
    ended: Vec<Finished>,
}

#[derive(Clone, Default)]
pub struct Jobs {
    state: Arc<Mutex<State>>,
}

impl Jobs {
    /// Starts `work` for `character`, unless a job is running (then: what
    /// runs). `work` returns what to tell the user when it is done.
    pub fn start(
        &self,
        character: &str,
        label: &str,
        work: impl FnOnce(&Progress) -> anyhow::Result<String> + Send + 'static,
    ) -> Result<(), String> {
        let progress = Progress::default();
        {
            let mut state = lock(&self.state);
            if let Some(slot) = &state.running {
                return Err(format!("Wait for \"{}\" to finish, or stop it", slot.label));
            }
            state.running = Some(Slot {
                character: character.to_owned(),
                label: label.to_owned(),
                started: Instant::now(),
                progress: progress.clone(),
            });
        }
        let (state, character, label) = (self.state.clone(), character.to_owned(), label.to_owned());
        let spawned = std::thread::Builder::new().name("vts-web job".into()).spawn(move || {
            let result = panic::catch_unwind(AssertUnwindSafe(|| work(&progress)));
            let (ok, message) = match result {
                Ok(Ok(message)) => (true, message),
                Ok(Err(_)) if progress.cancelled() => (false, format!("Stopped: {label}")),
                // The whole chain: "cannot read X: No such file".
                Ok(Err(error)) => (false, format!("{error:#}")),
                Err(_) => (false, format!("{label} failed unexpectedly: see the terminal the app runs in")),
            };
            let mut state = lock(&state);
            state.running = None;
            state.finished += 1;
            state.ended.push(Finished { character, label, ok, message });
        });
        if let Err(error) = spawned {
            lock(&self.state).running = None;
            return Err(format!("cannot start the work: {error}"));
        }
        Ok(())
    }

    /// Tells `character`'s next page something that happened outside a
    /// job (a request that could not be carried out), as a job's end is
    /// told.
    pub fn report(&self, character: &str, label: &str, ok: bool, message: impl Into<String>) {
        let finished =
            Finished { character: character.to_owned(), label: label.to_owned(), ok, message: message.into() };
        lock(&self.state).ended.push(finished);
    }

    /// Asks the running job to stop; it ends when it notices.
    pub fn stop(&self) {
        if let Some(slot) = &lock(&self.state).running {
            slot.progress.cancel();
        }
    }

    pub fn running(&self) -> Option<Running> {
        lock(&self.state).running.as_ref().map(|slot| Running {
            character: slot.character.clone(),
            label: slot.label.clone(),
            line: slot.progress.last(),
            seconds: slot.started.elapsed().as_secs_f64(),
            stopping: slot.progress.cancelled(),
        })
    }

    /// How many jobs have ended.
    pub fn finished(&self) -> u64 {
        lock(&self.state).finished
    }

    /// The ends not shown yet for `character`, oldest first; they are
    /// shown once.
    pub fn take_ended(&self, character: &str) -> Vec<Finished> {
        let mut state = lock(&self.state);
        let (mine, rest) = std::mem::take(&mut state.ended).into_iter().partition(|f| f.character == character);
        state.ended = rest;
        mine
    }

    /// Waits until no job runs (tests, and the app's end).
    pub fn wait(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        while lock(&self.state).running.is_some() {
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;

    use super::*;

    #[test]
    fn one_job_runs_at_a_time_and_its_end_is_shown_once() {
        let jobs = Jobs::default();
        let (go, wait) = mpsc::channel::<()>();
        jobs.start("kemo", "Rig the layers", move |progress| {
            progress.line("reading the layers");
            wait.recv().ok();
            Ok("The rig is ready to check".to_owned())
        })
        .unwrap();
        let busy = jobs.start("luna", "Design the voice", |_| Ok(String::new())).unwrap_err();
        assert_eq!(busy, "Wait for \"Rig the layers\" to finish, or stop it");
        let running = loop {
            let running = jobs.running().unwrap();
            if !running.line.is_empty() {
                break running;
            }
        };
        assert_eq!(
            (running.character.as_str(), running.line.as_str(), running.stopping),
            ("kemo", "reading the layers", false)
        );
        go.send(()).unwrap();
        assert!(jobs.wait(Duration::from_secs(5)));
        assert_eq!((jobs.running(), jobs.finished()), (None, 1));
        assert!(jobs.take_ended("luna").is_empty());
        let ended = jobs.take_ended("kemo");
        assert_eq!(ended.len(), 1);
        assert!(ended[0].ok && ended[0].message == "The rig is ready to check");
        assert!(jobs.take_ended("kemo").is_empty(), "shown once");
    }

    #[test]
    fn a_job_that_fails_stops_or_panics_says_so() {
        let jobs = Jobs::default();
        jobs.start("a", "Draft", |_| Err(anyhow::anyhow!("no such file").context("cannot read the picture"))).unwrap();
        assert!(jobs.wait(Duration::from_secs(5)));
        let ended = jobs.take_ended("a");
        assert_eq!((ended[0].ok, ended[0].message.as_str()), (false, "cannot read the picture: no such file"));

        jobs.start("a", "Split", |progress| {
            while !progress.cancelled() {
                std::thread::sleep(Duration::from_millis(2));
            }
            anyhow::bail!("stopped")
        })
        .unwrap();
        jobs.stop();
        assert!(jobs.wait(Duration::from_secs(5)));
        assert_eq!(jobs.take_ended("a")[0].message, "Stopped: Split");

        let hook = panic::take_hook();
        panic::set_hook(Box::new(|_| {}));
        jobs.start("a", "Rig", |_| panic!("a bug")).unwrap();
        assert!(jobs.wait(Duration::from_secs(5)));
        panic::set_hook(hook);
        let ended = jobs.take_ended("a");
        assert!(!ended[0].ok && ended[0].message.starts_with("Rig failed unexpectedly"), "{ended:?}");
        assert_eq!(jobs.finished(), 3);
        jobs.start("a", "Again", |_| Ok(String::new())).unwrap();
        assert!(jobs.wait(Duration::from_secs(5)));
    }
}

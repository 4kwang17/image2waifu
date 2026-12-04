//! Running another program for a job: the layer split (See-through, in
//! Python until it is ported). The program is started directly with its
//! arguments, never through a shell, so a path is only ever a path. Its
//! output becomes the job's progress line by line (a line ends at `\n` or
//! at a progress bar's `\r` redraw); stopping the job ends its whole
//! process group, politely and then by force.

use std::collections::VecDeque;
use std::io::Read;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use anyhow::{Context as _, bail};

use crate::jobs::Progress;

/// How long a stopped program has to end before it is killed.
#[cfg_attr(not(unix), allow(dead_code, reason = "taskkill /F ends the tree at once"))]
const GRACE: Duration = Duration::from_secs(2);

/// How long the program's output may stay open after it exits (a child it
/// left behind holds the pipe) before what it left is stopped too.
const LINGER: Duration = Duration::from_secs(2);

/// A progress line is cut at this many bytes.
const LINE_LIMIT: usize = 4096;

/// The last lines kept for the error when the program fails.
const TAIL_LINES: usize = 8;

/// The last lines a program printed.
pub(crate) type Tail = Arc<Mutex<VecDeque<String>>>;

/// Runs `command` (called `what` in messages) to its end. An exit status
/// other than 0 is an error that carries the program's last lines.
pub fn run(mut command: Command, what: &str, progress: &Progress) -> anyhow::Result<()> {
    command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut command, 0);
    let child = command.spawn().with_context(|| format!("cannot start {what}"))?;
    let mut running = Running { child, ended: false };
    let tail: Tail = Arc::default();
    let (done, finished) = mpsc::channel();
    let mut readers = 0;
    if let Some(stdout) = running.child.stdout.take() {
        forward(stdout, progress.clone(), tail.clone(), done.clone(), says_how_far);
        readers += 1;
    }
    if let Some(stderr) = running.child.stderr.take() {
        forward(stderr, progress.clone(), tail.clone(), done.clone(), says_how_far);
        readers += 1;
    }
    drop(done);
    let status = loop {
        if let Some(status) = running.child.try_wait().with_context(|| format!("cannot wait for {what}"))? {
            break status;
        }
        if progress.cancelled() {
            running.stop();
            outputs_closed(&finished, readers, Duration::from_secs(1));
            bail!("stopped");
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    running.ended = true;
    if !outputs_closed(&finished, readers, LINGER) {
        running.stop();
        outputs_closed(&finished, readers, Duration::from_secs(1));
    }
    if !status.success() {
        let tail: Vec<String> = tail.lock().unwrap_or_else(|e| e.into_inner()).iter().cloned().collect();
        let said = if tail.is_empty() { String::new() } else { format!(". Its last lines: {}", tail.join(" / ")) };
        bail!("{what} failed ({status}){said}");
    }
    Ok(())
}

struct Running {
    child: Child,
    ended: bool,
}

impl Running {
    fn stop(&mut self) {
        stop_group(&mut self.child);
        self.ended = true;
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        if !self.ended {
            self.stop();
        }
    }
}

fn outputs_closed(finished: &mpsc::Receiver<()>, readers: usize, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    (0..readers).all(|_| finished.recv_timeout(deadline.saturating_duration_since(Instant::now())).is_ok())
}

/// Whether a line the program printed says how far it is, for the page to
/// show: not a library's warning, which Python prints as the file and
/// line, then the source line (`warnings.warn(`). A failure still quotes
/// every line.
fn says_how_far(line: &str) -> bool {
    let line = line.trim();
    !(line.contains("Warning:") || line.starts_with("warnings.warn(") || line.starts_with("warn("))
}

/// Reads `stream` to its end on a thread of its own: each line becomes
/// `progress`'s line (if `shows` says so) and joins `tail`; `done` hears of the end.
pub(crate) fn forward(
    mut stream: impl Read + Send + 'static,
    progress: Progress,
    tail: Tail,
    done: mpsc::Sender<()>,
    shows: fn(&str) -> bool,
) {
    std::thread::spawn(move || {
        let mut buffer = [0u8; 8192];
        let mut line = Vec::new();
        let send = |line: &mut Vec<u8>| {
            let text = String::from_utf8_lossy(line).trim_end().to_owned();
            if !text.trim().is_empty() {
                let mut tail = tail.lock().unwrap_or_else(|e| e.into_inner());
                if tail.len() == TAIL_LINES {
                    tail.pop_front();
                }
                tail.push_back(text.clone());
                drop(tail);
                if shows(&text) {
                    progress.line(text);
                }
            }
            line.clear();
        };
        loop {
            match stream.read(&mut buffer) {
                Ok(0) => break,
                Ok(n) => {
                    for &byte in &buffer[..n] {
                        if byte == b'\n' || byte == b'\r' {
                            send(&mut line);
                        } else if line.len() < LINE_LIMIT {
                            line.push(byte);
                        }
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(_) => break,
            }
        }
        send(&mut line);
        let _ = done.send(());
    });
}

/// Stops the program and everything in its process group: a polite
/// signal, [`GRACE`] for them to end, then by force.
fn stop_group(child: &mut Child) {
    #[cfg(unix)]
    {
        // The child leads its own process group (`process_group(0)`).
        let group = format!("-{}", child.id());
        let signal = |name: &str| {
            Command::new("kill")
                .args(["-s", name, "--", &group])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .is_ok_and(|s| s.success())
        };
        if signal("TERM") {
            let deadline = Instant::now() + GRACE;
            // Signal 0 succeeds while any process of the group is left;
            // reaping the child keeps it from counting as one.
            while Instant::now() < deadline && signal("0") {
                let _ = child.try_wait();
                std::thread::sleep(Duration::from_millis(50));
            }
            if signal("0") {
                signal("KILL");
            }
        }
    }
    #[cfg(windows)]
    {
        let _ = Command::new("taskkill").args(["/T", "/F", "/PID", &child.id().to_string()]).status();
    }
    let _ = child.kill();
    let _ = child.wait();
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn sh(script: &str) -> Command {
        let mut command = Command::new("sh");
        command.args(["-c", script]);
        command
    }

    #[test]
    fn a_librarys_warnings_are_not_progress() {
        let progress = Progress::default();
        let script = "echo 'loading the models'; echo '/x/torch/nn.py:12: UserWarning: this is slow' >&2; \
                      sleep 0.1; echo '  warnings.warn(' >&2; sleep 0.1; exit 3";
        let error = run(sh(script), "the split", &progress).unwrap_err().to_string();
        assert_eq!(progress.last(), "loading the models");
        assert!(error.contains("UserWarning: this is slow"), "{error}");
        assert!(says_how_far(" 45%|####      | 9/20 [00:12<00:14]"));
    }

    #[test]
    fn output_becomes_progress_and_a_failure_carries_its_last_lines() {
        let progress = Progress::default();
        run(sh("printf 'loading\\rstep 1/2\\rstep 2/2\\n'"), "the split", &progress).unwrap();
        assert_eq!(progress.last(), "step 2/2", "a progress bar's redraws are lines");
        let error = run(sh("echo reading; echo 'CUDA out of memory' >&2; exit 3"), "the split", &progress).unwrap_err();
        let text = error.to_string();
        assert!(text.starts_with("the split failed (exit status: 3). Its last lines: "), "{text}");
        assert!(text.contains("CUDA out of memory"), "{text}");
        let missing = run(Command::new("/no/such/program"), "the split", &progress).unwrap_err();
        assert_eq!(missing.to_string(), "cannot start the split");
    }

    /// Whether process `pid` still runs (a zombie waiting to be reaped
    /// does not).
    fn alive(pid: &str) -> bool {
        std::fs::read_to_string(format!("/proc/{pid}/stat"))
            .is_ok_and(|stat| stat.rsplit_once(')').is_some_and(|(_, rest)| !rest.trim_start().starts_with('Z')))
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn stopping_ends_the_program_and_what_it_started() {
        let progress = Progress::default();
        let watcher = progress.clone();
        let thread = std::thread::spawn(move || run(sh("sleep 60 & echo child $!; wait"), "the split", &watcher));
        let started = Instant::now();
        let pid = loop {
            if let Some(pid) = progress.last().strip_prefix("child ") {
                break pid.to_owned();
            }
            assert!(started.elapsed() < Duration::from_secs(10), "the program never spoke");
            std::thread::sleep(Duration::from_millis(10));
        };
        assert!(alive(&pid));
        progress.cancel();
        let error = thread.join().unwrap().unwrap_err();
        assert_eq!(error.to_string(), "stopped");
        assert!(started.elapsed() < Duration::from_secs(8), "stopped promptly");
        assert!(!alive(&pid), "the child it started is gone too");
    }
}

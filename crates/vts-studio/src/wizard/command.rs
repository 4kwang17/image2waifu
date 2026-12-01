//! The layer split command: a temporary bridge to the Python layer split
//! (See-through) until it runs on candle (`docs/design/app.md` 3.3). The
//! user sets the command line once; the wizard runs it through the system
//! shell, in the project folder, only when the user presses Run.

use std::io::Read;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context as _, bail};

use super::jobs::Progress;

/// How long a stopped command's processes have to end after the polite
/// signal before they are killed.
#[cfg_attr(not(unix), allow(dead_code, reason = "taskkill /F ends the tree at once"))]
const GRACE: Duration = Duration::from_secs(2);

/// How long output may keep coming after the command itself exited (from
/// processes it left running) before those are stopped too.
const LINGER: Duration = Duration::from_secs(2);

/// The longest output line forwarded, in bytes; the rest of it is dropped.
const LINE_LIMIT: usize = 4096;

/// The command line with `{picture}` and `{out}` replaced, in one pass over
/// the template, so text put in for one placeholder is never read again (a
/// folder named `{out}` stays a name). With `sh` they become the paths,
/// each quoted as one word; with `cmd`, which expands `%VAR%` even inside
/// quotes and has no quoting a path can be trusted to, they become
/// `"%VTS_PICTURE%"` and `"%VTS_OUT%"`, which the environment fills in.
pub fn expand(template: &str, picture: &Path, out: &Path) -> String {
    let (picture, out) = if cfg!(windows) {
        ("\"%VTS_PICTURE%\"".to_owned(), "\"%VTS_OUT%\"".to_owned())
    } else {
        (quote(picture), quote(out))
    };
    let mut line = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(at) = rest.find('{') {
        line.push_str(&rest[..at]);
        let tail = &rest[at..];
        if let Some(after) = tail.strip_prefix("{picture}") {
            line.push_str(&picture);
            rest = after;
        } else if let Some(after) = tail.strip_prefix("{out}") {
            line.push_str(&out);
            rest = after;
        } else {
            line.push('{');
            rest = &tail[1..];
        }
    }
    line.push_str(rest);
    line
}

/// `path` as one `sh` word: in single quotes, inside which `sh` expands
/// nothing (a quote inside closes, escapes and reopens them).
fn quote(path: &Path) -> String {
    format!("'{}'", path.display().to_string().replace('\'', r"'\''"))
}

/// Runs `template` for `picture` with output folder `out` (created first),
/// in `cwd`, sending its output lines to `progress`; `VTS_PICTURE` and
/// `VTS_OUT` hold the two paths too, made absolute (the command runs in
/// `cwd`). Ends with an error when the command fails or the user stops it,
/// which stops its whole process group, so a script's children stop too:
/// politely, then by force after [`GRACE`]. The same happens if the job
/// ends any other way while the command runs.
pub fn run(template: &str, picture: &Path, out: &Path, cwd: &Path, progress: &Progress) -> anyhow::Result<()> {
    let picture = std::path::absolute(picture).with_context(|| format!("cannot find {}", picture.display()))?;
    let out = std::path::absolute(out).with_context(|| format!("cannot find {}", out.display()))?;
    std::fs::create_dir_all(&out).with_context(|| format!("cannot create {}", out.display()))?;
    let line = expand(template, &picture, &out);
    progress.line(format!("$ {line}"));
    let mut command = shell(&line);
    command
        .current_dir(cwd)
        .env("VTS_PICTURE", &picture)
        .env("VTS_OUT", &out)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut command, 0);
    let child = command.spawn().with_context(|| format!("cannot start {line}"))?;
    let mut running = Running { child, ended: false };
    let (done, finished) = mpsc::channel();
    let mut readers = 0;
    if let Some(stdout) = running.child.stdout.take() {
        forward(stdout, progress.clone(), done.clone());
        readers += 1;
    }
    if let Some(stderr) = running.child.stderr.take() {
        forward(stderr, progress.clone(), done.clone());
        readers += 1;
    }
    drop(done);
    let status = loop {
        if let Some(status) = running.child.try_wait().context("cannot wait for the command")? {
            break status;
        }
        if progress.cancelled() {
            running.stop();
            // A process that escaped the group may hold the output open:
            // do not wait for it.
            outputs_closed(&finished, readers, Duration::from_secs(1));
            bail!("stopped");
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    running.ended = true;
    if !outputs_closed(&finished, readers, LINGER) {
        // Processes the command left behind still write: end them too.
        running.stop();
        outputs_closed(&finished, readers, Duration::from_secs(1));
    }
    if !status.success() {
        bail!("the layer split command failed ({status})");
    }
    Ok(())
}

/// The running command, stopped with its process group when dropped before
/// it ended (the job failed or panicked meanwhile).
struct Running {
    child: Child,
    ended: bool,
}

impl Running {
    /// Stops the command and everything in its process group.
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

/// Whether all `readers` reported their stream closed within `timeout`.
fn outputs_closed(finished: &mpsc::Receiver<()>, readers: usize, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    (0..readers).all(|_| finished.recv_timeout(deadline.saturating_duration_since(Instant::now())).is_ok())
}

#[cfg(not(windows))]
fn shell(line: &str) -> Command {
    let mut command = Command::new("sh");
    command.arg("-c").arg(line);
    command
}

/// `cmd /D /S /C "<line>"`: with `/S`, cmd strips exactly the outer quotes
/// and runs the rest as it is; `raw_arg` keeps Rust from escaping the
/// line's quotes the MSVC way (`\"`), which cmd does not read. `/D` skips
/// AutoRun commands.
#[cfg(windows)]
fn shell(line: &str) -> Command {
    use std::os::windows::process::CommandExt as _;
    let mut command = Command::new("cmd");
    command.raw_arg(format!("/D /S /C \"{line}\""));
    command
}

/// Sends each line `stream` prints to `progress`, on a thread of its own,
/// and says on `done` when the stream closes. Lines end at `\n` or `\r`,
/// so a progress bar's redraws show as they come; bytes that are not UTF-8
/// are replaced, and the stream is read to its end whatever it holds.
fn forward(mut stream: impl Read + Send + 'static, progress: Progress, done: mpsc::Sender<()>) {
    std::thread::spawn(move || {
        let mut buffer = [0u8; 8192];
        let mut line = Vec::new();
        loop {
            match stream.read(&mut buffer) {
                Ok(0) => break,
                Ok(n) => {
                    for &byte in &buffer[..n] {
                        if byte == b'\n' || byte == b'\r' {
                            send_line(&mut line, &progress);
                        } else if line.len() < LINE_LIMIT {
                            line.push(byte);
                        }
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(_) => break,
            }
        }
        send_line(&mut line, &progress);
        let _ = done.send(());
    });
}

fn send_line(line: &mut Vec<u8>, progress: &Progress) {
    let text = String::from_utf8_lossy(line);
    let text = text.trim_end();
    if !text.trim().is_empty() {
        progress.line(text.to_owned());
    }
    line.clear();
}

/// Stops the command and everything in its process group: a polite signal,
/// [`GRACE`] for them to end, then by force.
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
            // reaping the shell keeps it from counting as one.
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

#[cfg(test)]
mod tests {
    use eframe::egui;

    use super::super::jobs::Job;
    use super::*;

    #[cfg(unix)]
    #[test]
    fn paths_are_quoted_for_the_shell() {
        let line = expand("split --in {picture} --out {out}", Path::new("/a b/it's.png"), Path::new("/o"));
        assert_eq!(line, r"split --in '/a b/it'\''s.png' --out '/o'");
        assert_eq!(expand("{nothing} {picture", Path::new("/p"), Path::new("/o")), "{nothing} {picture");
    }

    #[cfg(unix)]
    #[test]
    fn a_placeholder_inside_a_path_is_not_expanded_again() {
        let root = Path::new("/p/{out}$(touch INJECTED)'x");
        let line = expand("echo {picture} {out}", &root.join("picture.png"), &root.join("seethrough"));
        assert_eq!(
            line,
            r"echo '/p/{out}$(touch INJECTED)'\''x/picture.png' '/p/{out}$(touch INJECTED)'\''x/seethrough'"
        );
    }

    fn wait<T: Send + 'static>(job: &Job<T>) -> anyhow::Result<T> {
        job.wait(Duration::from_secs(20)).expect("the command did not end")
    }

    /// Whether process `pid` still runs (a zombie waiting to be reaped
    /// does not).
    fn alive(pid: &str) -> bool {
        std::fs::read_to_string(format!("/proc/{pid}/stat"))
            .is_ok_and(|stat| stat.rsplit_once(')').is_some_and(|(_, rest)| !rest.trim_start().starts_with('Z')))
    }

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("vts-studio-command-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Runs `template` in `dir` (picture `dir/picture.png`, output
    /// `dir/out`) as a job.
    fn job(ctx: &egui::Context, dir: &Path, template: &str) -> Job<()> {
        let (template, dir) = (template.to_owned(), dir.to_owned());
        Job::spawn(ctx, "split", move |progress| {
            run(&template, &dir.join("picture.png"), &dir.join("out"), &dir, progress)
        })
    }

    #[cfg(unix)]
    #[test]
    fn a_command_runs_in_the_project_with_its_output_forwarded() {
        let dir = scratch("runs");
        let ctx = egui::Context::default();
        let (picture, out, cwd) = (dir.join("picture.png"), dir.join("out dir"), dir.clone());
        let split = Job::spawn(&ctx, "split", move |progress| {
            run(
                // The placeholders come quoted: no quotes around them.
                r#"echo picture={picture}; printf '10%%\r50%%\r100%%\n'; touch {out}/done; echo "$VTS_OUT" >&2; pwd"#,
                &picture,
                &out,
                &cwd,
                progress,
            )
        });
        wait(&split).unwrap();
        assert!(dir.join("out dir/done").is_file(), "the output folder was created and given");
        let log = split.tail(10).join("\n");
        assert!(log.contains(&format!("picture={}", dir.join("picture.png").display())), "{log}");
        assert!(log.contains("\n50%\n100%"), "each redraw of a progress line: {log}");
        assert!(log.contains(&dir.join("out dir").display().to_string()), "{log}");
        assert!(log.ends_with(&dir.display().to_string()) || log.contains(&format!("\n{}", dir.display())), "{log}");

        let failing = job(&ctx, &dir, "exit 3");
        assert!(wait(&failing).unwrap_err().to_string().contains("failed"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A project folder named like a placeholder and a command
    /// substitution runs nothing but the command.
    #[cfg(unix)]
    #[test]
    fn a_folder_name_cannot_inject_a_command() {
        let base = scratch("inject");
        let dir = base.join("{out}$(touch INJECTED)'; touch INJECTED2; '");
        std::fs::create_dir_all(&dir).unwrap();
        let ctx = egui::Context::default();
        let echo = job(&ctx, &dir, "echo {picture} {out} > /dev/null; ls {out} > /dev/null");
        wait(&echo).unwrap();
        for injected in ["INJECTED", "INJECTED2"] {
            assert!(!dir.join(injected).exists() && !base.join(injected).exists(), "{injected} was created");
        }
        std::fs::remove_dir_all(&base).unwrap();
    }

    /// A project opened by a relative path: the command runs in the
    /// project, where the picture's path relative to this process would
    /// point elsewhere.
    #[cfg(unix)]
    #[test]
    fn the_paths_are_absolute_where_the_command_runs() {
        // Below the package (the tests' working folder), in the gitignored
        // workspace, so a path relative to it means something.
        let relative = Path::new("../../workspace/out/app").join(format!("command-{}", std::process::id()));
        let dir = std::env::current_dir().unwrap().join(&relative);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("picture.png"), "png").unwrap();
        let ctx = egui::Context::default();
        let (picture, out, cwd) = (relative.join("picture.png"), relative.join("out"), dir.clone());
        let cat = Job::spawn(&ctx, "split", move |progress| {
            run(r#"cat {picture} && test "$VTS_OUT" = {out}"#, &picture, &out, &cwd, progress)
        });
        wait(&cat).unwrap();
        assert!(cat.tail(5).iter().any(|l| l == "png"), "{:?}", cat.tail(5));
        assert!(dir.join("out").is_dir());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn progress_shows_while_a_bar_redraws_and_any_bytes_pass() {
        let dir = scratch("progress");
        let ctx = egui::Context::default();
        let bar = job(&ctx, &dir, r"printf ' 10%%\r'; sleep 1; printf ' 50%%\r'; sleep 1; printf '100%%\n'");
        std::thread::sleep(Duration::from_millis(1500));
        assert_eq!(bar.tail(1), [" 50%"], "the redraw shows before the line ends");
        wait(&bar).unwrap();
        assert_eq!(bar.tail(1), ["100%"]);

        // Not UTF-8, then a megabyte without a line end: read to the end.
        let bytes = job(&ctx, &dir, r"printf '\377\376\n'; head -c 1000000 /dev/zero | tr '\0' a; echo; echo end");
        wait(&bytes).unwrap();
        let tail = bytes.tail(3);
        assert_eq!(tail[0], "\u{fffd}\u{fffd}");
        assert_eq!(tail[1].len(), LINE_LIMIT, "a long line is cut");
        assert_eq!(tail[2], "end");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn stop_ends_the_whole_group_even_what_ignores_the_signal() {
        let dir = scratch("stop");
        let ctx = egui::Context::default();
        let slow = job(&ctx, &dir, "sleep 30; touch late");
        std::thread::sleep(Duration::from_millis(300));
        let started = Instant::now();
        slow.cancel();
        assert_eq!(wait(&slow).unwrap_err().to_string(), "stopped");
        assert!(started.elapsed() < Duration::from_secs(2), "{:?}", started.elapsed());

        let stubborn = job(&ctx, &dir, "trap '' TERM; sleep 8 & echo $! > {out}/pid; wait; touch late");
        std::thread::sleep(Duration::from_millis(500));
        let pid = std::fs::read_to_string(dir.join("out/pid")).unwrap().trim().to_owned();
        let started = Instant::now();
        stubborn.cancel();
        assert_eq!(wait(&stubborn).unwrap_err().to_string(), "stopped");
        assert!(started.elapsed() < GRACE + Duration::from_secs(2), "{:?}", started.elapsed());
        assert!(!alive(&pid), "the child ignoring TERM was killed");
        std::thread::sleep(Duration::from_millis(200));
        assert!(!dir.join("late").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A command that leaves a process holding its output open: the run
    /// ends soon after the command does, and the leftover is stopped.
    #[cfg(unix)]
    #[test]
    fn processes_left_behind_do_not_hold_the_run() {
        let dir = scratch("linger");
        let ctx = egui::Context::default();
        let started = Instant::now();
        let linger = job(&ctx, &dir, "sleep 30 & echo $! > {out}/pid; echo done");
        wait(&linger).unwrap();
        assert!(started.elapsed() < LINGER + Duration::from_secs(3), "{:?}", started.elapsed());
        let pid = std::fs::read_to_string(dir.join("out/pid")).unwrap().trim().to_owned();
        assert!(!alive(&pid), "the leftover was stopped");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

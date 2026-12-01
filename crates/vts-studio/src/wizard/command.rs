//! The layer split command: a temporary bridge to the Python layer split
//! (See-through) until it runs on candle (`docs/design/app.md` 3.3). The
//! user sets the command line once; the wizard runs it through the system
//! shell, in the project folder, only when the user presses Run.

use std::io::{BufRead as _, BufReader, Read};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use anyhow::{Context as _, bail};

use super::jobs::Progress;

/// The command line with `{picture}` and `{out}` replaced by the picture's
/// path and the output folder, each quoted for the shell it runs in.
pub fn expand(template: &str, picture: &Path, out: &Path) -> String {
    template.replace("{picture}", &quote(picture)).replace("{out}", &quote(out))
}

/// `path` as one shell word: single quotes for `sh` (a quote inside closes,
/// escapes and reopens them), double quotes for `cmd`.
fn quote(path: &Path) -> String {
    let text = path.display().to_string();
    if cfg!(windows) { format!("\"{text}\"") } else { format!("'{}'", text.replace('\'', r"'\''")) }
}

/// Runs `template` for `picture` with output folder `out` (created first),
/// in `cwd`, sending its output lines to `progress`; `VTS_PICTURE` and
/// `VTS_OUT` hold the two paths too. Ends with an error when the command
/// fails or the user stops it (which stops the whole process group, so a
/// script's children stop too).
pub fn run(template: &str, picture: &Path, out: &Path, cwd: &Path, progress: &Progress) -> anyhow::Result<()> {
    std::fs::create_dir_all(out).with_context(|| format!("cannot create {}", out.display()))?;
    let line = expand(template, picture, out);
    progress.line(format!("$ {line}"));
    let mut command = shell(&line);
    command
        .current_dir(cwd)
        .env("VTS_PICTURE", picture)
        .env("VTS_OUT", out)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut command, 0);
    let mut child = command.spawn().with_context(|| format!("cannot start {line}"))?;
    let readers = [
        child.stdout.take().map(|s| forward(Box::new(s), progress.clone())),
        child.stderr.take().map(|s| forward(Box::new(s), progress.clone())),
    ];
    let status = loop {
        if let Some(status) = child.try_wait().context("cannot wait for the command")? {
            break status;
        }
        if progress.cancelled() {
            stop(&mut child);
            for reader in readers.into_iter().flatten() {
                let _ = reader.join();
            }
            bail!("stopped");
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    for reader in readers.into_iter().flatten() {
        let _ = reader.join();
    }
    if !status.success() {
        bail!("the layer split command failed ({status})");
    }
    Ok(())
}

fn shell(line: &str) -> Command {
    if cfg!(windows) {
        let mut command = Command::new("cmd");
        command.arg("/C").arg(line);
        command
    } else {
        let mut command = Command::new("sh");
        command.arg("-c").arg(line);
        command
    }
}

/// Sends each line `stream` prints to `progress`, on a thread of its own.
fn forward(stream: Box<dyn Read + Send>, progress: Progress) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        for line in BufReader::new(stream).lines().map_while(Result::ok) {
            // Progress bars redraw with carriage returns: keep the last.
            let line = line.rsplit('\r').find(|part| !part.trim().is_empty()).unwrap_or_default().to_owned();
            if !line.is_empty() {
                progress.line(line);
            }
        }
    })
}

/// Stops the command and everything it started.
fn stop(child: &mut Child) {
    #[cfg(unix)]
    {
        // The child leads its own process group (`process_group(0)`).
        let group = format!("-{}", child.id());
        let _ = Command::new("kill").args(["-TERM", "--", &group]).status();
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
    use std::time::Instant;

    use eframe::egui;

    use super::super::jobs::Job;
    use super::*;

    #[cfg(unix)]
    #[test]
    fn paths_are_quoted_for_the_shell() {
        let line = expand("split --in {picture} --out {out}", Path::new("/a b/it's.png"), Path::new("/o"));
        assert_eq!(line, r"split --in '/a b/it'\''s.png' --out '/o'");
    }

    fn wait<T: Send + 'static>(job: &Job<T>) -> anyhow::Result<T> {
        let start = Instant::now();
        loop {
            if let Some(result) = job.poll() {
                return result;
            }
            assert!(start.elapsed() < Duration::from_secs(20), "the command did not end");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_command_runs_in_the_project_with_its_output_forwarded() {
        let dir = std::env::temp_dir().join(format!("vts-studio-command-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let ctx = egui::Context::default();
        let (picture, out, cwd) = (dir.join("picture.png"), dir.join("out dir"), dir.clone());
        let job = Job::spawn(&ctx, "split", move |progress| {
            run(
                // The placeholders come quoted: no quotes around them.
                r#"echo picture={picture}; printf '10%%\r50%%\r100%%\n'; touch {out}/done; echo "$VTS_OUT" >&2; pwd"#,
                &picture,
                &out,
                &cwd,
                progress,
            )
        });
        wait(&job).unwrap();
        assert!(dir.join("out dir/done").is_file(), "the output folder was created and given");
        let log = job.tail(10).join("\n");
        assert!(log.contains(&format!("picture={}", dir.join("picture.png").display())), "{log}");
        assert!(log.contains("\n100%"), "only the last redraw of a progress line: {log}");
        assert!(log.contains(&dir.join("out dir").display().to_string()), "{log}");
        assert!(log.ends_with(&dir.display().to_string()) || log.contains(&format!("\n{}", dir.display())), "{log}");

        let failing = Job::spawn(&ctx, "fail", {
            let (picture, out, cwd) = (dir.join("p.png"), dir.join("o"), dir.clone());
            move |progress| run("exit 3", &picture, &out, &cwd, progress)
        });
        assert!(wait(&failing).unwrap_err().to_string().contains("failed"));

        let slow = Job::spawn(&ctx, "slow", {
            let (picture, out, cwd) = (dir.join("p.png"), dir.join("o"), dir.clone());
            move |progress| run("sleep 30; touch late", &picture, &out, &cwd, progress)
        });
        std::thread::sleep(Duration::from_millis(300));
        let started = Instant::now();
        slow.cancel();
        assert_eq!(wait(&slow).unwrap_err().to_string(), "stopped");
        assert!(started.elapsed() < Duration::from_secs(5));
        std::thread::sleep(Duration::from_millis(200));
        assert!(!dir.join("late").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

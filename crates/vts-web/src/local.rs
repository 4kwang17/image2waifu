//! A language model run on this computer: a GGUF model from Hugging Face
//! (or a file already here) served by llama.cpp's `llama-server`, which
//! the app starts and stops itself. The server downloads the model on its
//! first start (`-hf`), listens on a free local port and speaks the same
//! API as any other server the app talks to.
//!
//! The server is started directly with its arguments, never through a
//! shell, and in the app's own process group: stopping the app from its
//! terminal stops the model too.

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, MutexGuard, mpsc};
use std::time::{Duration, Instant};

use anyhow::{Context as _, bail};

use crate::jobs::Progress;
use crate::process;

/// How often the server is looked at while it starts and runs.
const LOOK: Duration = Duration::from_millis(300);

/// The context the model is given, in tokens: a persona draft with its
/// picture, or a conversation's recent turns.
const CONTEXT: &str = "8192";

/// Models that read pictures and run with llama.cpp, to start from, with
/// about how much graphics memory each takes while it runs.
pub const SUGGESTED: [(&str, &str); 4] = [
    ("Qwen/Qwen3-VL-8B-Instruct-GGUF", "about 7 GB"),
    ("Qwen/Qwen3-VL-4B-Instruct-GGUF", "about 4 GB"),
    ("ggml-org/gemma-3-4b-it-GGUF", "about 4 GB"),
    ("Qwen/Qwen3-VL-2B-Instruct-GGUF", "about 2.5 GB"),
];

/// The model to start with on a graphics card with `gpu_mib` of memory
/// (none: the processor): the largest that leaves the voice its 3 GB.
pub fn suggested_for(gpu_mib: Option<u32>) -> &'static str {
    match gpu_mib {
        Some(mib) if mib >= 11_000 => SUGGESTED[0].0,
        Some(mib) if mib >= 7_000 => SUGGESTED[1].0,
        _ => SUGGESTED[3].0,
    }
}

/// The model to run: a Hugging Face repository of GGUF files, or a GGUF
/// file on this computer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Model {
    /// `owner/name`, or `owner/name:quant` for one of its sizes.
    Repo(String),
    /// The model's file and, beside it, the file that reads pictures.
    File { model: PathBuf, mmproj: Option<PathBuf> },
}

impl Model {
    /// Reads what the user wrote: a repository's name or its page's
    /// address, or the whole path of a `.gguf` file.
    pub fn parse(text: &str) -> Result<Self, String> {
        let text = text.trim();
        if text.is_empty() {
            return Err("choose a model".to_owned());
        }
        if text.to_ascii_lowercase().ends_with(".gguf") && !text.starts_with("http") {
            let path = match text.strip_prefix("~/") {
                Some(rest) => crate::settings::home().unwrap_or_default().join(rest),
                None => PathBuf::from(text),
            };
            if !path.is_absolute() {
                return Err("write the whole path of the .gguf file, from the top".to_owned());
            }
            if !path.is_file() {
                return Err(format!("there is no file at {}", path.display()));
            }
            let mmproj = mmproj_beside(&path);
            return Ok(Self::File { model: path, mmproj });
        }
        let name = ["https://huggingface.co/", "http://huggingface.co/", "huggingface.co/", "hf.co/"]
            .iter()
            .find_map(|prefix| text.strip_prefix(prefix))
            .unwrap_or(text)
            .trim_end_matches('/');
        let (repo, quant) = match name.split_once(':') {
            Some((repo, quant)) => (repo, Some(quant)),
            None => (name, None),
        };
        let word = |part: &str| {
            !part.is_empty()
                && !part.starts_with(['-', '.'])
                && part.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        };
        let named = matches!(repo.split('/').collect::<Vec<_>>()[..], [owner, model] if word(owner) && word(model));
        if !named || !quant.is_none_or(word) {
            return Err(
                "a Hugging Face model is named owner/name, such as Qwen/Qwen3-VL-8B-Instruct-GGUF (or write the path of a .gguf file)"
                    .to_owned(),
            );
        }
        Ok(Self::Repo(name.to_owned()))
    }

    /// The name the server offers the model under.
    pub fn alias(&self) -> String {
        match self {
            Self::Repo(name) => name.clone(),
            Self::File { model, .. } => {
                model.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "model".to_owned())
            }
        }
    }

    fn arguments(&self) -> Vec<String> {
        match self {
            Self::Repo(name) => vec!["-hf".to_owned(), name.clone()],
            Self::File { model, mmproj } => {
                let mut arguments = vec!["-m".to_owned(), model.display().to_string()];
                if let Some(mmproj) = mmproj {
                    arguments.extend(["--mmproj".to_owned(), mmproj.display().to_string()]);
                }
                arguments
            }
        }
    }
}

/// The file that lets a model read pictures, kept beside it under a name
/// that starts with `mmproj`.
fn mmproj_beside(model: &Path) -> Option<PathBuf> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(model.parent()?)
        .ok()?
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|path| {
            let name = path.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
            name.starts_with("mmproj") && name.ends_with(".gguf")
        })
        .collect();
    found.sort();
    found.into_iter().next()
}

/// `llama-server` and the folders its libraries are in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Program {
    pub path: PathBuf,
    pub libraries: Vec<PathBuf>,
}

impl Program {
    /// The program at `path`: a release unpacked as it comes keeps its
    /// libraries beside the program, and the CUDA ones in a `cudart…`
    /// folder beside that.
    pub fn at(path: &Path) -> Result<Self, String> {
        if !path.is_file() {
            return Err(format!("there is no program at {}", path.display()));
        }
        let mut libraries = Vec::new();
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            libraries.push(dir.to_owned());
            if let Some(entries) = dir.parent().and_then(|above| std::fs::read_dir(above).ok()) {
                let mut beside: Vec<PathBuf> = entries
                    .filter_map(|entry| Some(entry.ok()?.path()))
                    .filter(|p| p.is_dir() && p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("cudart")))
                    .collect();
                beside.sort();
                libraries.extend(beside);
            }
        }
        Ok(Self { path: path.to_owned(), libraries })
    }

    fn command(&self, model: &Model, port: u16) -> Command {
        let mut command = Command::new(&self.path);
        command.args(model.arguments());
        command.args(["--alias", &model.alias(), "-ngl", "99", "-c", CONTEXT, "--jinja"]);
        command.args(["--host", "127.0.0.1", "--port", &port.to_string()]);
        let variable = if cfg!(windows) {
            "PATH"
        } else if cfg!(target_os = "macos") {
            "DYLD_LIBRARY_PATH"
        } else {
            "LD_LIBRARY_PATH"
        };
        let mut folders = self.libraries.clone();
        folders.extend(std::env::var_os(variable).iter().flat_map(std::env::split_paths));
        if let Ok(joined) = std::env::join_paths(folders) {
            command.env(variable, joined);
        }
        command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        command
    }
}

/// How the local model is, for a page.
#[derive(Debug, Clone, PartialEq)]
pub enum Status {
    Stopped,
    /// Downloading or loading; `line` is the server's last word on it.
    Starting {
        model: String,
        line: String,
        seconds: f64,
    },
    /// Answering at `base_url`.
    Ready {
        model: String,
        base_url: String,
    },
    /// It ended, or never started; `why` carries its last lines.
    Failed {
        model: String,
        why: String,
    },
}

impl Status {
    /// One word for a script to tell a change by.
    pub fn word(&self) -> &'static str {
        match self {
            Self::Stopped => "stopped",
            Self::Starting { .. } => "starting",
            Self::Ready { .. } => "ready",
            Self::Failed { .. } => "failed",
        }
    }
}

enum State {
    Stopped,
    Starting { since: Instant },
    Ready { port: u16 },
    Failed(String),
}

struct Inner {
    state: State,
    model: String,
    child: Option<Child>,
    /// What the server prints, the last line of it.
    said: Progress,
    /// Counts starts and stops: a watcher of an older run ends.
    run: u64,
}

impl Inner {
    fn end(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        self.end();
    }
}

/// The one local model the app runs.
#[derive(Clone)]
pub struct LocalLlm {
    inner: Arc<Mutex<Inner>>,
}

impl Default for LocalLlm {
    fn default() -> Self {
        let inner =
            Inner { state: State::Stopped, model: String::new(), child: None, said: Progress::default(), run: 0 };
        Self { inner: Arc::new(Mutex::new(inner)) }
    }
}

fn lock(inner: &Mutex<Inner>) -> MutexGuard<'_, Inner> {
    inner.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether a line the server printed says how far it is: not its note of
/// the app asking whether it is ready.
fn says_how_far(line: &str) -> bool {
    !line.contains("/health")
}

/// A port nothing listens on now.
fn free_port() -> anyhow::Result<u16> {
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).context("cannot find a free port")?;
    Ok(listener.local_addr()?.port())
}

/// Whether the server on `port` says its model is loaded.
fn answers(port: u16) -> bool {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(2)))
        .http_status_as_error(false)
        .build()
        .into();
    agent.get(&format!("http://127.0.0.1:{port}/health")).call().is_ok_and(|answer| answer.status().as_u16() == 200)
}

impl LocalLlm {
    /// Starts `model` with `program`, unless it is starting or running
    /// already; another model running is stopped first.
    pub fn start(&self, program: &Program, model: &Model) -> anyhow::Result<()> {
        let alias = model.alias();
        let mut inner = lock(&self.inner);
        if inner.model == alias && matches!(inner.state, State::Starting { .. } | State::Ready { .. }) {
            return Ok(());
        }
        inner.end();
        inner.run += 1;
        inner.model = alias;
        inner.said = Progress::default();
        let started = free_port().and_then(|port| {
            let child = program
                .command(model, port)
                .spawn()
                .with_context(|| format!("cannot start {}", program.path.display()))?;
            Ok((port, child))
        });
        let (port, mut child) = match started {
            Ok(started) => started,
            Err(error) => {
                inner.state = State::Failed(format!("{error:#}"));
                return Err(error);
            }
        };
        let tail = process::Tail::default();
        let (done, _) = mpsc::channel();
        if let Some(stdout) = child.stdout.take() {
            process::forward(stdout, inner.said.clone(), tail.clone(), done.clone(), says_how_far);
        }
        if let Some(stderr) = child.stderr.take() {
            process::forward(stderr, inner.said.clone(), tail.clone(), done, says_how_far);
        }
        inner.child = Some(child);
        inner.state = State::Starting { since: Instant::now() };
        let (shared, run) = (self.inner.clone(), inner.run);
        drop(inner);
        std::thread::Builder::new()
            .name("vts-web local model".into())
            .spawn(move || watch(&shared, run, port, &tail))
            .context("cannot watch the model's server")?;
        Ok(())
    }

    /// Stops the model and frees its memory.
    pub fn stop(&self) {
        let mut inner = lock(&self.inner);
        inner.run += 1;
        inner.end();
        inner.state = State::Stopped;
    }

    pub fn status(&self) -> Status {
        let inner = lock(&self.inner);
        let model = inner.model.clone();
        match &inner.state {
            State::Stopped => Status::Stopped,
            State::Starting { since, .. } => {
                Status::Starting { model, line: inner.said.last(), seconds: since.elapsed().as_secs_f64() }
            }
            State::Ready { port } => Status::Ready { model, base_url: format!("http://127.0.0.1:{port}/v1") },
            State::Failed(why) => Status::Failed { model, why: why.clone() },
        }
    }

    /// Waits for the model that is starting, telling `progress` how far it
    /// is: the address it answers at.
    pub fn wait_ready(&self, progress: &Progress) -> anyhow::Result<String> {
        loop {
            match self.status() {
                Status::Ready { base_url, .. } => return Ok(base_url),
                Status::Failed { why, .. } => bail!("the language model did not start: {why}"),
                Status::Stopped => bail!("the language model was stopped"),
                Status::Starting { model, line, .. } => {
                    let line = if line.is_empty() { "starting".to_owned() } else { line };
                    progress.line(format!("Getting {model} ready: {line}"));
                }
            }
            if progress.cancelled() {
                bail!("stopped");
            }
            std::thread::sleep(LOOK);
        }
    }
}

/// Follows run `run` of the server: ready once it answers, failed when it
/// ends by itself.
fn watch(shared: &Mutex<Inner>, run: u64, port: u16, tail: &process::Tail) {
    loop {
        std::thread::sleep(LOOK);
        let mut inner = lock(shared);
        if inner.run != run {
            return;
        }
        let ended = match inner.child.as_mut().map(Child::try_wait) {
            Some(Ok(None)) => None,
            Some(Ok(Some(status))) => Some(status.to_string()),
            Some(Err(error)) => Some(error.to_string()),
            None => return,
        };
        if let Some(status) = ended {
            inner.child = None;
            let said: Vec<String> = tail.lock().unwrap_or_else(|e| e.into_inner()).iter().cloned().collect();
            let said = if said.is_empty() { String::new() } else { format!(". Its last lines: {}", said.join(" / ")) };
            // The usual reason, in plain words before the server's own.
            let why = if said.to_ascii_lowercase().contains("out of memory") {
                "the graphics card ran out of memory: choose a smaller model in Setup, or close what else uses the card. llama-server ended"
            } else {
                "llama-server ended"
            };
            inner.state = State::Failed(format!("{why} ({status}){said}"));
            return;
        }
        if matches!(inner.state, State::Starting { .. }) {
            drop(inner);
            // Asked without the lock: a page's look does not wait for it.
            if answers(port) {
                let mut inner = lock(shared);
                if inner.run == run && matches!(inner.state, State::Starting { .. }) {
                    inner.state = State::Ready { port };
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_is_a_repository_or_a_file() {
        let repo = |text: &str| Model::parse(text).map(|m| m.alias());
        assert_eq!(repo("Qwen/Qwen3-VL-8B-Instruct-GGUF").as_deref(), Ok("Qwen/Qwen3-VL-8B-Instruct-GGUF"));
        assert_eq!(
            repo(" https://huggingface.co/ggml-org/gemma-3-4b-it-GGUF/ ").as_deref(),
            Ok("ggml-org/gemma-3-4b-it-GGUF")
        );
        assert_eq!(repo("a/b:Q8_0").as_deref(), Ok("a/b:Q8_0"));
        for wrong in ["", "qwen3", "a/b/c", "a/b c", "--help/x", "a/b:", "a/b:q 4", "../x.gguf", "/no/such/model.gguf"]
        {
            assert!(Model::parse(wrong).is_err(), "{wrong}");
        }
        assert_eq!(
            Model::parse("Qwen/Qwen3-VL-8B-Instruct-GGUF").unwrap().arguments(),
            ["-hf", "Qwen/Qwen3-VL-8B-Instruct-GGUF"]
        );

        let dir = std::env::temp_dir().join(format!("vts-web-local-model-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (file, mmproj) = (dir.join("Some-Q4_K_M.gguf"), dir.join("mmproj-Some-Q8_0.gguf"));
        std::fs::write(&file, b"").unwrap();
        let alone = Model::parse(&file.display().to_string()).unwrap();
        assert_eq!(alone, Model::File { model: file.clone(), mmproj: None });
        assert_eq!(alone.alias(), "Some-Q4_K_M");
        std::fs::write(&mmproj, b"").unwrap();
        let reads = Model::parse(&file.display().to_string()).unwrap();
        assert_eq!(reads.arguments(), ["-m", &file.display().to_string(), "--mmproj", &mmproj.display().to_string()]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A stand-in for `llama-server`: a script that answers `/health`.
    #[cfg(unix)]
    fn stand_in(dir: &Path, body: &str) -> Program {
        use std::os::unix::fs::PermissionsExt as _;
        let path = dir.join("llama-server");
        std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        Program::at(&path).unwrap()
    }

    #[cfg(unix)]
    #[test]
    fn a_server_that_ends_is_a_failure_with_its_last_lines_and_stopping_ends_one() {
        let dir = std::env::temp_dir().join(format!("vts-web-local-run-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("bin")).unwrap();
        std::fs::create_dir_all(dir.join("cudart-1")).unwrap();
        let model = Model::parse("a/b").unwrap();
        let local = LocalLlm::default();
        assert_eq!(local.status(), Status::Stopped);

        assert_eq!(
            [None, Some(6_000), Some(8_151), Some(12_000)].map(suggested_for),
            [SUGGESTED[3].0, SUGGESTED[3].0, SUGGESTED[1].0, SUGGESTED[0].0]
        );
        let full = stand_in(&dir.join("bin"), "echo \"cudaMalloc failed: out of memory\" >&2; exit 1");
        local.start(&full, &model).unwrap();
        let ended = local.wait_ready(&Progress::default()).unwrap_err().to_string();
        assert!(ended.contains("choose a smaller model") && ended.contains("cudaMalloc"), "{ended}");
        let broken = stand_in(&dir.join("bin"), "echo \"no room for $2\" >&2; exit 3");
        assert_eq!(broken.libraries, [dir.join("bin"), dir.join("cudart-1")]);
        local.start(&broken, &model).unwrap();
        let ended = local.wait_ready(&Progress::default()).unwrap_err().to_string();
        assert!(ended.contains("llama-server ended") && ended.contains("no room for a/b"), "{ended}");

        let slow = stand_in(&dir.join("bin"), "echo loading; exec sleep 30");
        local.start(&slow, &model).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        let said = |line: &str| matches!(local.status(), Status::Starting { line: l, .. } if l == line);
        while !said("loading") && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        let waiting = Progress::default();
        waiting.cancel();
        assert_eq!(local.wait_ready(&waiting).unwrap_err().to_string(), "stopped");
        assert_eq!(waiting.last(), "Getting a/b ready: loading");
        assert_eq!(local.status().word(), "starting");
        local.stop();
        assert_eq!(local.status(), Status::Stopped);
        assert!(LocalLlm::default().start(&Program { path: dir.join("none"), libraries: vec![] }, &model).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

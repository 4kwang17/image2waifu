//! What this machine has for each step, found without asking the user:
//! the GPU, a See-through checkout, LLM servers answering on the usual
//! local ports, and which model checkpoints are downloaded. The pages show
//! what is missing where it is needed, with what to do about it.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use vts_persona::llm::ApiKey;
use vts_stt::ModelId;
use vts_voice::Checkpoint;

use crate::local::Program;
use crate::settings::Settings;
use crate::stages::{Llm, SeeThrough};

/// The usual addresses of local OpenAI-compatible servers.
pub const LOCAL_SERVERS: [(&str, &str); 5] = [
    ("Ollama", "http://127.0.0.1:11434/v1"),
    ("LM Studio", "http://127.0.0.1:1234/v1"),
    ("llama.cpp", "http://127.0.0.1:8080/v1"),
    ("llama.cpp", "http://127.0.0.1:8081/v1"),
    ("vLLM", "http://127.0.0.1:8000/v1"),
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gpu {
    pub name: String,
    pub total_mib: u32,
    pub used_mib: u32,
}

/// An LLM server that answered, with the models it offers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Server {
    pub name: String,
    pub base_url: String,
    pub models: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Readiness {
    /// The NVIDIA GPU, when `nvidia-smi` names one.
    pub gpu: Option<Gpu>,
    /// The GPU backends this build runs the voice on (none: the CPU).
    pub gpu_build: &'static [&'static str],
    /// The See-through checkout, or why none was found.
    pub seethrough: Result<SeeThrough, String>,
    /// Local servers answering now.
    pub servers: Vec<Server>,
    /// The chosen server's models, or why it does not answer; `None`: no
    /// server is chosen. For a model the app runs itself: the model once
    /// it answers, or how far it is.
    pub llm: Option<Result<Vec<String>, String>>,
    /// llama.cpp's server, which runs a local model, or why none was
    /// found.
    pub llama: Result<Program, String>,
    /// The voice checkpoints, and whether each is downloaded.
    pub voice: Vec<(Checkpoint, bool)>,
    /// The speech recognition checkpoints, and whether each is downloaded.
    pub ears: Vec<(ModelId, bool)>,
}

impl Readiness {
    /// Whether the persona can be drafted and the character can answer.
    pub fn llm_ready(&self, settings: &Settings) -> bool {
        match &self.llm {
            Some(Ok(_)) if settings.llm.is_local() => true,
            Some(Ok(models)) => models.contains(&settings.llm.model),
            _ => false,
        }
    }

    pub fn has_voice(&self, checkpoint: Checkpoint) -> bool {
        self.voice.iter().any(|(c, present)| *c == checkpoint && *present)
    }

    /// Whether any speech recognition checkpoint is downloaded.
    pub fn can_hear(&self) -> bool {
        self.ears.iter().any(|(_, present)| *present)
    }
}

/// Looks at the machine. Takes about a second: the local servers are
/// asked at once, each with a short patience.
pub fn readiness(settings: &Settings) -> Readiness {
    let key = api_key(settings);
    // A model the app runs is not asked for here: the app knows how it is.
    let chosen = if settings.llm.is_local() { String::new() } else { settings.llm.base_url.trim().to_owned() };
    let probes: Vec<_> = LOCAL_SERVERS
        .iter()
        .map(|(name, url)| {
            let (name, url) = ((*name).to_owned(), (*url).to_owned());
            std::thread::spawn(move || {
                Llm::models_at(&url, None).ok().map(|models| Server { name, base_url: url, models })
            })
        })
        .collect();
    let chosen_probe = (!chosen.is_empty()).then(|| {
        let url = chosen.clone();
        std::thread::spawn(move || Llm::models_at(&url, key).map_err(|e| format!("{e:#}")))
    });
    let gpu = gpu();
    let servers = probes.into_iter().filter_map(|probe| probe.join().ok().flatten()).collect();
    let llm = chosen_probe.map(|probe| probe.join().unwrap_or_else(|_| Err("the check failed".to_owned())));
    Readiness {
        gpu,
        gpu_build: vts_voice::gpu_backends(),
        seethrough: seethrough(settings),
        servers,
        llm,
        llama: llama_server(settings),
        voice: Checkpoint::ALL.iter().map(|c| (*c, c.locate().is_ok())).collect(),
        ears: [ModelId::Small, ModelId::LargeV3Turbo, ModelId::KotobaV2]
            .iter()
            .map(|m| (*m, m.locate().is_ok()))
            .collect(),
    }
}

/// The key for the chosen server: the one pasted in Setup under the
/// variable the settings name, else what that variable holds.
pub fn api_key(settings: &Settings) -> Option<ApiKey> {
    let name = settings.llm.api_key_env.trim();
    if name.is_empty() {
        return None;
    }
    settings.saved_key(name).map(ApiKey::new).or_else(|| ApiKey::from_env(name))
}

/// Whether a model's name says it reads pictures, as the persona draft
/// needs. A guess from the usual names; the user's choice always wins.
pub fn looks_like_vision(model: &str) -> bool {
    let name = model.to_ascii_lowercase();
    ["vl", "vision", "llava", "gemma3", "gemma-3", "minicpm-v", "pixtral", "moondream", "bakllava"]
        .iter()
        .any(|hint| name.contains(hint))
}

/// The model to start with on a server: the first that looks like it
/// reads pictures, else the first.
pub fn suggested_model(models: &[String]) -> Option<&String> {
    models.iter().find(|m| looks_like_vision(m)).or_else(|| models.first())
}

/// Where a See-through checkout is looked for when the settings name
/// none: beside the user's home, the folder the app was started in, and
/// the folders above the program (a source checkout keeps its references
/// beside the repository).
fn seethrough_candidates() -> Vec<PathBuf> {
    let mut places = Vec::new();
    if let Some(home) = crate::settings::home() {
        places.push(home.join("see-through"));
    }
    if let Ok(here) = std::env::current_dir() {
        places.push(here.join("see-through"));
        if let Some(parent) = here.parent() {
            places.push(parent.join("see-through"));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        places.extend(exe.ancestors().skip(1).take(5).map(|dir| dir.join("see-through")));
    }
    places
}

fn seethrough(settings: &Settings) -> Result<SeeThrough, String> {
    if let Some(dir) = &settings.seethrough_dir {
        return SeeThrough::at(dir);
    }
    seethrough_candidates()
        .iter()
        .find_map(|dir| SeeThrough::at(dir).ok())
        .ok_or_else(|| "no See-through checkout was found: tell the app where it is".to_owned())
}

/// llama.cpp's `llama-server`: the one the settings name, one on the
/// `PATH`, or one in the places a download is usually unpacked (a source
/// checkout keeps its tools beside the repository).
pub fn llama_server(settings: &Settings) -> Result<Program, String> {
    let name = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };
    let named = settings.llm.llama_server.trim();
    if !named.is_empty() {
        let path = Path::new(named);
        // A folder: the program in it.
        return Program::at(&if path.is_dir() { path.join(name) } else { path.to_owned() });
    }
    let on_path = std::env::var_os("PATH")
        .iter()
        .flat_map(std::env::split_paths)
        .map(|dir| dir.join(name))
        .find(|path| path.is_file());
    let mut roots = Vec::new();
    if let Some(home) = crate::settings::home() {
        roots.extend([home.join("llama.cpp"), home.join("tools/llama.cpp")]);
    }
    if let Ok(here) = std::env::current_dir() {
        roots.extend(here.ancestors().take(3).map(|dir| dir.join("tools/llama.cpp")));
    }
    if let Ok(exe) = std::env::current_exe() {
        roots.extend(exe.ancestors().skip(1).take(5).map(|dir| dir.join("tools/llama.cpp")));
    }
    let unpacked = || {
        roots.iter().find_map(|root| {
            let mut places = vec![root.join(name), root.join("build/bin").join(name)];
            // A release unpacks into a folder named after its build.
            let mut builds: Vec<PathBuf> =
                std::fs::read_dir(root).ok()?.filter_map(|entry| Some(entry.ok()?.path().join(name))).collect();
            builds.sort();
            places.extend(builds.into_iter().rev());
            places.into_iter().find(|path| path.is_file())
        })
    };
    match on_path.or_else(unpacked) {
        Some(path) => Program::at(&path),
        None => Err("llama-server was not found: tell the app where it is".to_owned()),
    }
}

/// Where the player's files (the web build of vts-studio) are: the
/// folder given, `VTS_PLAYER_DIR`, `player/` beside the program, or a
/// source checkout's `crates/vts-studio/dist`.
pub fn player_dir(given: Option<&Path>) -> Option<PathBuf> {
    let is_player = |dir: &Path| dir.join("index.html").is_file();
    if let Some(dir) = given {
        return is_player(dir).then(|| dir.to_owned());
    }
    let mut places = Vec::new();
    if let Some(dir) = std::env::var_os("VTS_PLAYER_DIR").filter(|v| !v.is_empty()) {
        places.push(PathBuf::from(dir));
    }
    if let Ok(exe) = std::env::current_exe() {
        places.extend(exe.parent().map(|dir| dir.join("player")));
        places.extend(exe.ancestors().skip(1).take(5).map(|dir| dir.join("crates/vts-studio/dist")));
    }
    places.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("../vts-studio/dist"));
    // Shown to the user: without the `..` of the places it was looked for.
    places.into_iter().find(|dir| is_player(dir)).map(|dir| dir.canonicalize().unwrap_or(dir))
}

/// The first NVIDIA GPU, as `nvidia-smi` reports it (given two seconds).
fn gpu() -> Option<Gpu> {
    let mut child = Command::new("nvidia-smi")
        .args(["--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => break,
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(20)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
    let mut text = String::new();
    std::io::Read::read_to_string(child.stdout.as_mut()?, &mut text).ok()?;
    parse_gpu(&text)
}

fn parse_gpu(text: &str) -> Option<Gpu> {
    let mut parts = text.lines().next()?.split(',').map(str::trim);
    let (name, total, used) = (parts.next()?, parts.next()?, parts.next()?);
    Some(Gpu { name: name.to_owned(), total_mib: total.parse().ok()?, used_mib: used.parse().ok()? })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gpu_line_is_read() {
        let gpu = parse_gpu("NVIDIA GeForce RTX 5070 Laptop GPU, 8151, 89\n").unwrap();
        assert_eq!((gpu.name.as_str(), gpu.total_mib, gpu.used_mib), ("NVIDIA GeForce RTX 5070 Laptop GPU", 8151, 89));
        assert_eq!(parse_gpu(""), None);
        assert_eq!(parse_gpu("No devices were found"), None);
    }

    #[test]
    fn a_model_that_reads_pictures_is_suggested_first() {
        let models = ["llama3.2:3b".to_owned(), "qwen2.5vl:7b".to_owned(), "gemma3:4b".to_owned()];
        assert_eq!(suggested_model(&models), Some(&models[1]));
        assert_eq!(suggested_model(&models[..1]), Some(&models[0]), "none looks like it: the first");
        assert_eq!(suggested_model(&[]), None);
        assert!(
            looks_like_vision("qwen3-vl-8b") && looks_like_vision("LLaVA-1.6") && !looks_like_vision("mistral-nemo")
        );
    }

    #[test]
    fn a_checkout_named_in_the_settings_is_the_one_used() {
        let dir = std::env::temp_dir().join(format!("vts-web-detect-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("inference/scripts")).unwrap();
        let mut settings = Settings::default();
        settings.seethrough_dir = Some(dir.clone());
        assert!(seethrough(&settings).is_err(), "named, but not a checkout: not replaced by one found elsewhere");
        std::fs::write(dir.join(crate::stages::SEETHROUGH_SCRIPT), "").unwrap();
        assert_eq!(seethrough(&settings).unwrap().dir, dir);
        assert_eq!(player_dir(Some(&dir)), None);
        std::fs::write(dir.join("index.html"), "").unwrap();
        assert_eq!(player_dir(Some(&dir)), Some(dir.clone()));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_server_that_is_not_there_answers_at_once() {
        let started = Instant::now();
        // Port 9 (discard) on the loopback address: nothing listens.
        assert!(Llm::models_at("http://127.0.0.1:9/v1", None).is_err());
        assert!(started.elapsed() < Duration::from_secs(4));
    }
}

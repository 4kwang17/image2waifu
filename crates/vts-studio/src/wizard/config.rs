//! The wizard's own settings, kept per user rather than per project: the
//! layer split command (so a project folder from someone else can never
//! bring a command along), the persona step's LLM server and the recently
//! opened projects. An API key is never saved: the settings name the
//! environment variable that holds it, and a key typed into the wizard is
//! kept in memory for the session only.
//!
//! The file is `vtuber-studio/wizard.json` in the platform's configuration
//! folder (`$XDG_CONFIG_HOME` or `~/.config` on Linux, `~/Library/Application
//! Support` on macOS, `%APPDATA%` on Windows), or the file
//! `VTS_STUDIO_CONFIG` names. It is written through a temporary file, and
//! on Unix readable by its owner only (it holds a command the wizard runs).
//! A file that does not parse (a hand edit gone wrong) is left alone: the
//! session runs on defaults, saves nothing, and says why.

use std::path::{Path, PathBuf};

use anyhow::Context as _;
use serde::{Deserialize, Serialize};

/// How many recent projects are remembered.
const RECENT: usize = 8;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Config {
    /// The layer split command (`docs/design/app.md` 3.3); empty until the
    /// user sets one, and nothing runs without one.
    #[serde(default)]
    pub layer_command: String,
    /// Recently opened projects, newest first.
    #[serde(default)]
    pub recent: Vec<PathBuf>,
    /// The OpenAI-compatible server the persona step drafts with.
    #[serde(default)]
    pub llm: LlmSettings,
    /// Where the voice models run: `auto` (a GPU when this build has one
    /// and the machine too, else the CPU; also when empty), `cpu` or `gpu`.
    #[serde(default)]
    pub voice_device: String,
    /// How the companion listens: `ptt` (push-to-talk; also when empty),
    /// `continuous` (deaf while she speaks), `headphones` (speaking stops
    /// her) or `off` (typed turns only).
    #[serde(default)]
    pub listen: String,
    /// The Whisper checkpoint the companion hears with (`small`,
    /// `large-v3-turbo`, `kotoba-v2`, a directory); empty: the best
    /// downloaded one for the CPU (whisper-small).
    #[serde(default)]
    pub stt_model: String,
    /// An API key typed in this session; never written anywhere.
    #[serde(skip)]
    pub session_key: SessionKey,
    /// Where it is read from and saved to; `None` when there is no
    /// configuration folder, or the file there does not parse (nothing is
    /// saved).
    #[serde(skip)]
    path: Option<PathBuf>,
    /// Why the settings file was not read, for the status bar.
    #[serde(skip)]
    pub problem: Option<String>,
}

/// An OpenAI-compatible server: Ollama, LM Studio, llama.cpp or vLLM on
/// this machine, or a cloud provider.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LlmSettings {
    /// The API root, e.g. `http://localhost:11434/v1`.
    pub base_url: String,
    /// A vision model the server has, e.g. `qwen2.5vl:7b`.
    pub model: String,
    /// The environment variable holding the API key (empty: none, as local
    /// servers need).
    pub api_key_env: String,
}

impl Default for LlmSettings {
    fn default() -> Self {
        let ollama = vts_persona::llm::Provider::Ollama;
        Self { base_url: ollama.default_base_url().to_owned(), model: String::new(), api_key_env: String::new() }
    }
}

/// A key that prints as `***`.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct SessionKey(pub String);

impl std::fmt::Debug for SessionKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.0.is_empty() { "(none)" } else { "***" })
    }
}

impl Config {
    /// The voice device the settings name (auto when they name none or an
    /// unknown one).
    pub fn voice_device(&self) -> vts_voice::DeviceChoice {
        vts_voice::DeviceChoice::parse(&self.voice_device).unwrap_or_default()
    }

    /// How the companion listens (`None`: it does not); push-to-talk when
    /// the settings name nothing or something unknown.
    pub fn listen(&self) -> Option<vts_live::ListenMode> {
        match self.listen.trim() {
            "off" => None,
            other => Some(vts_live::ListenMode::parse(other).unwrap_or_default()),
        }
    }

    /// The user's settings; defaults when there are none yet or they cannot
    /// be read (logged).
    pub fn load() -> Self {
        let Some(path) = default_path() else {
            return Self::default();
        };
        Self::load_from(path)
    }

    /// The settings in the file at `path`, saved back there; when the file
    /// is there but cannot be read, defaults that are never saved over it.
    pub fn load_from(path: PathBuf) -> Self {
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Self { path: Some(path), ..Self::default() },
            Err(e) => return Self::unreadable(&path, &e.to_string()),
        };
        match serde_json::from_slice::<Self>(&bytes) {
            Ok(config) => Self { path: Some(path), ..config },
            Err(e) => Self::unreadable(&path, &e.to_string()),
        }
    }

    fn unreadable(path: &Path, why: &str) -> Self {
        let problem = format!(
            "Your wizard settings in {} could not be read ({why}): running on defaults this session, and the file \
             is left as it is",
            path.display()
        );
        log::warn!("{problem}");
        Self { problem: Some(problem), ..Self::default() }
    }

    pub fn save(&self) -> anyhow::Result<()> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        let dir = path.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
        std::fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
        let json = serde_json::to_string_pretty(self)?;
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let tmp = dir.join(format!(".{name}.{}.tmp", std::process::id()));
        let _ = std::fs::remove_file(&tmp);
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let written = options.open(&tmp).and_then(|mut file| {
            use std::io::Write as _;
            file.write_all(json.as_bytes())?;
            file.sync_all()
        });
        if let Err(e) = written.and_then(|()| std::fs::rename(&tmp, path)) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e).with_context(|| format!("cannot write {}", path.display()));
        }
        Ok(())
    }

    /// Puts `project` first in the recent list.
    pub fn remember(&mut self, project: &Path) {
        let project = std::path::absolute(project).unwrap_or_else(|_| project.to_owned());
        self.recent.retain(|p| *p != project);
        self.recent.insert(0, project);
        self.recent.truncate(RECENT);
    }
}

fn default_path() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("VTS_STUDIO_CONFIG").filter(|p| !p.is_empty()) {
        return Some(PathBuf::from(path));
    }
    let env = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from);
    let dir = if cfg!(windows) {
        env("APPDATA")?
    } else if cfg!(target_os = "macos") {
        env("HOME")?.join("Library/Application Support")
    } else {
        env("XDG_CONFIG_HOME").or_else(|| Some(env("HOME")?.join(".config")))?
    };
    Some(dir.join("vtuber-studio").join("wizard.json"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_round_trip_and_remember_projects_newest_first() {
        let path = std::env::temp_dir().join(format!("vts-studio-config-{}/wizard.json", std::process::id()));
        let mut config = Config::load_from(path.clone());
        assert_eq!(config.layer_command, "");
        config.layer_command = "python split.py {picture} {out}".into();
        for i in 0..10 {
            config.remember(&std::env::temp_dir().join(format!("p{i}")));
        }
        config.remember(&std::env::temp_dir().join("p3"));
        assert_eq!(config.recent.len(), RECENT);
        assert_eq!(config.recent[0], std::env::temp_dir().join("p3"));
        assert_eq!(config.recent[1], std::env::temp_dir().join("p9"));
        config.llm.model = "qwen2.5vl:7b".into();
        assert_eq!(config.voice_device(), vts_voice::DeviceChoice::Auto, "auto by default");
        assert_eq!(config.listen(), Some(vts_live::ListenMode::PushToTalk), "push-to-talk by default");
        config.listen = "off".into();
        assert_eq!(config.listen(), None);
        config.listen = "continuous".into();
        config.voice_device = "cpu".into();
        config.session_key = SessionKey("sk-secret".into());
        config.save().unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(!text.contains("sk-secret"), "the key is never saved");
        assert_eq!(format!("{:?}", config.session_key), "***");
        let loaded = Config::load_from(path.clone());
        assert_eq!(loaded.llm, config.llm);
        assert_eq!(loaded.voice_device(), vts_voice::DeviceChoice::Cpu);
        assert_eq!(loaded.listen(), Some(vts_live::ListenMode::HalfDuplex));
        assert_eq!(loaded, Config { session_key: SessionKey::default(), ..config.clone() });
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600, "only its owner reads the command");
        }
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    /// A settings file with a hand edit gone wrong (a trailing comma) is
    /// not replaced by defaults when the wizard next saves.
    #[test]
    fn a_settings_file_that_does_not_parse_is_left_alone() {
        let path = std::env::temp_dir().join(format!("vts-studio-config-broken-{}/wizard.json", std::process::id()));
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let text = r#"{"layer_command": "cd ~/see-through && run {picture} {out}",}"#;
        std::fs::write(&path, text).unwrap();
        let mut config = Config::load_from(path.clone());
        assert_eq!(config.layer_command, "", "defaults for the session");
        assert!(config.problem.as_deref().is_some_and(|p| p.contains("could not be read")), "{:?}", config.problem);
        config.remember(Path::new("/p"));
        config.save().unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), text, "the file is as the user left it");
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}

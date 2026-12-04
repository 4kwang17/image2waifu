//! The user's own settings for the web app, kept per user and never in a
//! character's folder: where characters are kept, where See-through is,
//! the LLM server and where the voice runs. An API key is never saved: the
//! settings name the environment variable that holds it.
//!
//! The file is `image2waifu/web.json` in the platform's configuration
//! folder (beside the desktop wizard's `wizard.json`, whose LLM server and
//! voice device a first run starts from), or the file `VTS_WEB_CONFIG`
//! names. It is written through a temporary file and, on Unix, readable by
//! its owner only. A file that does not parse is left alone: the session
//! runs on defaults, saves nothing, and says why.

use std::path::{Path, PathBuf};

use anyhow::Context as _;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Where new characters are made, one folder each; unset:
    /// `image2waifu` in the user's home folder.
    pub characters_dir: Option<PathBuf>,
    /// Character folders elsewhere that the user opened by path.
    pub other_characters: Vec<PathBuf>,
    /// The See-through checkout the layer split runs from; unset: looked
    /// for in the usual places.
    pub seethrough_dir: Option<PathBuf>,
    /// The OpenAI-compatible server that drafts the persona and answers
    /// when talking.
    pub llm: LlmSettings,
    /// Where the voice runs: `auto` (also when empty), `cpu` or `gpu`.
    pub voice_device: String,
    /// The Base model that speaks: `0.6b` (also when empty) or `1.7b`.
    pub voice_base: String,
    /// The Whisper checkpoint that hears (`small`, `large-v3-turbo`,
    /// `kotoba-v2`, a directory); empty: the best downloaded one.
    pub stt_model: String,
    #[serde(skip)]
    path: Option<PathBuf>,
    /// Why the settings file was not read.
    #[serde(skip)]
    pub problem: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LlmSettings {
    /// The API root, e.g. `http://127.0.0.1:11434/v1`; empty until a
    /// server is found or set.
    pub base_url: String,
    pub model: String,
    /// The environment variable holding the API key (empty: none, as
    /// local servers need).
    pub api_key_env: String,
}

impl Settings {
    /// The user's settings; defaults when there are none yet.
    pub fn load() -> Self {
        match default_path() {
            Some(path) => Self::load_from(path),
            None => Self::default(),
        }
    }

    /// The settings in the file at `path`, saved back there. A first run
    /// (no file) takes the desktop wizard's LLM server and voice device
    /// from `wizard.json` beside it, if it is there.
    pub fn load_from(path: PathBuf) -> Self {
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let mut settings = Self::from_wizard(&path.with_file_name("wizard.json")).unwrap_or_default();
                settings.path = Some(path);
                return settings;
            }
            Err(e) => return Self::unreadable(&path, &e.to_string()),
        };
        match serde_json::from_slice::<Self>(&bytes) {
            Ok(settings) => Self { path: Some(path), ..settings },
            Err(e) => Self::unreadable(&path, &e.to_string()),
        }
    }

    fn from_wizard(path: &Path) -> Option<Self> {
        #[derive(Deserialize, Default)]
        #[serde(default)]
        struct Wizard {
            llm: LlmSettings,
            voice_device: String,
        }
        let wizard: Wizard = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
        // The wizard's default server is a guess, not a choice: only a
        // server with a model chosen is taken over.
        let llm = if wizard.llm.model.trim().is_empty() { LlmSettings::default() } else { wizard.llm };
        Some(Self { llm, voice_device: wizard.voice_device, ..Self::default() })
    }

    fn unreadable(path: &Path, why: &str) -> Self {
        let problem = format!(
            "Your settings in {} could not be read ({why}). This session runs on defaults and the file is left as it is.",
            path.display()
        );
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

    /// Where new characters are made.
    pub fn characters_dir(&self) -> PathBuf {
        self.characters_dir.clone().unwrap_or_else(|| home().unwrap_or_default().join("image2waifu"))
    }

    pub fn voice_device(&self) -> vts_voice::DeviceChoice {
        vts_voice::DeviceChoice::parse(&self.voice_device).unwrap_or_default()
    }

    /// The Base model that speaks.
    pub fn voice_base(&self) -> vts_voice::Checkpoint {
        match self.voice_base.trim() {
            "1.7b" => vts_voice::Checkpoint::Base1_7B,
            _ => vts_voice::Checkpoint::Base0_6B,
        }
    }
}

/// The user's home folder.
pub fn home() -> Option<PathBuf> {
    let name = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from)
}

fn default_path() -> Option<PathBuf> {
    let env = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from);
    if let Some(path) = env("VTS_WEB_CONFIG") {
        return Some(path);
    }
    let dir = if cfg!(windows) {
        env("APPDATA")?
    } else if cfg!(target_os = "macos") {
        env("HOME")?.join("Library/Application Support")
    } else {
        env("XDG_CONFIG_HOME").or_else(|| Some(env("HOME")?.join(".config")))?
    };
    Some(dir.join("image2waifu").join("web.json"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("vts-web-settings-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn settings_are_saved_and_read_back() {
        let dir = scratch("round-trip");
        let path = dir.join("web.json");
        let mut settings = Settings::load_from(path.clone());
        assert_eq!(settings, Settings { path: Some(path.clone()), ..Settings::default() });
        settings.llm = LlmSettings {
            base_url: "http://127.0.0.1:8081/v1".into(),
            model: "qwen3-vl-8b".into(),
            api_key_env: String::new(),
        };
        settings.seethrough_dir = Some(dir.join("see-through"));
        settings.voice_base = "1.7b".into();
        settings.save().unwrap();
        let read = Settings::load_from(path.clone());
        assert_eq!(read, settings);
        assert_eq!(read.voice_base(), vts_voice::Checkpoint::Base1_7B);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_first_run_starts_from_the_wizards_server() {
        let dir = scratch("wizard");
        std::fs::write(
            dir.join("wizard.json"),
            r#"{"layer_command": "x", "llm": {"base_url": "http://localhost:8081/v1", "model": "qwen3-vl-8b", "api_key_env": ""}, "voice_device": "cpu"}"#,
        )
        .unwrap();
        let settings = Settings::load_from(dir.join("web.json"));
        assert_eq!(settings.llm.model, "qwen3-vl-8b");
        assert_eq!(settings.voice_device, "cpu");
        assert!(!dir.join("web.json").exists(), "nothing is written until something is saved");
        // The wizard's default address with no model chosen is not a choice.
        std::fs::write(dir.join("wizard.json"), r#"{"llm": {"base_url": "http://localhost:11434/v1", "model": ""}}"#)
            .unwrap();
        assert_eq!(Settings::load_from(dir.join("web.json")).llm, LlmSettings::default());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_file_that_does_not_parse_is_left_alone() {
        let dir = scratch("broken");
        let path = dir.join("web.json");
        std::fs::write(&path, "{\"voice_device\": \"cpu\",}").unwrap();
        let settings = Settings::load_from(path.clone());
        assert!(settings.problem.as_deref().is_some_and(|p| p.contains("could not be read")));
        settings.save().unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{\"voice_device\": \"cpu\",}");
        std::fs::remove_dir_all(dir).unwrap();
    }
}

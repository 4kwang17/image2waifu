//! The user's own settings for the web app, kept per user and never in a
//! character's folder: where characters are kept, where See-through is,
//! the LLM server and where the voice runs. The settings name the
//! environment variable that holds an API key, never the key. A key pasted
//! in Setup is kept apart, in `keys.env` beside the settings, as a
//! `NAME=key` line under that variable's name.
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
    /// Where the model runs: `local` (a model from Hugging Face that the
    /// app runs with llama.cpp) or `api` (also when empty: a server at
    /// `base_url`).
    pub source: String,
    /// The local model: a Hugging Face repository of GGUF files
    /// (`owner/name`, or `owner/name:quant`) or the path of a `.gguf`.
    pub local_model: String,
    /// Where `llama-server` is; empty: looked for in the usual places.
    pub llama_server: String,
}

impl LlmSettings {
    /// Whether the app runs the model itself.
    pub fn is_local(&self) -> bool {
        self.source.trim() == "local"
    }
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
        write_private(path, serde_json::to_string_pretty(self)?.as_bytes())
    }

    /// Where pasted keys are kept: `keys.env` beside the settings.
    pub fn keys_path(&self) -> Option<PathBuf> {
        self.path.as_ref().map(|path| path.with_file_name("keys.env"))
    }

    /// The key saved under the variable `name`, if one was pasted.
    pub fn saved_key(&self, name: &str) -> Option<String> {
        let text = std::fs::read_to_string(self.keys_path()?).ok()?;
        key_lines(&text).find(|(n, _)| *n == name).map(|(_, key)| key.to_owned()).filter(|k| !k.is_empty())
    }

    /// Saves `key` under the variable `name`, in place of one saved there.
    pub fn save_key(&self, name: &str, key: &str) -> anyhow::Result<()> {
        self.rewrite_keys(name, Some(key))
    }

    /// Forgets the key saved under `name`; the file goes with its last key.
    pub fn forget_key(&self, name: &str) -> anyhow::Result<()> {
        self.rewrite_keys(name, None)
    }

    fn rewrite_keys(&self, name: &str, key: Option<&str>) -> anyhow::Result<()> {
        let path = self.keys_path().context("this session has no settings file to keep a key beside")?;
        let old = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => return Err(e).with_context(|| format!("cannot read {}", path.display())),
        };
        let mut lines: Vec<String> =
            key_lines(&old).filter(|(n, _)| *n != name).map(|(n, k)| format!("{n}={k}")).collect();
        if let Some(key) = key {
            lines.push(format!("{name}={key}"));
        }
        if lines.is_empty() {
            return match std::fs::remove_file(&path) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                    Err(e).with_context(|| format!("cannot remove {}", path.display()))
                }
                _ => Ok(()),
            };
        }
        write_private(&path, format!("{}\n", lines.join("\n")).as_bytes())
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

/// The name a key pasted in Setup is saved under when none is given.
pub const DEFAULT_KEY_ENV: &str = "IMAGE2WAIFU_LLM_KEY";

/// Whether `name` can name an environment variable.
pub fn is_variable_name(name: &str) -> bool {
    name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') && !name.starts_with(|c: char| c.is_ascii_digit())
}

/// Whether `key` can be kept on a `NAME=key` line and sent in a header.
pub fn is_key(key: &str) -> bool {
    !key.is_empty() && key.len() <= 1024 && key.chars().all(|c| c.is_ascii_graphic())
}

/// The `NAME=key` lines of a keys file.
fn key_lines(text: &str) -> impl Iterator<Item = (&str, &str)> {
    text.lines().filter_map(|line| line.split_once('=')).map(|(name, key)| (name.trim(), key.trim()))
}

/// Writes `bytes` to `path` through a temporary file; on Unix the file is
/// readable by its owner only.
fn write_private(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    let dir = path.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    std::fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let tmp = dir.join(format!(".{name}.{}.tmp", std::process::id()));
    let _ = std::fs::remove_file(&tmp);
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let written = options.open(&tmp).and_then(|mut file| {
        use std::io::Write as _;
        file.write_all(bytes)?;
        file.sync_all()
    });
    if let Err(e) = written.and_then(|()| std::fs::rename(&tmp, path)) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e).with_context(|| format!("cannot write {}", path.display()));
    }
    Ok(())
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
            ..LlmSettings::default()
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

    #[test]
    fn a_pasted_key_is_kept_beside_the_settings_for_its_owner_only() {
        let dir = scratch("keys");
        let settings = Settings::load_from(dir.join("web.json"));
        assert_eq!(settings.saved_key("A_KEY"), None);
        settings.save_key("A_KEY", "sk-one").unwrap();
        settings.save_key("B_KEY", "two=2").unwrap();
        settings.save_key("A_KEY", "sk-three").unwrap();
        assert_eq!(settings.saved_key("A_KEY").as_deref(), Some("sk-three"));
        assert_eq!(settings.saved_key("B_KEY").as_deref(), Some("two=2"));
        let path = settings.keys_path().unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "B_KEY=two=2\nA_KEY=sk-three\n");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        }
        settings.save().unwrap();
        assert!(!std::fs::read_to_string(dir.join("web.json")).unwrap().contains("sk-three"));
        settings.forget_key("A_KEY").unwrap();
        settings.forget_key("B_KEY").unwrap();
        assert!(!path.exists(), "no keys, no file");
        assert!(Settings::default().save_key("A_KEY", "x").is_err(), "nowhere to keep it");
        assert!(is_variable_name("OPENAI_API_KEY") && !is_variable_name("sk-abc/123") && !is_variable_name("1A"));
        assert!(is_key("sk-abc/123") && !is_key("two words") && !is_key(""));
    }
}

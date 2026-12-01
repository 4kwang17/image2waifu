//! The wizard's own settings, kept per user rather than per project: the
//! layer split command (so a project folder from someone else can never
//! bring a command along) and the recently opened projects.
//!
//! The file is `vtuber-studio/wizard.json` in the platform's configuration
//! folder (`$XDG_CONFIG_HOME` or `~/.config` on Linux, `~/Library/Application
//! Support` on macOS, `%APPDATA%` on Windows), or the file
//! `VTS_STUDIO_CONFIG` names.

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
    /// Where it is read from and saved to; `None` when there is no
    /// configuration folder (nothing is saved).
    #[serde(skip)]
    path: Option<PathBuf>,
}

impl Config {
    /// The user's settings; defaults when there are none yet or they cannot
    /// be read (logged).
    pub fn load() -> Self {
        let Some(path) = default_path() else {
            return Self::default();
        };
        Self::load_from(path)
    }

    /// The settings in the file at `path`, saved back there.
    pub fn load_from(path: PathBuf) -> Self {
        let mut config = match std::fs::read(&path) {
            Ok(bytes) => serde_json::from_slice(&bytes).unwrap_or_else(|e| {
                log::warn!("ignoring the wizard settings in {}: {e}", path.display());
                Self::default()
            }),
            Err(_) => Self::default(),
        };
        config.path = Some(path);
        config
    }

    pub fn save(&self) -> anyhow::Result<()> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
        }
        let json = serde_json::to_string_pretty(self)?;
        std::fs::write(path, json).with_context(|| format!("cannot write {}", path.display()))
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
        config.save().unwrap();
        assert_eq!(Config::load_from(path.clone()), config);
        std::fs::write(&path, "{ not json").unwrap();
        assert_eq!(Config::load_from(path.clone()).layer_command, "", "a broken file gives defaults");
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}

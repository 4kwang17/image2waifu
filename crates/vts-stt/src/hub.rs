//! Finding Whisper checkpoints: the Hugging Face cache or an explicit
//! directory (`docs/design/stt.md`, "Models").
//!
//! The cache layout is the one `huggingface_hub` and the `hf-hub` crate
//! write: `<cache>/models--<org>--<name>/refs/main` names a commit and
//! `<cache>/models--<org>--<name>/snapshots/<commit>/` holds its files. The
//! cache is `$HF_HUB_CACHE`, else `$HF_HOME/hub`, else
//! `$XDG_CACHE_HOME/huggingface/hub`, else `~/.cache/huggingface/hub`.
//! Nothing is downloaded here.

use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use crate::{Error, Language};

/// The files a checkpoint directory must have.
pub const REQUIRED_FILES: [&str; 4] = ["config.json", "generation_config.json", "tokenizer.json", "model.safetensors"];

/// The Whisper checkpoints this crate knows by name. Any other Whisper
/// checkpoint in the transformers layout loads from its directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelId {
    /// `openai/whisper-small`: 244M parameters, 80 mel filters, every
    /// language. Fast on the CPU.
    Small,
    /// `openai/whisper-large-v3-turbo`: large-v3's encoder with 4 decoder
    /// layers (809M parameters, 128 filters), every language.
    LargeV3Turbo,
    /// `kotoba-tech/kotoba-whisper-v2.0`: distil-large-v3 (2 decoder
    /// layers) trained on Japanese.
    KotobaV2,
}

impl ModelId {
    pub const ALL: [ModelId; 3] = [ModelId::Small, ModelId::LargeV3Turbo, ModelId::KotobaV2];

    /// The Hugging Face repository id.
    pub fn repo_id(self) -> &'static str {
        match self {
            ModelId::Small => "openai/whisper-small",
            ModelId::LargeV3Turbo => "openai/whisper-large-v3-turbo",
            ModelId::KotobaV2 => "kotoba-tech/kotoba-whisper-v2.0",
        }
    }

    /// A short name for the command line: `small`, `large-v3-turbo`,
    /// `kotoba-v2`.
    pub fn short_name(self) -> &'static str {
        match self {
            ModelId::Small => "small",
            ModelId::LargeV3Turbo => "large-v3-turbo",
            ModelId::KotobaV2 => "kotoba-v2",
        }
    }

    /// Whether it transcribes every language (KotobaV2 is Japanese only).
    pub fn multilingual(self) -> bool {
        !matches!(self, ModelId::KotobaV2)
    }

    /// The checkpoints for speech in `language` (`None`: Korean or Japanese,
    /// detected, which needs a multilingual model), best first, as
    /// `docs/design/stt.md` measures them (its "Defaults"). On the CPU
    /// whisper-small: the large encoders take 8.5 to 13 s per utterance
    /// there, too slow to answer in, and on these clips small's Japanese is
    /// as good as kotoba's and turbo's. On a GPU large-v3-turbo for Korean
    /// (CER 0.005 against small's 0.063) and kotoba-whisper-v2.0 for
    /// Japanese (trained on Japanese, two decoder layers).
    pub fn preference(language: Option<Language>, cpu: bool) -> &'static [ModelId] {
        match (language, cpu) {
            (_, true) => &[ModelId::Small, ModelId::LargeV3Turbo],
            (Some(Language::Japanese), false) => &[ModelId::KotobaV2, ModelId::LargeV3Turbo, ModelId::Small],
            (_, false) => &[ModelId::LargeV3Turbo, ModelId::Small],
        }
    }

    /// The first of [`preference`](Self::preference) that is in the cache.
    pub fn default_for(language: Option<Language>, cpu: bool) -> Result<(ModelId, PathBuf), Error> {
        let wanted = Self::preference(language, cpu);
        for &id in wanted {
            if let Ok(dir) = id.locate() {
                return Ok((id, dir));
            }
        }
        Err(Error::ModelNotFound(format!(
            "none of {} is downloaded: run `hf download {}` (or set HF_HUB_CACHE to the cache that has it)",
            wanted.iter().map(|m| m.repo_id()).collect::<Vec<_>>().join(", "),
            wanted[0].repo_id()
        )))
    }

    /// Its snapshot directory in the local cache.
    pub fn locate(self) -> Result<PathBuf, Error> {
        find_snapshot(self.repo_id())
    }
}

impl FromStr for ModelId {
    type Err = String;

    /// A short name or a repository id.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s.trim();
        Self::ALL
            .into_iter()
            .find(|m| m.short_name().eq_ignore_ascii_case(s) || m.repo_id().eq_ignore_ascii_case(s))
            .or_else(|| match s.to_ascii_lowercase().as_str() {
                "turbo" | "large-v3-turbo" | "whisper-large-v3-turbo" => Some(ModelId::LargeV3Turbo),
                "kotoba" | "kotoba-whisper-v2.0" => Some(ModelId::KotobaV2),
                "whisper-small" => Some(ModelId::Small),
                _ => None,
            })
            .ok_or_else(|| format!("unknown model {s:?}: use small, large-v3-turbo, kotoba-v2 or a directory"))
    }
}

impl fmt::Display for ModelId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.short_name())
    }
}

/// The Hugging Face hub cache directory (it may not exist).
pub fn cache_dir() -> Option<PathBuf> {
    let env = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    if let Some(dir) = env("HF_HUB_CACHE") {
        return Some(dir);
    }
    if let Some(home) = env("HF_HOME") {
        return Some(home.join("hub"));
    }
    if let Some(cache) = env("XDG_CACHE_HOME") {
        return Some(cache.join("huggingface").join("hub"));
    }
    let home = env("HOME").or_else(|| env("USERPROFILE"))?;
    Some(home.join(".cache").join("huggingface").join("hub"))
}

/// The snapshot directory of `repo_id` (`org/name`) in the cache.
pub fn find_snapshot(repo_id: &str) -> Result<PathBuf, Error> {
    let cache =
        cache_dir().ok_or_else(|| Error::ModelNotFound(format!("{repo_id}: no Hugging Face cache directory")))?;
    find_snapshot_in(&cache, repo_id)
}

/// [`find_snapshot`] in a given cache: the snapshot `refs/main` names,
/// else the newest complete one.
pub fn find_snapshot_in(cache: &Path, repo_id: &str) -> Result<PathBuf, Error> {
    let repo = cache.join(format!("models--{}", repo_id.replace('/', "--")));
    let not_found = || {
        Error::ModelNotFound(format!(
            "{repo_id} is not in {}: run `hf download {repo_id}` (or set HF_HUB_CACHE to the cache that has it)",
            cache.display()
        ))
    };
    if let Ok(commit) = std::fs::read_to_string(repo.join("refs").join("main")) {
        let dir = repo.join("snapshots").join(commit.trim());
        if complete(&dir) {
            return Ok(dir);
        }
    }
    let entries = std::fs::read_dir(repo.join("snapshots")).map_err(|_| not_found())?;
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    for entry in entries.flatten() {
        let dir = entry.path();
        if !complete(&dir) {
            continue;
        }
        let time = entry.metadata().and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH);
        if best.as_ref().is_none_or(|(t, _)| time > *t) {
            best = Some((time, dir));
        }
    }
    best.map(|(_, d)| d).ok_or_else(not_found)
}

fn complete(dir: &Path) -> bool {
    REQUIRED_FILES.iter().all(|f| dir.join(f).is_file())
}

/// A checkpoint directory: `spec` is a directory with the
/// [`REQUIRED_FILES`], a [`ModelId`] name, or a repository id in the cache.
pub fn resolve(spec: &str) -> Result<PathBuf, Error> {
    let path = Path::new(spec);
    if path.is_dir() {
        return if complete(path) {
            Ok(path.to_owned())
        } else {
            Err(Error::ModelNotFound(format!("{} lacks one of {}", path.display(), REQUIRED_FILES.join(", "))))
        };
    }
    if let Ok(id) = spec.parse::<ModelId>() {
        return id.locate();
    }
    if spec.contains('/') && !spec.starts_with('/') && !spec.starts_with('.') {
        return find_snapshot(spec);
    }
    Err(Error::ModelNotFound(format!("{spec}: not a model directory, a known model name or a repository id")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_snapshot_refs_main_names_and_skips_partial_ones() {
        let tmp = std::env::temp_dir().join(format!("vts-stt-hub-{}", std::process::id()));
        let repo = tmp.join("models--openai--whisper-small");
        for commit in ["aaa", "bbb", "partial"] {
            let dir = repo.join("snapshots").join(commit);
            std::fs::create_dir_all(&dir).unwrap();
            let files: &[&str] = if commit == "partial" { &["config.json"] } else { &REQUIRED_FILES };
            for f in files {
                std::fs::write(dir.join(f), "{}").unwrap();
            }
        }
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs").join("main"), "aaa\n").unwrap();
        assert_eq!(find_snapshot_in(&tmp, "openai/whisper-small").unwrap(), repo.join("snapshots").join("aaa"));
        std::fs::write(repo.join("refs").join("main"), "partial\n").unwrap();
        let found = find_snapshot_in(&tmp, "openai/whisper-small").unwrap();
        assert_ne!(found, repo.join("snapshots").join("partial"));
        let missing = find_snapshot_in(&tmp, ModelId::KotobaV2.repo_id()).unwrap_err().to_string();
        assert!(missing.contains("hf download kotoba-tech/kotoba-whisper-v2.0"), "{missing}");
        assert!(resolve(repo.join("snapshots").join("partial").to_str().unwrap()).is_err());
        assert!(resolve(repo.join("snapshots").join("bbb").to_str().unwrap()).is_ok());
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn names_parse() {
        assert_eq!("small".parse::<ModelId>(), Ok(ModelId::Small));
        assert_eq!("openai/whisper-large-v3-turbo".parse::<ModelId>(), Ok(ModelId::LargeV3Turbo));
        assert_eq!("turbo".parse::<ModelId>(), Ok(ModelId::LargeV3Turbo));
        assert_eq!("kotoba-v2".parse::<ModelId>(), Ok(ModelId::KotobaV2));
        assert!("tiny".parse::<ModelId>().is_err());
        for id in ModelId::ALL {
            assert_eq!(id.to_string().parse::<ModelId>(), Ok(id));
        }
        assert_eq!(ModelId::preference(Some(Language::Japanese), false)[0], ModelId::KotobaV2);
        assert_eq!(ModelId::preference(Some(Language::Japanese), true)[0], ModelId::Small);
        for cpu in [true, false] {
            assert!(ModelId::preference(None, cpu).iter().all(|m| m.multilingual()));
            assert!(ModelId::preference(Some(Language::Korean), cpu).iter().all(|m| m.multilingual()));
        }
    }
}

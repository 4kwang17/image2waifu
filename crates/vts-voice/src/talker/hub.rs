//! Finding downloaded Qwen3-TTS snapshots in the Hugging Face cache.
//!
//! The layout is the one `huggingface_hub` and the `hf-hub` crate write:
//! `<cache>/models--<org>--<name>/refs/main` names a commit and
//! `<cache>/models--<org>--<name>/snapshots/<commit>/` holds its files. The
//! cache is `$HF_HUB_CACHE`, else `$HF_HOME/hub`, else
//! `$XDG_CACHE_HOME/huggingface/hub`, else `~/.cache/huggingface/hub`, as
//! `huggingface_hub` resolves it. Nothing is downloaded here.

use std::path::{Path, PathBuf};

use crate::Error;

/// The Qwen3-TTS checkpoints this crate runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Checkpoint {
    /// `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`: a voice from a description.
    VoiceDesign1_7B,
    /// `Qwen/Qwen3-TTS-12Hz-1.7B-Base`: a voice from a reference clip.
    Base1_7B,
    /// `Qwen/Qwen3-TTS-12Hz-0.6B-Base`: the same, smaller and faster.
    Base0_6B,
}

impl Checkpoint {
    pub const ALL: [Checkpoint; 3] = [Checkpoint::VoiceDesign1_7B, Checkpoint::Base1_7B, Checkpoint::Base0_6B];

    /// The Hugging Face repository id.
    pub fn repo_id(self) -> &'static str {
        match self {
            Checkpoint::VoiceDesign1_7B => "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
            Checkpoint::Base1_7B => "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
            Checkpoint::Base0_6B => "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        }
    }

    /// The checkpoint with this repository id.
    pub fn from_repo_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|c| c.repo_id() == id)
    }

    /// Its snapshot directory in the local cache.
    pub fn locate(self) -> Result<PathBuf, Error> {
        find_snapshot(self.repo_id())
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

/// The snapshot directory of `repo_id` (`org/name`) in the cache: the one
/// `refs/main` names, else the only (or newest) snapshot with a `config.json`.
pub fn find_snapshot(repo_id: &str) -> Result<PathBuf, Error> {
    let cache =
        cache_dir().ok_or_else(|| Error::ModelNotFound(format!("{repo_id}: no Hugging Face cache directory")))?;
    find_snapshot_in(&cache, repo_id)
}

/// [`find_snapshot`] in a given cache directory.
pub fn find_snapshot_in(cache: &Path, repo_id: &str) -> Result<PathBuf, Error> {
    let repo = cache.join(format!("models--{}", repo_id.replace('/', "--")));
    let not_found = || Error::ModelNotFound(format!("{repo_id} is not in {}", cache.display()));
    if let Ok(commit) = std::fs::read_to_string(repo.join("refs").join("main")) {
        let dir = repo.join("snapshots").join(commit.trim());
        if dir.join("config.json").is_file() {
            return Ok(dir);
        }
    }
    let entries = std::fs::read_dir(repo.join("snapshots")).map_err(|_| not_found())?;
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    for entry in entries.flatten() {
        let dir = entry.path();
        if !dir.join("config.json").is_file() {
            continue;
        }
        let time = entry.metadata().and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH);
        if best.as_ref().is_none_or(|(t, _)| time > *t) {
            best = Some((time, dir));
        }
    }
    best.map(|(_, d)| d).ok_or_else(not_found)
}

/// A model directory: an explicit path, else the cached snapshot.
pub fn resolve(explicit: Option<&Path>, checkpoint: Checkpoint) -> Result<PathBuf, Error> {
    match explicit {
        Some(dir) if dir.join("config.json").is_file() => Ok(dir.to_owned()),
        Some(dir) => Err(Error::ModelNotFound(format!("{} has no config.json", dir.display()))),
        None => checkpoint.locate(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_snapshot_refs_main_names() {
        let tmp = std::env::temp_dir().join(format!("vts-voice-hub-{}", std::process::id()));
        let repo = tmp.join("models--Qwen--Qwen3-TTS-12Hz-0.6B-Base");
        for commit in ["aaa", "bbb"] {
            std::fs::create_dir_all(repo.join("snapshots").join(commit)).unwrap();
            std::fs::write(repo.join("snapshots").join(commit).join("config.json"), "{}").unwrap();
        }
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs").join("main"), "aaa\n").unwrap();
        let found = find_snapshot_in(&tmp, Checkpoint::Base0_6B.repo_id()).unwrap();
        assert_eq!(found, repo.join("snapshots").join("aaa"));
        assert!(find_snapshot_in(&tmp, Checkpoint::Base1_7B.repo_id()).is_err());
        std::fs::remove_dir_all(&tmp).unwrap();
    }
}

//! The user's characters: one project folder each (`vts-project`), in the
//! characters folder, plus folders elsewhere the user opened by path. A
//! page names a character by an id made from its folder's path, so no
//! request ever carries a path.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

use anyhow::Context as _;
use vts_project::{Fingerprint, ProjectDir, Stage, Status};

/// A character, as the list shows it.
#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    pub id: String,
    pub root: PathBuf,
    pub name: String,
    /// Whether it has a picture to show.
    pub has_picture: bool,
    pub statuses: [(Stage, Status); 5],
    /// When its `project.json` last changed.
    pub changed: SystemTime,
}

/// A character folder that could not be opened, and why.
#[derive(Debug, Clone, PartialEq)]
pub struct Unreadable {
    pub root: PathBuf,
    pub why: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Library {
    /// Where new characters are made.
    pub dir: PathBuf,
    /// Character folders elsewhere.
    pub others: Vec<PathBuf>,
}

/// The id of the character in `root`: the start of the SHA-256 of its
/// absolute path.
pub fn id_of(root: &Path) -> String {
    let root = std::path::absolute(root).unwrap_or_else(|_| root.to_owned());
    Fingerprint::of(root.to_string_lossy().as_bytes()).short(12)
}

impl Library {
    /// Every character folder: those in the characters folder and the
    /// others, each once.
    fn roots(&self) -> Vec<PathBuf> {
        let mut roots: Vec<PathBuf> = std::fs::read_dir(&self.dir)
            .map(|entries| entries.flatten().map(|e| e.path()).filter(|p| ProjectDir::is_project(p)).collect())
            .unwrap_or_default();
        for other in &self.others {
            let other = std::path::absolute(other).unwrap_or_else(|_| other.clone());
            if !roots.contains(&other) {
                roots.push(other);
            }
        }
        roots
    }

    /// The characters, the most recently changed first, and the folders
    /// that could not be opened.
    pub fn list(&self) -> (Vec<Entry>, Vec<Unreadable>) {
        let (mut entries, mut unreadable) = (Vec::new(), Vec::new());
        for root in self.roots() {
            match ProjectDir::open(&root) {
                Ok(dir) => {
                    let project = dir.project();
                    let changed = std::fs::metadata(dir.layout().project_file())
                        .and_then(|m| m.modified())
                        .unwrap_or(SystemTime::UNIX_EPOCH);
                    entries.push(Entry {
                        id: id_of(&root),
                        name: project.name.clone(),
                        has_picture: dir.picture_path().is_some_and(|p| p.is_file()),
                        statuses: project.statuses(),
                        changed,
                        root,
                    });
                }
                Err(error) => unreadable.push(Unreadable { root, why: error.to_string() }),
            }
        }
        entries.sort_by(|a, b| b.changed.cmp(&a.changed).then_with(|| a.name.cmp(&b.name)));
        (entries, unreadable)
    }

    /// The folder of the character with `id`.
    pub fn find(&self, id: &str) -> Option<PathBuf> {
        self.roots().into_iter().find(|root| id_of(root) == id)
    }

    /// Makes a character named `name` in a new folder named after it.
    pub fn create(&self, name: &str) -> anyhow::Result<PathBuf> {
        let name = name.trim();
        anyhow::ensure!(!name.is_empty(), "give the character a name");
        anyhow::ensure!(name.chars().count() <= 80, "the name is too long (80 characters at most)");
        std::fs::create_dir_all(&self.dir).with_context(|| format!("cannot create {}", self.dir.display()))?;
        let base = folder_name(name);
        let root = (1..1000)
            .map(|n| self.dir.join(if n == 1 { base.clone() } else { format!("{base}-{n}") }))
            .find(|path| !path.exists())
            .context("too many characters with this name")?;
        ProjectDir::create(&root, name)?;
        Ok(root)
    }
}

/// A folder name for a character's name: its letters and digits (Korean
/// and Japanese ones too), other runs of characters as one `-`.
pub fn folder_name(name: &str) -> String {
    let mut out = String::new();
    for c in name.trim().chars() {
        if c.is_alphanumeric() {
            out.push(c);
        } else if !out.ends_with('-') && !out.is_empty() {
            out.push('-');
        }
    }
    let out = out.trim_end_matches('-');
    if out.is_empty() { "character".to_owned() } else { out.to_owned() }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("vts-web-library-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn folder_names_keep_letters_of_any_script() {
        assert_eq!(folder_name("  Luna Nightfall! "), "Luna-Nightfall");
        assert_eq!(folder_name("루나 / ルナ"), "루나-ルナ");
        assert_eq!(folder_name("../../etc"), "etc");
        assert_eq!(folder_name("???"), "character");
    }

    #[test]
    fn characters_are_made_listed_and_found_by_id() {
        let dir = scratch("list");
        let library = Library { dir: dir.join("characters"), others: Vec::new() };
        assert_eq!(library.list(), (Vec::new(), Vec::new()), "no folder yet: no characters");
        let luna = library.create("Luna").unwrap();
        let second = library.create(" Luna ").unwrap();
        assert_eq!((luna.file_name().unwrap(), second.file_name().unwrap()), ("Luna".as_ref(), "Luna-2".as_ref()));
        assert!(library.create("  ").is_err());
        // A folder that is not a character, and one elsewhere.
        std::fs::create_dir_all(library.dir.join("notes")).unwrap();
        let elsewhere = dir.join("elsewhere");
        ProjectDir::create(&elsewhere, "미카").unwrap();
        let library = Library { others: vec![elsewhere.clone(), luna.clone()], ..library };
        let (entries, unreadable) = library.list();
        assert!(unreadable.is_empty());
        let mut names: Vec<&str> = entries.iter().map(|e| e.name.as_str()).collect();
        names.sort_unstable();
        assert_eq!(names, ["Luna", "Luna", "미카"], "each folder once");
        let entry = entries.iter().find(|e| e.root == elsewhere).unwrap();
        assert_eq!(entry.id.len(), 12);
        assert!(!entry.has_picture && entry.statuses[0] == (Stage::Picture, Status::Pending));
        assert_eq!(library.find(&entry.id), Some(elsewhere));
        assert_eq!(library.find("../../etc"), None);
        assert_eq!(library.find(""), None);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_folder_that_cannot_be_opened_is_listed_with_why() {
        let dir = scratch("broken");
        let library = Library { dir: dir.clone(), others: Vec::new() };
        let root = library.create("Kemo").unwrap();
        std::fs::write(root.join("project.json"), "{ not json").unwrap();
        let (entries, unreadable) = library.list();
        assert!(entries.is_empty());
        assert_eq!(unreadable.len(), 1);
        assert_eq!(unreadable[0].root, root);
        std::fs::remove_dir_all(dir).unwrap();
    }
}

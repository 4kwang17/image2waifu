//! The project folder (native only): where each stage's files live, writing
//! and fingerprinting them, noticing files changed outside the app, and the
//! step boundaries of the persona and voice stages.
//!
//! ```text
//! <project>/
//!   project.json            Project: results, approvals, history, settings
//!   picture.png             the source picture (.png, .jpg, .jpeg or .webp)
//!   layers/                 the layer set: <role>.png, preview.png, mapping.json
//!   model.vts.json          the rigged model
//!   model.rig.json          the rig report
//!   persona.json            the character card (vts-persona's format)
//!   voice-description.txt   the persona's voice description, for the voice step
//!   voice.json              the voice profile (vts-voice's format)
//!   voice.wav               its reference clip: the voice itself
//!   seethrough/             what the layer split command wrote
//! ```
//!
//! A stage's new result is made off the UI thread as a [`Staged`]: its files
//! in memory and their fingerprints, nothing written yet. The UI thread then
//! hands it to [`ProjectDir::commit`], which checks that the stage may still
//! run and that its inputs are still the ones the result was made from,
//! then writes the files and records them in one step; a result the project
//! refuses never touches the folder. The `set_*` methods stage and commit
//! at once.
//!
//! A project folder may come from someone else, so it is not trusted:
//! links in it are refused, `project.json` has a size limit, every write
//! goes through a new temporary file, and a layer source it names stays
//! inside it unless it is absolute.

use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use vts_layers::{LayerSet, LayersError, Role, seethrough};
use vts_model::{Model, ModelError};

use crate::fingerprint::{Fingerprint, Fingerprints};
use crate::output::{FILES, VOICE_DESCRIPTION};
use crate::project::{PICTURE_EXTENSIONS, Project, ProjectError, Settings};
use crate::stage::Stage;

const PROJECT_FILE: &str = "project.json";
const LAYERS_DIR: &str = "layers";
const PREVIEW_FILE: &str = "preview.png";
const MAPPING_FILE: &str = "mapping.json";
const MODEL_FILE: &str = "model.vts.json";
const RIG_REPORT_FILE: &str = "model.rig.json";
const PERSONA_FILE: &str = "persona.json";
const VOICE_DESCRIPTION_FILE: &str = "voice-description.txt";
const VOICE_FILE: &str = "voice.json";
const VOICE_CLIP_FILE: &str = "voice.wav";
const SEETHROUGH_DIR: &str = "seethrough";

/// The largest `project.json` read (a real one is a few kB; a folder from
/// someone else could hold anything).
const PROJECT_FILE_LIMIT: u64 = 16 << 20;

#[derive(Debug, thiserror::Error)]
pub enum DirError {
    #[error("cannot access {}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("cannot read {}", path.display())]
    Project {
        path: PathBuf,
        #[source]
        source: ProjectError,
    },
    #[error(transparent)]
    Rules(#[from] ProjectError),
    #[error(transparent)]
    Layers(#[from] LayersError),
    #[error(transparent)]
    Model(#[from] ModelError),
    #[error("{0}")]
    Invalid(String),
    /// A link where a project keeps its own files: following it could read
    /// or overwrite files outside the project.
    #[error(
        "{} is a symbolic link: a project's files and folders must be its own, not links to elsewhere",
        path.display()
    )]
    Link { path: PathBuf },
    /// `project.json` is not what this app last read or wrote: another
    /// program saved the project meanwhile, and saving would lose that.
    #[error(
        "{} was changed by another program since this project was opened (`vts project`, or the project open \
         in another window): open the project again",
        path.display()
    )]
    Changed { path: PathBuf },
}

fn io(path: &Path) -> impl FnOnce(std::io::Error) -> DirError + '_ {
    move |source| DirError::Io { path: path.to_owned(), source }
}

/// Seconds since the Unix epoch, for the history.
fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// Writes `bytes` to `path` through a new temporary file beside it: a name
/// no other writer uses, created only where nothing has that name (so a link
/// planted there is never followed), flushed to the disk, then renamed over
/// `path` (which replaces a link at `path` rather than following it), and
/// the folder flushed too. A crash leaves the old file or the new one,
/// never half of one.
fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), DirError> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = path.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let mut attempts = 0;
    let (tmp, mut file) = loop {
        let tmp = dir.join(format!(".{name}.{}-{}.tmp", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        match OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(file) => break (tmp, file),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && attempts < 100 => attempts += 1,
            Err(e) => return Err(DirError::Io { path: tmp, source: e }),
        }
    };
    let written = file.write_all(bytes).and_then(|()| file.sync_all());
    drop(file);
    if let Err(e) = written.and_then(|()| fs::rename(&tmp, path)) {
        let _ = fs::remove_file(&tmp);
        return Err(DirError::Io { path: path.to_owned(), source: e });
    }
    sync_dir(dir);
    Ok(())
}

/// Flushes `dir`'s entries (a rename into it) to the disk where the
/// platform allows it (not on Windows, which cannot open a folder as a
/// file; its renames are durable on NTFS).
fn sync_dir(dir: &Path) {
    #[cfg(unix)]
    if let Ok(dir) = fs::File::open(dir) {
        let _ = dir.sync_all();
    }
    #[cfg(not(unix))]
    let _ = dir;
}

fn remove_if_present(path: &Path) -> Result<(), DirError> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(DirError::Io { path: path.to_owned(), source: e }),
    }
}

/// Refuses a symbolic link at `path` (nothing there is fine).
fn refuse_link(path: &Path) -> Result<(), DirError> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(DirError::Link { path: path.to_owned() }),
        Ok(_) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(DirError::Io { path: path.to_owned(), source: e }),
    }
}

/// Reads `path`, or `None` when there is no such file.
fn read_if_present(path: &Path) -> Result<Option<Vec<u8>>, DirError> {
    match fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(DirError::Io { path: path.to_owned(), source: e }),
    }
}

/// Reads `project.json`, refusing one too large to be one.
fn read_project_file(path: &Path) -> Result<Vec<u8>, DirError> {
    let size = fs::metadata(path).map_err(io(path))?.len();
    if size > PROJECT_FILE_LIMIT {
        return Err(DirError::Invalid(format!(
            "{} is {size} bytes: too large to be a project file (at most {PROJECT_FILE_LIMIT})",
            path.display()
        )));
    }
    fs::read(path).map_err(io(path))
}

fn files(fingerprint: Fingerprint) -> Fingerprints {
    [(FILES.to_owned(), fingerprint)].into()
}

/// Whether `name` is a role layer's file name (`face.png`, `eye_L.png`).
fn is_role_file(name: &str) -> bool {
    name.strip_suffix(".png").is_some_and(|stem| stem.parse::<Role>().is_ok())
}

/// `path` made absolute and its `.` and `..` resolved by name (a project
/// keeps no links, so names are enough).
fn lexical(path: &Path) -> PathBuf {
    let path = std::path::absolute(path).unwrap_or_else(|_| path.to_owned());
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other),
        }
    }
    out
}

/// A file's name for a history note: the name alone, so a shared project
/// does not carry the paths of the machine it was made on.
fn short_name(path: &Path) -> String {
    path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned())
}

/// What the persona step reads.
#[derive(Debug, Clone, PartialEq)]
pub struct PersonaInput {
    /// The source picture, for a vision model.
    pub picture: PathBuf,
    /// The project's (the character's) name.
    pub name: String,
    /// Feedback on the last draft, oldest first, for the next one.
    pub feedback: Vec<String>,
}

/// What the persona step hands back.
#[derive(Debug, Clone, PartialEq)]
pub struct PersonaOutput {
    /// The character card, written as `persona.json`; its format is
    /// vts-persona's.
    pub card: Vec<u8>,
    /// How the character sounds, in words: what the voice step designs the
    /// voice from. Written as `voice-description.txt`; only a change to it
    /// makes the voice stale.
    pub voice_description: String,
}

/// What the voice step reads.
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceInput {
    /// The persona's voice description.
    pub voice_description: String,
    /// The character card, for anything else the voice needs from it
    /// (languages, the character's age).
    pub card: PathBuf,
    /// Feedback on the last voice, oldest first.
    pub feedback: Vec<String>,
}

/// What the voice step hands back.
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceOutput {
    /// The voice profile, written as `voice.json`; its format is
    /// vts-voice's.
    pub profile: Vec<u8>,
    /// The voice's reference clip (a WAV file), written as `voice.wav`
    /// beside the profile, which names it. A voice designed from a
    /// description is this clip; the profile's embeddings are made from it.
    pub clip: Option<Vec<u8>>,
}

/// The name the voice profile gives its reference clip in a project.
pub const VOICE_CLIP: &str = VOICE_CLIP_FILE;

/// A new result of one stage, its files in memory: made anywhere (a
/// background job), written only by [`ProjectDir::commit`].
#[derive(Debug, Clone, PartialEq)]
pub struct Staged {
    stage: Stage,
    /// The files to write, by their path in the project folder
    /// (`/`-separated), in writing order.
    files: Vec<(String, Vec<u8>)>,
    /// Files this result removes when they are there.
    remove: Vec<String>,
    /// For the layers: the role files written; any other role file in
    /// `layers/` is removed.
    roles: Option<Vec<String>>,
    /// For the picture: its file name.
    picture: Option<String>,
    fingerprints: Fingerprints,
    /// The stage's inputs the result was made from, when the maker noted
    /// them ([`Staged::made_from`]).
    made_from: Option<Fingerprints>,
}

impl Staged {
    fn new(stage: Stage, files: Vec<(String, Vec<u8>)>, fingerprints: Fingerprints) -> Self {
        Self { stage, files, remove: Vec::new(), roles: None, picture: None, fingerprints, made_from: None }
    }

    /// The picture at `source` (PNG, JPEG or WebP, by its extension), as
    /// `picture.<ext>`; a picture of another type goes.
    pub fn picture(source: &Path) -> Result<Self, DirError> {
        let ext = source.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).unwrap_or_default();
        if !PICTURE_EXTENSIONS.contains(&ext.as_str()) {
            return Err(DirError::Invalid(format!(
                "{} is not a picture this app takes: use a .png, .jpg or .webp file",
                source.display()
            )));
        }
        let bytes = fs::read(source).map_err(io(source))?;
        let name = format!("picture.{ext}");
        let fingerprints = files(Fingerprint::of(&bytes));
        let mut staged = Self::new(Stage::Picture, vec![(name.clone(), bytes)], fingerprints);
        staged.remove = PICTURE_EXTENSIONS.iter().filter(|e| **e != ext).map(|e| format!("picture.{e}")).collect();
        staged.picture = Some(name);
        Ok(staged)
    }

    /// The layer set as `layers/<role>.png` (the role files it does not
    /// have go), its flattened `preview.png`, and the See-through `mapping`
    /// report (JSON) if there is one, else an old one goes. The PNGs are
    /// encoded as `LayerSet::save_dir` writes them, byte for byte.
    pub fn layers(set: &LayerSet, mapping: Option<&str>) -> Result<Self, DirError> {
        if set.is_empty() {
            return Err(DirError::Invalid("the layer set has no layers".to_owned()));
        }
        let mut layers = set
            .iter()
            .map(|(role, image)| Ok((format!("{role}.png"), png(image)?)))
            .collect::<Result<Vec<_>, DirError>>()?;
        layers.sort();
        let fingerprint = Fingerprint::of_parts(layers.iter().map(|(name, bytes)| (name.as_str(), bytes.as_slice())));
        let roles = layers.iter().map(|(name, _)| name.clone()).collect();
        let mut written: Vec<(String, Vec<u8>)> =
            layers.into_iter().map(|(name, bytes)| (format!("{LAYERS_DIR}/{name}"), bytes)).collect();
        written.push((format!("{LAYERS_DIR}/{PREVIEW_FILE}"), png(&set.flatten())?));
        let mapping_name = format!("{LAYERS_DIR}/{MAPPING_FILE}");
        let mut staged = Self::new(Stage::Layers, written, files(fingerprint));
        match mapping {
            Some(json) => staged.files.push((mapping_name, json.as_bytes().to_vec())),
            None => staged.remove.push(mapping_name),
        }
        staged.roles = Some(roles);
        Ok(staged)
    }

    /// The model and its rig report (JSON).
    pub fn model(model: &Model, report_json: &str) -> Result<Self, DirError> {
        let json = model.to_json()?.into_bytes();
        let fingerprints = files(Fingerprint::of(&json));
        let written =
            vec![(MODEL_FILE.to_owned(), json), (RIG_REPORT_FILE.to_owned(), report_json.as_bytes().to_vec())];
        Ok(Self::new(Stage::Rig, written, fingerprints))
    }

    /// The character card and its voice description.
    pub fn persona(output: &PersonaOutput) -> Self {
        let description = output.voice_description.trim().as_bytes().to_vec();
        let fingerprints = persona_fingerprints(&output.card, &description);
        let written =
            vec![(PERSONA_FILE.to_owned(), output.card.clone()), (VOICE_DESCRIPTION_FILE.to_owned(), description)];
        Self::new(Stage::Persona, written, fingerprints)
    }

    /// The voice profile and its clip (an old clip goes when there is
    /// none).
    pub fn voice(output: &VoiceOutput) -> Self {
        let fingerprints = voice_fingerprints(&output.profile, output.clip.as_deref());
        let mut written = Vec::new();
        if let Some(clip) = &output.clip {
            written.push((VOICE_CLIP_FILE.to_owned(), clip.clone()));
        }
        written.push((VOICE_FILE.to_owned(), output.profile.clone()));
        let mut staged = Self::new(Stage::Voice, written, fingerprints);
        if output.clip.is_none() {
            staged.remove.push(VOICE_CLIP_FILE.to_owned());
        }
        staged
    }

    /// Notes the stage's inputs as they were when the result was started
    /// (`Project::current_inputs`): [`ProjectDir::commit`] then refuses it
    /// if they have changed since.
    #[must_use]
    pub fn made_from(mut self, inputs: Fingerprints) -> Self {
        self.made_from = Some(inputs);
        self
    }

    pub fn stage(&self) -> Stage {
        self.stage
    }

    /// The fingerprints the result is recorded with.
    pub fn fingerprints(&self) -> &Fingerprints {
        &self.fingerprints
    }

    /// The fingerprint of the result's files (`files`): what a view of it
    /// is tagged with.
    pub fn fingerprint(&self) -> Fingerprint {
        self.fingerprints[FILES]
    }

    /// A staged file's bytes, by its path in the project folder
    /// (`picture.png`, `persona.json`, `layers/face.png`).
    pub fn file(&self, name: &str) -> Option<&[u8]> {
        self.files.iter().find(|(n, _)| n == name).map(|(_, bytes)| bytes.as_slice())
    }

    /// For the picture: its file name in the project.
    pub fn picture_name(&self) -> Option<&str> {
        self.picture.as_deref()
    }
}

/// `image` as a PNG file's bytes, encoded as `RgbaImage::save` does.
fn png(image: &image::RgbaImage) -> Result<Vec<u8>, DirError> {
    let mut bytes = Vec::new();
    image
        .write_to(&mut std::io::Cursor::new(&mut bytes), image::ImageFormat::Png)
        .map_err(|e| DirError::Invalid(format!("cannot encode a layer as PNG: {e}")))?;
    Ok(bytes)
}

/// Where a project's files live. Paths only, so background jobs can take a
/// copy and read a stage's files off the UI thread.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    root: PathBuf,
}

impl Layout {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn project_file(&self) -> PathBuf {
        self.root.join(PROJECT_FILE)
    }

    /// The picture named `name` (`picture.png`).
    pub fn picture(&self, name: &str) -> PathBuf {
        self.root.join(name)
    }

    pub fn layers_dir(&self) -> PathBuf {
        self.root.join(LAYERS_DIR)
    }

    /// The layers flattened, as `vts layers` writes it.
    pub fn layer_preview(&self) -> PathBuf {
        self.layers_dir().join(PREVIEW_FILE)
    }

    /// The See-through mapping's report (`vts_layers::seethrough::Report`
    /// as JSON), when the layers were mapped from See-through output.
    pub fn mapping(&self) -> PathBuf {
        self.layers_dir().join(MAPPING_FILE)
    }

    pub fn model(&self) -> PathBuf {
        self.root.join(MODEL_FILE)
    }

    pub fn rig_report(&self) -> PathBuf {
        self.root.join(RIG_REPORT_FILE)
    }

    pub fn persona(&self) -> PathBuf {
        self.root.join(PERSONA_FILE)
    }

    pub fn voice_description(&self) -> PathBuf {
        self.root.join(VOICE_DESCRIPTION_FILE)
    }

    pub fn voice(&self) -> PathBuf {
        self.root.join(VOICE_FILE)
    }

    /// The voice's reference clip, `voice.wav`.
    pub fn voice_clip(&self) -> PathBuf {
        self.root.join(VOICE_CLIP_FILE)
    }

    /// Where the layer split command writes (`docs/design/app.md` 3.3).
    pub fn seethrough_dir(&self) -> PathBuf {
        self.root.join(SEETHROUGH_DIR)
    }

    /// How a layer source folder is kept in the settings: relative to the
    /// project folder (`seethrough/mika`, `/`-separated) when it is inside
    /// it, so the project can move or be copied; else absolute, a folder
    /// elsewhere on this machine.
    pub fn source_text(&self, dir: &Path) -> String {
        let dir = lexical(dir);
        match dir.strip_prefix(lexical(&self.root)) {
            Ok(inside) if !inside.as_os_str().is_empty() => {
                inside.components().map(|c| c.as_os_str().to_string_lossy()).collect::<Vec<_>>().join("/")
            }
            _ => dir.display().to_string(),
        }
    }

    /// The folder a layer source in the settings names: a relative one
    /// inside the project folder (refused if it climbs out of it), an
    /// absolute one as it is.
    pub fn resolve_source(&self, source: &str) -> Result<PathBuf, DirError> {
        let path = Path::new(source);
        if path.is_absolute() {
            return Ok(path.to_owned());
        }
        if source.trim().is_empty() || path.components().any(|c| !matches!(c, Component::Normal(_))) {
            return Err(DirError::Invalid(format!(
                "the layer source {source:?} must be a folder inside the project, or an absolute path"
            )));
        }
        Ok(self.root.join(path))
    }

    /// A short description of `dir` for a history note: its path in the
    /// project, or its name when it is elsewhere.
    pub fn note_name(&self, dir: &Path) -> String {
        let text = self.source_text(dir);
        if Path::new(&text).is_absolute() { short_name(dir) } else { text }
    }

    /// Refuses links where the project keeps its own files and folders.
    pub fn check_links(&self) -> Result<(), DirError> {
        let mut paths = vec![
            self.project_file(),
            self.layers_dir(),
            self.model(),
            self.rig_report(),
            self.persona(),
            self.voice_description(),
            self.voice(),
            self.voice_clip(),
            self.seethrough_dir(),
        ];
        paths.extend(PICTURE_EXTENSIONS.iter().map(|ext| self.picture(&format!("picture.{ext}"))));
        for path in &paths {
            refuse_link(path)?;
        }
        for dir in [self.layers_dir(), self.seethrough_dir()] {
            let Ok(entries) = fs::read_dir(&dir) else { continue };
            for entry in entries {
                refuse_link(&entry.map_err(io(&dir))?.path())?;
            }
        }
        Ok(())
    }

    /// Writes `staged`'s files (each through a temporary file) and removes
    /// the ones it replaces.
    fn write_staged(&self, staged: &Staged) -> Result<(), DirError> {
        let layers = self.layers_dir();
        if staged.roles.is_some() {
            refuse_link(&layers)?;
            fs::create_dir_all(&layers).map_err(io(&layers))?;
        }
        for (name, bytes) in &staged.files {
            write_atomic(&self.root.join(name), bytes)?;
        }
        if let Some(roles) = &staged.roles {
            for entry in fs::read_dir(&layers).map_err(io(&layers))? {
                let path = entry.map_err(io(&layers))?.path();
                let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
                if is_role_file(name) && !roles.iter().any(|r| r == name) {
                    remove_if_present(&path)?;
                }
            }
        }
        for name in &staged.remove {
            remove_if_present(&self.root.join(name))?;
        }
        Ok(())
    }

    /// The fingerprints of `stage`'s files as they are on disk, `None` when
    /// it has none. `picture` is the picture's recorded file name; without
    /// one, any `picture.<ext>` is taken.
    pub fn fingerprints(&self, stage: Stage, picture: Option<&str>) -> Result<Option<Fingerprints>, DirError> {
        let one = |path: PathBuf| Ok(read_if_present(&path)?.map(|bytes| files(Fingerprint::of(&bytes))));
        match stage {
            Stage::Picture => match self.current_picture(picture) {
                Some(name) => one(self.picture(&name)),
                None => Ok(None),
            },
            Stage::Layers => self.layer_fingerprints(),
            Stage::Rig => one(self.model()),
            Stage::Persona => {
                let Some(card) = read_if_present(&self.persona())? else {
                    return Ok(None);
                };
                let description = read_if_present(&self.voice_description())?.unwrap_or_default();
                let description = String::from_utf8_lossy(&description);
                Ok(Some(persona_fingerprints(&card, description.trim().as_bytes())))
            }
            Stage::Voice => {
                let Some(profile) = read_if_present(&self.voice())? else {
                    return Ok(None);
                };
                let clip = read_if_present(&self.voice_clip())?;
                Ok(Some(voice_fingerprints(&profile, clip.as_deref())))
            }
        }
    }

    /// The picture's file name: `recorded` while that file exists, else
    /// any `picture.<ext>` in the folder.
    fn current_picture(&self, recorded: Option<&str>) -> Option<String> {
        recorded.filter(|name| self.picture(name).is_file()).map(str::to_owned).or_else(|| {
            PICTURE_EXTENSIONS.iter().map(|ext| format!("picture.{ext}")).find(|n| self.picture(n).is_file())
        })
    }

    /// The fingerprint of the role layers (`<role>.png`, by file name), not
    /// of the preview or the mapping report, which follow from them.
    fn layer_fingerprints(&self) -> Result<Option<Fingerprints>, DirError> {
        let dir = self.layers_dir();
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(DirError::Io { path: dir, source: e }),
        };
        let mut layers = Vec::new();
        for entry in entries {
            let path = entry.map_err(io(&dir))?.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()).map(str::to_owned) else {
                continue;
            };
            if is_role_file(&name) && path.is_file() {
                layers.push((name, fs::read(&path).map_err(io(&path))?));
            }
        }
        if layers.is_empty() {
            return Ok(None);
        }
        layers.sort();
        let fingerprint = Fingerprint::of_parts(layers.iter().map(|(name, bytes)| (name.as_str(), bytes.as_slice())));
        Ok(Some(files(fingerprint)))
    }
}

/// The profile's fingerprint, or the profile's and the clip's together.
fn voice_fingerprints(profile: &[u8], clip: Option<&[u8]>) -> Fingerprints {
    files(match clip {
        Some(clip) => Fingerprint::of_parts([(VOICE_FILE, profile), (VOICE_CLIP_FILE, clip)]),
        None => Fingerprint::of(profile),
    })
}

fn persona_fingerprints(card: &[u8], description: &[u8]) -> Fingerprints {
    [(FILES.to_owned(), Fingerprint::of(card)), (VOICE_DESCRIPTION.to_owned(), Fingerprint::of(description))].into()
}

/// A character project folder and its `project.json`.
#[derive(Debug, Clone)]
pub struct ProjectDir {
    layout: Layout,
    project: Project,
    /// The fingerprint of `project.json` as this app last read or wrote it:
    /// a save first checks that the file is still that.
    saved: Fingerprint,
}

impl ProjectDir {
    /// Starts a project called `name` in `root`, which must be an empty
    /// folder or not exist yet.
    pub fn create(root: &Path, name: &str) -> Result<Self, DirError> {
        let name = name.trim();
        if name.is_empty() {
            return Err(DirError::Invalid("a project needs a name".to_owned()));
        }
        if Self::is_project(root) {
            return Err(DirError::Invalid(format!("{} already holds a project: open it instead", root.display())));
        }
        if root.exists() {
            let mut entries = fs::read_dir(root).map_err(io(root))?;
            if entries.next().is_some() {
                return Err(DirError::Invalid(format!(
                    "{} is not empty: choose an empty folder for a new project",
                    root.display()
                )));
            }
        }
        fs::create_dir_all(root).map_err(io(root))?;
        let layout = Layout::new(root);
        let project = Project::new(name);
        let json = project.to_json()?;
        write_atomic(&layout.project_file(), json.as_bytes())?;
        Ok(Self { layout, project, saved: Fingerprint::of(json.as_bytes()) })
    }

    /// Opens the project in `root`. Call [`ProjectDir::sync`] next to
    /// notice files changed since it was saved. A project holding links
    /// where its files go is refused.
    pub fn open(root: &Path) -> Result<Self, DirError> {
        let layout = Layout::new(root);
        layout.check_links()?;
        let path = layout.project_file();
        let bytes = read_project_file(&path)?;
        let text = String::from_utf8_lossy(&bytes);
        let project = Project::from_json(&text).map_err(|source| DirError::Project { path, source })?;
        Ok(Self { layout, project, saved: Fingerprint::of(&bytes) })
    }

    /// Whether `root` holds a `project.json`.
    pub fn is_project(root: &Path) -> bool {
        root.join(PROJECT_FILE).is_file()
    }

    pub fn root(&self) -> &Path {
        self.layout.root()
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    pub fn project(&self) -> &Project {
        &self.project
    }

    /// Writes `project.json` (it is also written after every change).
    pub fn save(&mut self) -> Result<(), DirError> {
        let project = self.project.clone();
        self.write_project(&project)
    }

    /// Checks `project`, then writes it as `project.json`, unless another
    /// program changed the file since this one last read or wrote it.
    fn write_project(&mut self, project: &Project) -> Result<(), DirError> {
        let json = project.to_json()?;
        self.check_unchanged()?;
        write_atomic(&self.layout.project_file(), json.as_bytes())?;
        self.saved = Fingerprint::of(json.as_bytes());
        Ok(())
    }

    /// Refuses when `project.json` is not what this app last read or wrote
    /// (a file deleted meanwhile is simply written again).
    fn check_unchanged(&self) -> Result<(), DirError> {
        let path = self.layout.project_file();
        match fs::metadata(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            _ => {}
        }
        if Fingerprint::of(&read_project_file(&path)?) != self.saved {
            return Err(DirError::Changed { path });
        }
        Ok(())
    }

    /// Applies `change` to a copy of the project and saves it; the project
    /// changes only once it is saved, so a refused change or a failed save
    /// leaves it as it was.
    fn change(&mut self, change: impl FnOnce(&mut Project) -> Result<(), ProjectError>) -> Result<(), DirError> {
        let mut next = self.project.clone();
        change(&mut next)?;
        self.write_project(&next)?;
        self.project = next;
        Ok(())
    }

    /// The picture's path, once there is one.
    pub fn picture_path(&self) -> Option<PathBuf> {
        self.project.picture.as_deref().map(|name| self.layout.picture(name))
    }

    /// Compares every stage's files with the fingerprints the project
    /// recorded and records each difference (edited, found where there was
    /// no result, gone), and the picture's file name if it changed (renamed
    /// to another type with the same bytes), saving if anything changed.
    /// Returns the stages whose files changed.
    pub fn sync(&mut self) -> Result<Vec<Stage>, DirError> {
        let at = now();
        let mut next = self.project.clone();
        next.picture = self.layout.current_picture(next.picture.as_deref());
        let renamed = next.picture != self.project.picture;
        let mut changed = Vec::new();
        for stage in Stage::ALL {
            let on_disk = self.layout.fingerprints(stage, next.picture.as_deref())?;
            let recorded = next.record(stage).output.as_ref().map(|o| &o.fingerprints);
            if on_disk.as_ref() != recorded {
                next.changed_on_disk(stage, on_disk, at)?;
                changed.push(stage);
            }
        }
        if renamed || !changed.is_empty() {
            self.write_project(&next)?;
            self.project = next;
        }
        Ok(changed)
    }

    /// Brings `voice-description.txt` in line with `description`, the one
    /// the card in `persona.json` gives (this crate does not read cards; the
    /// caller does), when the persona has a result and the two differ: the
    /// card was edited outside the app, so the voice must follow it. The
    /// change is recorded as the persona's files changed on disk. Returns
    /// whether the file changed.
    pub fn fix_voice_description(&mut self, description: &str) -> Result<bool, DirError> {
        if self.project.record(Stage::Persona).output.is_none() {
            return Ok(false);
        }
        let path = self.layout.voice_description();
        let current = read_if_present(&path)?.unwrap_or_default();
        let description = description.trim();
        if String::from_utf8_lossy(&current).trim() == description {
            return Ok(false);
        }
        self.check_unchanged()?;
        write_atomic(&path, description.as_bytes())?;
        Ok(self.sync()?.contains(&Stage::Persona))
    }

    /// Writes and records a result `staged` made (off the UI thread, say),
    /// and saves. Refused, with the folder left as it was, when the stage
    /// may not run now (an input is not approved) or its inputs are not the
    /// ones the result was made from ([`Staged::made_from`]).
    pub fn commit(&mut self, staged: Staged, note: &str) -> Result<(), DirError> {
        let stage = staged.stage;
        self.project.can_run(stage)?;
        if let Some(made_from) = &staged.made_from
            && *made_from != self.project.current_inputs(stage)
        {
            return Err(DirError::Invalid(format!(
                "what the {stage} result was made from changed while it was being made: make it again"
            )));
        }
        let mut next = self.project.clone();
        next.record_output(stage, staged.fingerprints.clone(), note, now())?;
        if let Some(name) = &staged.picture {
            next.picture = Some(name.clone());
        }
        next.validate()?;
        self.check_unchanged()?;
        self.layout.write_staged(&staged)?;
        self.write_project(&next)?;
        self.project = next;
        Ok(())
    }

    /// Copies the picture at `source` into the project.
    pub fn set_picture(&mut self, source: &Path) -> Result<(), DirError> {
        self.commit(Staged::picture(source)?, &format!("from {}", short_name(source)))
    }

    /// Writes `set` (and its See-through `mapping` report) as the project's
    /// layers.
    pub fn set_layers(&mut self, set: &LayerSet, mapping: Option<&str>, note: &str) -> Result<(), DirError> {
        self.project.can_run(Stage::Layers)?;
        self.commit(Staged::layers(set, mapping)?, note)
    }

    /// Writes `model` and its rig report as the project's model.
    pub fn set_model(&mut self, model: &Model, report_json: &str, note: &str) -> Result<(), DirError> {
        self.project.can_run(Stage::Rig)?;
        self.commit(Staged::model(model, report_json)?, note)
    }

    /// Writes the persona step's result.
    pub fn set_persona(&mut self, output: &PersonaOutput, note: &str) -> Result<(), DirError> {
        self.commit(Staged::persona(output), note)
    }

    /// Writes the voice step's result.
    pub fn set_voice(&mut self, output: &VoiceOutput, note: &str) -> Result<(), DirError> {
        self.commit(Staged::voice(output), note)
    }

    /// The project's layer set.
    pub fn load_layers(&self) -> Result<LayerSet, DirError> {
        Ok(LayerSet::load_dir(&self.layout.layers_dir())?)
    }

    /// The project's model.
    pub fn load_model(&self) -> Result<Model, DirError> {
        Ok(Model::load(&self.layout.model())?)
    }

    /// The folder the layers were last imported from, for importing again:
    /// `None` before the first import; an error when the settings name a
    /// folder that climbs out of the project or is gone.
    pub fn layer_source(&self) -> Option<Result<PathBuf, DirError>> {
        let source = self.project.settings.layers.source.as_deref()?;
        Some(self.layout.resolve_source(source).and_then(|dir| {
            if dir.is_dir() {
                Ok(dir)
            } else {
                Err(DirError::Invalid(format!(
                    "the folder the layers were last imported from, {}, is not there any more: import from \
                     another folder",
                    dir.display()
                )))
            }
        }))
    }

    /// What the persona step reads; an error until the picture is
    /// approved.
    pub fn persona_input(&self) -> Result<PersonaInput, DirError> {
        self.project.can_run(Stage::Persona)?;
        let picture = self.picture_path().ok_or_else(|| DirError::Invalid("the project has no picture".to_owned()))?;
        Ok(PersonaInput {
            picture,
            name: self.project.name.clone(),
            feedback: self.project.pending_feedback(Stage::Persona).into_iter().map(str::to_owned).collect(),
        })
    }

    /// What the voice step reads; an error until the persona is approved.
    pub fn voice_input(&self) -> Result<VoiceInput, DirError> {
        self.project.can_run(Stage::Voice)?;
        let path = self.layout.voice_description();
        let voice_description = fs::read_to_string(&path).map_err(io(&path))?.trim().to_owned();
        if voice_description.is_empty() {
            return Err(DirError::Invalid("the persona has no voice description".to_owned()));
        }
        Ok(VoiceInput {
            voice_description,
            card: self.layout.persona(),
            feedback: self.project.pending_feedback(Stage::Voice).into_iter().map(str::to_owned).collect(),
        })
    }

    /// Approves `stage`'s result (or keeps a stale one), and saves.
    pub fn approve(&mut self, stage: Stage) -> Result<(), DirError> {
        self.change(|project| project.approve(stage, now()))
    }

    /// Records feedback on `stage`'s result, and saves.
    pub fn feedback(&mut self, stage: Stage, text: &str) -> Result<(), DirError> {
        self.change(|project| project.feedback(stage, text, now()))
    }

    /// Changes the settings and saves; invalid settings are refused and
    /// left as they were.
    pub fn update_settings(&mut self, change: impl FnOnce(&mut Settings)) -> Result<(), DirError> {
        self.change(|project| {
            change(&mut project.settings);
            project.validate()
        })
    }
}

/// Where a layer import came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerSource {
    /// See-through output, mapped onto roles and bust-cropped.
    SeeThrough,
    /// A layer set (`<role>.png` files), taken as it is.
    LayerSet,
}

/// A layer set read for import, before it is written into a project.
#[derive(Debug, Clone)]
pub struct ImportedLayers {
    pub set: LayerSet,
    /// For See-through output, the mapping's report as JSON.
    pub mapping: Option<String>,
    pub source: LayerSource,
    /// The folder actually read (a See-through output folder may be found
    /// one level down).
    pub from: PathBuf,
}

/// Reads layers to import from `dir`: See-through output (the folder
/// itself, or the newest output folder inside it, as See-through writes
/// `<save_dir>/<picture name>/`) mapped as `vts layers from-seethrough`
/// does at canvas `width`, or else a layer set taken as it is.
pub fn import_layers(dir: &Path, width: u32) -> Result<ImportedLayers, DirError> {
    if width == 0 {
        return Err(DirError::Invalid("the canvas width must be at least 1 px".to_owned()));
    }
    if let Some(from) = find_seethrough_output(dir)? {
        let (set, report) = seethrough::map_dir(&from, seethrough::Options { width })?;
        let mapping = serde_json::to_string_pretty(&report)
            .map_err(|e| DirError::Invalid(format!("cannot write the mapping report: {e}")))?;
        return Ok(ImportedLayers { set, mapping: Some(mapping), source: LayerSource::SeeThrough, from });
    }
    let set = LayerSet::load_dir(dir)?;
    Ok(ImportedLayers { set, mapping: None, source: LayerSource::LayerSet, from: dir.to_owned() })
}

/// The See-through output folder in `dir`: `dir` itself when it holds
/// See-through's tag layers (`face.png` and `eyewhite.png`), else the most
/// recently modified folder directly inside it that does; `None` when
/// there is none.
pub fn find_seethrough_output(dir: &Path) -> Result<Option<PathBuf>, DirError> {
    let is_output = |d: &Path| d.join("face.png").is_file() && d.join("eyewhite.png").is_file();
    if is_output(dir) {
        return Ok(Some(dir.to_owned()));
    }
    let mut best: Option<(SystemTime, PathBuf)> = None;
    for entry in fs::read_dir(dir).map_err(io(dir))? {
        let path = entry.map_err(io(dir))?.path();
        if path.is_dir() && is_output(&path) {
            let modified = fs::metadata(&path).and_then(|m| m.modified()).unwrap_or(UNIX_EPOCH);
            if best.as_ref().is_none_or(|(t, _)| modified > *t) {
                best = Some((modified, path));
            }
        }
    }
    Ok(best.map(|(_, path)| path))
}

#[cfg(test)]
mod tests {
    use image::{Rgba, RgbaImage};
    use vts_layers::Side;

    use super::*;
    use crate::stage::Status;

    /// A fresh, empty directory for one test.
    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("vts-project-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    fn png(path: &Path, colour: [u8; 4]) {
        RgbaImage::from_pixel(4, 3, Rgba(colour)).save(path).unwrap();
    }

    /// A small layer set with the required roles.
    fn layer_set(face: [u8; 4]) -> LayerSet {
        let mut set = LayerSet::new(4, 3);
        for (role, colour) in [
            (Role::Face, face),
            (Role::Eye(Side::Left), [255, 255, 255, 255]),
            (Role::Eye(Side::Right), [255, 255, 255, 255]),
            (Role::Mouth, [200, 0, 0, 255]),
        ] {
            set.insert(role, RgbaImage::from_pixel(4, 3, Rgba(colour))).unwrap();
        }
        set
    }

    /// A project with an approved picture.
    fn with_picture(name: &str) -> (PathBuf, ProjectDir) {
        let root = scratch(name);
        let mut dir = ProjectDir::create(&root, "mika").unwrap();
        let source = scratch(&format!("{name}-src"));
        fs::create_dir_all(&source).unwrap();
        let picture = source.join("Mika.PNG");
        png(&picture, [10, 20, 30, 255]);
        dir.set_picture(&picture).unwrap();
        dir.approve(Stage::Picture).unwrap();
        fs::remove_dir_all(&source).unwrap();
        (root, dir)
    }

    #[test]
    fn the_default_layer_width_is_the_seethrough_mapping_default() {
        assert_eq!(crate::DEFAULT_LAYER_WIDTH, seethrough::DEFAULT_WIDTH);
    }

    #[test]
    fn create_open_and_refuse_occupied_folders() {
        let root = scratch("create");
        let dir = ProjectDir::create(&root, " mika ").unwrap();
        assert_eq!(dir.project().name, "mika");
        assert!(ProjectDir::is_project(&root));
        let opened = ProjectDir::open(&root).unwrap();
        assert_eq!(opened.project(), dir.project());
        let error = ProjectDir::create(&root, "again").unwrap_err();
        assert!(error.to_string().contains("already holds a project"), "{error}");
        let other = scratch("create-occupied");
        fs::create_dir_all(&other).unwrap();
        fs::write(other.join("notes.txt"), "hi").unwrap();
        assert!(ProjectDir::create(&other, "x").unwrap_err().to_string().contains("not empty"));
        assert!(ProjectDir::create(&scratch("create-unnamed"), " ").is_err());
        fs::write(other.join(PROJECT_FILE), r#"{"format": "vts-model"}"#).unwrap();
        let error = ProjectDir::open(&other).unwrap_err();
        assert!(matches!(error, DirError::Project { source: ProjectError::Format(_), .. }), "{error:?}");
        for d in [root, other] {
            fs::remove_dir_all(d).unwrap();
        }
    }

    #[test]
    fn the_picture_is_copied_in_and_replaced_by_type() {
        let (root, mut dir) = with_picture("picture");
        assert_eq!(dir.project().picture.as_deref(), Some("picture.png"));
        assert!(root.join("picture.png").is_file());
        let fingerprint = dir.project().record(Stage::Picture).output.clone().unwrap().fingerprints;
        assert_eq!(fingerprint[FILES], Fingerprint::of(&fs::read(root.join("picture.png")).unwrap()));

        let jpeg = root.join("..").join(format!("vts-project-picture-{}.jpg", std::process::id()));
        fs::write(&jpeg, b"not really a jpeg").unwrap();
        dir.set_picture(&jpeg).unwrap();
        fs::remove_file(&jpeg).unwrap();
        assert_eq!(dir.project().picture.as_deref(), Some("picture.jpg"));
        assert!(!root.join("picture.png").exists(), "the old picture of another type is gone");
        assert_eq!(dir.project().status(Stage::Picture), Status::Ready);
        let error = dir.set_picture(Path::new("notes.txt")).unwrap_err();
        assert!(error.to_string().contains("not a picture"), "{error}");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn layers_and_model_are_written_fingerprinted_and_reloaded() {
        let (root, mut dir) = with_picture("layers");
        let error = dir.set_model(&Model::new("x", 4, 3), "{}", "").unwrap_err();
        assert!(matches!(error, DirError::Rules(ProjectError::UpstreamNotApproved { .. })), "{error}");

        dir.set_layers(&layer_set([1, 2, 3, 255]), Some("{\"dropped\": []}"), "test").unwrap();
        assert!(root.join("layers/face.png").is_file() && root.join("layers/preview.png").is_file());
        assert!(root.join("layers/mapping.json").is_file());
        let first = dir.project().record(Stage::Layers).output.clone().unwrap().fingerprints;
        // The same layers again: the same fingerprint, so nothing downstream moves.
        dir.approve(Stage::Layers).unwrap();
        dir.set_layers(&layer_set([1, 2, 3, 255]), None, "again").unwrap();
        assert_eq!(dir.project().record(Stage::Layers).output.as_ref().unwrap().fingerprints, first);
        assert_eq!(dir.project().status(Stage::Layers), Status::Approved);
        assert!(!root.join("layers/mapping.json").exists(), "a layer-set import has no mapping");
        assert_eq!(dir.load_layers().unwrap().len(), 4);

        let model = Model::new("mika", 4, 3);
        dir.set_model(&model, "{\"warnings\": []}", "texture scale 1").unwrap();
        assert_eq!(dir.load_model().unwrap(), model);
        assert!(root.join("model.rig.json").is_file());
        assert_eq!(dir.project().status(Stage::Rig), Status::Ready);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn sync_notices_edited_found_and_missing_files() {
        let (root, mut dir) = with_picture("sync");
        assert_eq!(dir.sync().unwrap(), [], "nothing changed");
        dir.set_layers(&layer_set([1, 2, 3, 255]), None, "").unwrap();
        dir.approve(Stage::Layers).unwrap();
        dir.set_model(&Model::new("mika", 4, 3), "{}", "").unwrap();
        dir.approve(Stage::Rig).unwrap();

        // A layer retouched in an image editor.
        png(&root.join("layers/face.png"), [9, 9, 9, 255]);
        // A persona card some other tool wrote.
        fs::write(root.join(PERSONA_FILE), "{\"name\": \"Mika\"}").unwrap();
        fs::write(root.join(VOICE_DESCRIPTION_FILE), "a bright voice\n").unwrap();

        let mut reopened = ProjectDir::open(&root).unwrap();
        assert_eq!(reopened.sync().unwrap(), [Stage::Layers, Stage::Persona]);
        let project = reopened.project();
        assert_eq!(project.status(Stage::Layers), Status::Ready);
        assert_eq!(project.status(Stage::Rig), Status::Stale);
        assert_eq!(project.status(Stage::Persona), Status::Ready);
        assert_eq!(project.record(Stage::Layers).history.last().unwrap().note, "edited outside the app");
        assert_eq!(ProjectDir::open(&root).unwrap().project(), project, "the changes were saved");

        // The model deleted.
        fs::remove_file(root.join(MODEL_FILE)).unwrap();
        assert_eq!(reopened.sync().unwrap(), [Stage::Rig]);
        assert_eq!(reopened.project().status(Stage::Rig), Status::Pending);
        // The picture deleted: everything after it is stale.
        fs::remove_file(root.join("picture.png")).unwrap();
        assert_eq!(reopened.sync().unwrap(), [Stage::Picture]);
        assert_eq!(reopened.project().picture, None);
        assert_eq!(reopened.project().status(Stage::Layers), Status::Stale);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn the_persona_and_voice_boundaries() {
        let (root, mut dir) = with_picture("boundary");
        dir.feedback(Stage::Persona, "she speaks politely (존댓말)").unwrap();
        let input = dir.persona_input().unwrap();
        assert_eq!(input.picture, root.join("picture.png"));
        assert_eq!(input.name, "mika");
        assert_eq!(input.feedback, ["she speaks politely (존댓말)"]);
        assert!(dir.voice_input().is_err(), "no persona yet");

        let card =
            PersonaOutput { card: b"{\"name\": \"Mika\"}".to_vec(), voice_description: " a bright voice \n".into() };
        dir.set_persona(&card, "drafted").unwrap();
        assert_eq!(fs::read_to_string(root.join(VOICE_DESCRIPTION_FILE)).unwrap(), "a bright voice");
        assert!(dir.persona_input().unwrap().feedback.is_empty(), "the draft answered the feedback");
        assert!(dir.voice_input().is_err(), "the persona is not approved yet");
        dir.approve(Stage::Persona).unwrap();
        let voice = dir.voice_input().unwrap();
        assert_eq!(voice.voice_description, "a bright voice");
        assert_eq!(voice.card, root.join(PERSONA_FILE));

        dir.set_voice(&VoiceOutput { profile: b"{\"speaker\": 1}".to_vec(), clip: None }, "designed").unwrap();
        dir.approve(Stage::Voice).unwrap();
        // A new card with the same description keeps the voice; the sync
        // after writing them by hand agrees with the writer's fingerprints.
        let card = PersonaOutput { card: b"{\"name\": \"Mika\", \"age\": 17}".to_vec(), ..card };
        dir.set_persona(&card, "redrafted").unwrap();
        assert_eq!(dir.sync().unwrap(), []);
        assert_eq!(dir.project().status(Stage::Voice), Status::Approved);
        fs::write(root.join(VOICE_DESCRIPTION_FILE), "a low voice").unwrap();
        assert_eq!(dir.sync().unwrap(), [Stage::Persona]);
        assert_eq!(dir.project().status(Stage::Voice), Status::Stale);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_card_edited_by_hand_brings_its_voice_description_along() {
        let (root, mut dir) = with_picture("fix-description");
        let card =
            PersonaOutput { card: b"{\"voice\": \"bright\"}".to_vec(), voice_description: "a bright voice".into() };
        dir.set_persona(&card, "drafted").unwrap();
        dir.approve(Stage::Persona).unwrap();
        dir.set_voice(&VoiceOutput { profile: b"{}".to_vec(), clip: None }, "designed").unwrap();
        dir.approve(Stage::Voice).unwrap();
        assert!(!dir.fix_voice_description(" a bright voice\n").unwrap(), "the same description");
        // The card's voice edited in a text editor.
        fs::write(root.join(PERSONA_FILE), b"{\"voice\": \"low\"}").unwrap();
        assert_eq!(dir.sync().unwrap(), [Stage::Persona]);
        assert_eq!(dir.project().status(Stage::Voice), Status::Approved, "the description file did not follow");
        assert!(dir.fix_voice_description("a low voice").unwrap());
        assert_eq!(fs::read_to_string(root.join(VOICE_DESCRIPTION_FILE)).unwrap(), "a low voice");
        assert_eq!(dir.project().status(Stage::Voice), Status::Stale);
        assert_eq!(dir.project().stale_reasons(Stage::Voice), ["the persona's voice description changed"]);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn the_voice_clip_is_part_of_the_voice() {
        let (root, mut dir) = with_picture("voice-clip");
        let card = PersonaOutput { card: b"{}".to_vec(), voice_description: "a bright voice".into() };
        dir.set_persona(&card, "drafted").unwrap();
        dir.approve(Stage::Persona).unwrap();
        let voice = VoiceOutput { profile: b"{\"reference\": \"voice.wav\"}".to_vec(), clip: Some(b"RIFF1".to_vec()) };
        dir.set_voice(&voice, "designed").unwrap();
        assert_eq!(fs::read(root.join(VOICE_CLIP)).unwrap(), b"RIFF1");
        assert_eq!(dir.sync().unwrap(), [], "the writer and the sync agree on the clip");
        dir.approve(Stage::Voice).unwrap();
        // The clip re-recorded by hand is a new voice to check.
        fs::write(root.join(VOICE_CLIP), b"RIFF2").unwrap();
        assert_eq!(dir.sync().unwrap(), [Stage::Voice]);
        assert_eq!(dir.project().status(Stage::Voice), Status::Ready);
        // A voice without a clip removes the old one.
        dir.set_voice(&VoiceOutput { clip: None, ..voice }, "embedding only").unwrap();
        assert!(!root.join(VOICE_CLIP).exists());
        assert_eq!(dir.sync().unwrap(), []);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn settings_are_checked_and_saved() {
        let root = scratch("settings");
        let mut dir = ProjectDir::create(&root, "mika").unwrap();
        dir.update_settings(|s| s.rig.texture_scale = 0.5).unwrap();
        assert!(dir.update_settings(|s| s.rig.texture_scale = 2.0).is_err());
        assert_eq!(dir.project().settings.rig.texture_scale, 0.5, "the bad change was undone");
        assert_eq!(ProjectDir::open(&root).unwrap().project().settings.rig.texture_scale, 0.5);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn imports_find_seethrough_output_or_take_a_layer_set() {
        let root = scratch("import");
        // A layer set.
        let set_dir = root.join("set");
        layer_set([1, 2, 3, 255]).save_dir(&set_dir).unwrap();
        let imported = import_layers(&set_dir, 1100).unwrap();
        assert_eq!((imported.source, imported.set.len(), imported.mapping), (LayerSource::LayerSet, 4, None));
        // See-through writes <save_dir>/<picture name>/: found one level down.
        let out = root.join("out");
        let tags = out.join("mika");
        fs::create_dir_all(&tags).unwrap();
        assert_eq!(find_seethrough_output(&out).unwrap(), None);
        png(&tags.join("face.png"), [255, 220, 200, 255]);
        png(&tags.join("eyewhite.png"), [255, 255, 255, 255]);
        assert_eq!(find_seethrough_output(&out).unwrap(), Some(tags.clone()));
        assert_eq!(find_seethrough_output(&tags).unwrap(), Some(tags.clone()));
        assert!(import_layers(&root.join("missing"), 1100).is_err());
        fs::remove_dir_all(root).unwrap();
    }

    /// With See-through's real output for the sample character present
    /// (outside this repository), an import maps it as `vts layers
    /// from-seethrough` does and writes it into a project.
    #[test]
    fn imports_real_seethrough_output() {
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../see-through/workspace/layerdiff_output/silver");
        if !src.join("face.png").is_file() {
            return eprintln!("skipped: no See-through output at {}", src.display());
        }
        let imported = import_layers(&src, 1100).unwrap();
        assert_eq!(imported.source, LayerSource::SeeThrough);
        assert_eq!(imported.set.width(), 1100);
        assert!(imported.set.missing_required().is_empty());
        let mapping: serde_json::Value = serde_json::from_str(imported.mapping.as_deref().unwrap()).unwrap();
        assert!(mapping["dropped"].is_array() && mapping["cleaned"].is_array(), "{mapping}");
    }

    #[test]
    fn layers_are_written_byte_for_byte_as_a_layer_set_saves_them() {
        let root = scratch("layer-bytes");
        let set = layer_set([7, 8, 9, 255]);
        set.save_dir(&root.join("saved")).unwrap();
        let staged = Staged::layers(&set, None).unwrap();
        for (role, _) in set.iter() {
            let name = format!("{role}.png");
            let saved = fs::read(root.join("saved").join(&name)).unwrap();
            assert_eq!(staged.file(&format!("layers/{name}")).unwrap(), saved.as_slice(), "{name}");
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_refused_result_leaves_the_folder_as_it_was() {
        let (root, mut dir) = with_picture("refused");
        let card = PersonaOutput { card: b"{}".to_vec(), voice_description: "a bright voice".into() };
        dir.set_persona(&card, "drafted").unwrap();
        dir.approve(Stage::Persona).unwrap();
        let voice = VoiceOutput { profile: b"{\"v\": 1}".to_vec(), clip: Some(b"RIFF1".to_vec()) };
        dir.set_voice(&voice, "designed").unwrap();
        dir.approve(Stage::Voice).unwrap();
        let before = fs::read(root.join(PROJECT_FILE)).unwrap();

        // A voice made from the approved persona, which is then edited
        // before the voice is recorded: refused, the approved voice stays.
        let started = dir.project().current_inputs(Stage::Voice);
        let staged = Staged::voice(&VoiceOutput { profile: b"{\"v\": 2}".to_vec(), clip: Some(b"RIFF2".to_vec()) })
            .made_from(started.clone());
        let card = PersonaOutput { card: b"{\"edited\": 1}".to_vec(), voice_description: "a low voice".into() };
        dir.set_persona(&card, "edited in the wizard").unwrap();
        let error = dir.commit(staged.clone(), "designed again").unwrap_err();
        assert!(error.to_string().contains("Persona is ready"), "{error}");
        assert_eq!(fs::read(root.join(VOICE_CLIP)).unwrap(), b"RIFF1");
        assert_eq!(fs::read(root.join(VOICE_FILE)).unwrap(), b"{\"v\": 1}");
        assert_eq!(dir.sync().unwrap(), [], "what is on disk is what the project records");
        assert_eq!(dir.project().status(Stage::Voice), Status::Stale, "stale, not edited outside the app");
        // Approved again, but with another description than it was made from.
        dir.approve(Stage::Persona).unwrap();
        let error = dir.commit(staged, "designed again").unwrap_err();
        assert!(error.to_string().contains("changed while it was being made"), "{error}");
        assert_eq!(fs::read(root.join(VOICE_CLIP)).unwrap(), b"RIFF1");
        assert_ne!(fs::read(root.join(PROJECT_FILE)).unwrap(), before, "only the persona's changes were saved");
        fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn writes_never_follow_a_link_left_in_the_folder() {
        let (root, _) = with_picture("tmp-link");
        let victim = scratch("tmp-link-victim");
        fs::create_dir_all(&victim).unwrap();
        fs::write(victim.join("victim.txt"), "keep me").unwrap();
        // The temporary name the first version of the writer used.
        std::os::unix::fs::symlink(victim.join("victim.txt"), root.join("project.json.tmp")).unwrap();
        let mut reopened = ProjectDir::open(&root).unwrap();
        reopened.feedback(Stage::Picture, "brighter").unwrap();
        let dir = ProjectDir::open(&root).unwrap();
        assert_eq!(dir.project().pending_feedback(Stage::Picture), ["brighter"]);
        assert_eq!(fs::read_to_string(victim.join("victim.txt")).unwrap(), "keep me");
        let leftovers: Vec<String> = fs::read_dir(&root)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| n.ends_with(".tmp") && n != "project.json.tmp")
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
        fs::remove_dir_all(root).unwrap();
        fs::remove_dir_all(victim).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_project_with_links_in_place_of_its_files_is_refused() {
        use std::os::unix::fs::symlink;
        let outside = scratch("links-outside");
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("secret"), "not a picture").unwrap();
        for (i, (name, target)) in
            [("picture.png", outside.join("secret")), ("layers", outside.clone()), ("seethrough", outside.clone())]
                .into_iter()
                .enumerate()
        {
            let root = scratch(&format!("links-{i}"));
            ProjectDir::create(&root, "mika").unwrap();
            symlink(&target, root.join(name)).unwrap();
            let error = ProjectDir::open(&root).unwrap_err();
            assert!(matches!(&error, DirError::Link { path } if path.ends_with(name)), "{name}: {error}");
            fs::remove_dir_all(root).unwrap();
        }
        // A link to a layer inside the layers folder.
        let (root, mut dir) = with_picture("links-layer");
        dir.set_layers(&layer_set([1, 2, 3, 255]), None, "").unwrap();
        fs::remove_file(root.join("layers/face.png")).unwrap();
        symlink(outside.join("secret"), root.join("layers/face.png")).unwrap();
        assert!(matches!(ProjectDir::open(&root), Err(DirError::Link { .. })));
        // A layers folder that became a link after opening is not written through.
        fs::remove_dir_all(root.join("layers")).unwrap();
        symlink(&outside, root.join("layers")).unwrap();
        assert!(matches!(dir.set_layers(&layer_set([1, 2, 3, 255]), None, ""), Err(DirError::Link { .. })));
        assert!(!outside.join("face.png").exists());
        fs::remove_dir_all(root).unwrap();
        fs::remove_dir_all(outside).unwrap();
    }

    #[test]
    fn another_programs_save_is_not_overwritten() {
        let (root, mut wizard) = with_picture("conflict");
        let mut cli = ProjectDir::open(&root).unwrap();
        cli.feedback(Stage::Picture, "from the command line").unwrap();
        let before = wizard.project().clone();
        let error = wizard.feedback(Stage::Picture, "from the wizard").unwrap_err();
        assert!(matches!(error, DirError::Changed { .. }), "{error}");
        assert_eq!(wizard.project(), &before, "the refused change was not kept in memory either");
        let reopened = ProjectDir::open(&root).unwrap();
        assert_eq!(reopened.project().pending_feedback(Stage::Picture), ["from the command line"]);
        // Opened again, it saves.
        wizard = reopened;
        wizard.feedback(Stage::Picture, "from the wizard").unwrap();
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_picture_renamed_with_the_same_bytes_is_found_again() {
        let (root, mut dir) = with_picture("renamed");
        fs::rename(root.join("picture.png"), root.join("picture.webp")).unwrap();
        assert_eq!(dir.sync().unwrap(), [], "the same picture");
        assert_eq!(dir.project().picture.as_deref(), Some("picture.webp"));
        assert!(dir.picture_path().unwrap().is_file());
        assert_eq!(dir.project().status(Stage::Picture), Status::Approved);
        assert_eq!(ProjectDir::open(&root).unwrap().project().picture.as_deref(), Some("picture.webp"), "saved");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn layer_sources_inside_the_project_are_kept_relative() {
        let root = scratch("sources");
        let layout = Layout::new(&root);
        assert_eq!(layout.source_text(&root.join("seethrough").join("mika")), "seethrough/mika");
        assert_eq!(layout.source_text(&root.join("seethrough/../layers-in")), "layers-in");
        let outside = root.join("..").join("elsewhere");
        let text = layout.source_text(&outside);
        assert!(Path::new(&text).is_absolute() && !text.contains(".."), "{text}");
        assert_eq!(layout.note_name(&outside), "elsewhere", "a note names an outside folder only");
        assert_eq!(layout.note_name(&root.join("seethrough/mika")), "seethrough/mika");
        assert_eq!(layout.resolve_source("seethrough/mika").unwrap(), root.join("seethrough/mika"));
        assert_eq!(layout.resolve_source(&text).unwrap(), PathBuf::from(&text));
        for bad in ["../other", "seethrough/../../x", "", "./x"] {
            assert!(layout.resolve_source(bad).is_err(), "{bad}");
        }
        // A relative source made from a relative project folder.
        let relative = Layout::new("some/project");
        assert_eq!(relative.source_text(Path::new("some/project/seethrough/a")), "seethrough/a");
    }

    #[test]
    fn the_last_import_folder_is_found_or_said_to_be_gone() {
        let (root, mut dir) = with_picture("last-import");
        assert!(dir.layer_source().is_none());
        dir.update_settings(|s| s.layers.source = Some("seethrough/mika".into())).unwrap();
        let error = dir.layer_source().unwrap().unwrap_err();
        assert!(error.to_string().contains("not there any more"), "{error}");
        fs::create_dir_all(root.join("seethrough/mika")).unwrap();
        assert_eq!(dir.layer_source().unwrap().unwrap(), root.join("seethrough/mika"));
        dir.update_settings(|s| s.layers.source = Some("../../etc".into())).unwrap();
        assert!(dir.layer_source().unwrap().is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn an_oversized_project_file_is_refused() {
        let root = scratch("oversized");
        ProjectDir::create(&root, "mika").unwrap();
        let file = fs::File::options().append(true).open(root.join(PROJECT_FILE)).unwrap();
        file.set_len(PROJECT_FILE_LIMIT + 1).unwrap();
        let error = ProjectDir::open(&root).unwrap_err();
        assert!(error.to_string().contains("too large"), "{error}");
        fs::remove_dir_all(root).unwrap();
    }
}

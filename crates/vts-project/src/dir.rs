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
//! ```
//!
//! A background job writes a stage's files through a [`Layout`] (paths
//! only, `Send`), and the UI thread then records the fingerprints it
//! returns with [`ProjectDir::record`]; the `set_*` methods do both at once.

use std::fs;
use std::path::{Path, PathBuf};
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
}

fn io(path: &Path) -> impl FnOnce(std::io::Error) -> DirError + '_ {
    move |source| DirError::Io { path: path.to_owned(), source }
}

/// Seconds since the Unix epoch, for the history.
fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// Writes `bytes` to `path` through a temporary file beside it, so a crash
/// never leaves half a file.
fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), DirError> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    fs::write(&tmp, bytes).map_err(io(&tmp))?;
    fs::rename(&tmp, path).map_err(io(path))
}

/// Reads `path`, or `None` when there is no such file.
fn read_if_present(path: &Path) -> Result<Option<Vec<u8>>, DirError> {
    match fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(DirError::Io { path: path.to_owned(), source: e }),
    }
}

fn files(fingerprint: Fingerprint) -> Fingerprints {
    [(FILES.to_owned(), fingerprint)].into()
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

/// Where a project's files live. Paths only, so background jobs can take a
/// copy and write a stage's files off the UI thread.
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

    /// Copies the picture at `source` in as `picture.<ext>` (PNG, JPEG or
    /// WebP, by its extension), removing a picture of another type; returns
    /// its file name and fingerprints.
    pub fn write_picture(&self, source: &Path) -> Result<(String, Fingerprints), DirError> {
        let ext = source.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).unwrap_or_default();
        if !PICTURE_EXTENSIONS.contains(&ext.as_str()) {
            return Err(DirError::Invalid(format!(
                "{} is not a picture this app takes: use a .png, .jpg or .webp file",
                source.display()
            )));
        }
        let bytes = fs::read(source).map_err(io(source))?;
        let name = format!("picture.{ext}");
        write_atomic(&self.picture(&name), &bytes)?;
        for other in PICTURE_EXTENSIONS.iter().filter(|e| **e != ext) {
            let path = self.picture(&format!("picture.{other}"));
            if path.exists() {
                fs::remove_file(&path).map_err(io(&path))?;
            }
        }
        Ok((name, files(Fingerprint::of(&bytes))))
    }

    /// Writes the layer set (`<role>.png`, removing roles it no longer
    /// has), its flattened `preview.png`, and the See-through `mapping`
    /// report (JSON) if there is one, else removes an old one; returns the
    /// layers' fingerprints.
    pub fn write_layers(&self, set: &LayerSet, mapping: Option<&str>) -> Result<Fingerprints, DirError> {
        let dir = self.layers_dir();
        set.save_dir(&dir)?;
        let preview = self.layer_preview();
        set.flatten().save(&preview).map_err(|e| LayersError::Image { path: preview.clone(), source: e })?;
        let mapping_path = self.mapping();
        match mapping {
            Some(json) => write_atomic(&mapping_path, json.as_bytes())?,
            None if mapping_path.exists() => fs::remove_file(&mapping_path).map_err(io(&mapping_path))?,
            None => {}
        }
        self.layer_fingerprints()?
            .ok_or_else(|| DirError::Invalid(format!("the layer set has no layers to write to {}", dir.display())))
    }

    /// Writes the model and its rig report (JSON); returns the model's
    /// fingerprints.
    pub fn write_model(&self, model: &Model, report_json: &str) -> Result<Fingerprints, DirError> {
        let json = model.to_json()?;
        write_atomic(&self.model(), json.as_bytes())?;
        write_atomic(&self.rig_report(), report_json.as_bytes())?;
        Ok(files(Fingerprint::of(json.as_bytes())))
    }

    /// Writes the character card and the voice description; returns their
    /// fingerprints.
    pub fn write_persona(&self, output: &PersonaOutput) -> Result<Fingerprints, DirError> {
        write_atomic(&self.persona(), &output.card)?;
        let description = output.voice_description.trim();
        write_atomic(&self.voice_description(), description.as_bytes())?;
        Ok(persona_fingerprints(&output.card, description.as_bytes()))
    }

    /// Writes the voice profile and its clip (removing an old clip when
    /// there is none); returns their fingerprints.
    pub fn write_voice(&self, output: &VoiceOutput) -> Result<Fingerprints, DirError> {
        let clip_path = self.voice_clip();
        match &output.clip {
            Some(clip) => write_atomic(&clip_path, clip)?,
            None if clip_path.exists() => fs::remove_file(&clip_path).map_err(io(&clip_path))?,
            None => {}
        }
        write_atomic(&self.voice(), &output.profile)?;
        Ok(voice_fingerprints(&output.profile, output.clip.as_deref()))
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
            let is_role = name.strip_suffix(".png").is_some_and(|stem| stem.parse::<Role>().is_ok());
            if is_role && path.is_file() {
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
        let dir = Self { layout: Layout::new(root), project: Project::new(name) };
        dir.save()?;
        Ok(dir)
    }

    /// Opens the project in `root`. Call [`ProjectDir::sync`] next to
    /// notice files changed since it was saved.
    pub fn open(root: &Path) -> Result<Self, DirError> {
        let layout = Layout::new(root);
        let path = layout.project_file();
        let text = fs::read_to_string(&path).map_err(io(&path))?;
        let project = Project::from_json(&text).map_err(|source| DirError::Project { path, source })?;
        Ok(Self { layout, project })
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

    /// Writes `project.json`.
    pub fn save(&self) -> Result<(), DirError> {
        let json = self.project.to_json()?;
        write_atomic(&self.layout.project_file(), json.as_bytes())
    }

    /// The picture's path, once there is one.
    pub fn picture_path(&self) -> Option<PathBuf> {
        self.project.picture.as_deref().map(|name| self.layout.picture(name))
    }

    /// Compares every stage's files with the fingerprints the project
    /// recorded and records each difference (edited, found where there was
    /// no result, gone), saving if there was one. Returns the stages whose
    /// files changed.
    pub fn sync(&mut self) -> Result<Vec<Stage>, DirError> {
        let at = now();
        let mut changed = Vec::new();
        for stage in Stage::ALL {
            let on_disk = self.layout.fingerprints(stage, self.project.picture.as_deref())?;
            let recorded = self.project.record(stage).output.as_ref().map(|o| &o.fingerprints);
            if on_disk.as_ref() != recorded {
                if stage == Stage::Picture {
                    self.project.picture = self.layout.current_picture(self.project.picture.as_deref());
                }
                self.project.changed_on_disk(stage, on_disk, at)?;
                changed.push(stage);
            }
        }
        if !changed.is_empty() {
            self.save()?;
        }
        Ok(changed)
    }

    /// Records a result of `stage` whose files a job wrote through
    /// [`ProjectDir::layout`], and saves. For the picture, use
    /// [`ProjectDir::record_picture`].
    pub fn record(&mut self, stage: Stage, fingerprints: Fingerprints, note: &str) -> Result<(), DirError> {
        if stage == Stage::Picture {
            return Err(DirError::Invalid("record the picture with record_picture".to_owned()));
        }
        self.project.record_output(stage, fingerprints, note, now())?;
        self.save()
    }

    /// Records a picture [`Layout::write_picture`] wrote as `name`, and
    /// saves.
    pub fn record_picture(&mut self, name: String, fingerprints: Fingerprints, note: &str) -> Result<(), DirError> {
        self.project.record_output(Stage::Picture, fingerprints, note, now())?;
        self.project.picture = Some(name);
        self.save()
    }

    /// Copies the picture at `source` into the project.
    pub fn set_picture(&mut self, source: &Path) -> Result<(), DirError> {
        self.project.can_run(Stage::Picture)?;
        let (name, fingerprints) = self.layout.write_picture(source)?;
        self.record_picture(name, fingerprints, &format!("from {}", source.display()))
    }

    /// Writes `set` (and its See-through `mapping` report) as the project's
    /// layers.
    pub fn set_layers(&mut self, set: &LayerSet, mapping: Option<&str>, note: &str) -> Result<(), DirError> {
        self.project.can_run(Stage::Layers)?;
        let fingerprints = self.layout.write_layers(set, mapping)?;
        self.record(Stage::Layers, fingerprints, note)
    }

    /// Writes `model` and its rig report as the project's model.
    pub fn set_model(&mut self, model: &Model, report_json: &str, note: &str) -> Result<(), DirError> {
        self.project.can_run(Stage::Rig)?;
        let fingerprints = self.layout.write_model(model, report_json)?;
        self.record(Stage::Rig, fingerprints, note)
    }

    /// Writes the persona step's result.
    pub fn set_persona(&mut self, output: &PersonaOutput, note: &str) -> Result<(), DirError> {
        self.project.can_run(Stage::Persona)?;
        let fingerprints = self.layout.write_persona(output)?;
        self.record(Stage::Persona, fingerprints, note)
    }

    /// Writes the voice step's result.
    pub fn set_voice(&mut self, output: &VoiceOutput, note: &str) -> Result<(), DirError> {
        self.project.can_run(Stage::Voice)?;
        let fingerprints = self.layout.write_voice(output)?;
        self.record(Stage::Voice, fingerprints, note)
    }

    /// The project's layer set.
    pub fn load_layers(&self) -> Result<LayerSet, DirError> {
        Ok(LayerSet::load_dir(&self.layout.layers_dir())?)
    }

    /// The project's model.
    pub fn load_model(&self) -> Result<Model, DirError> {
        Ok(Model::load(&self.layout.model())?)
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
        self.project.approve(stage, now())?;
        self.save()
    }

    /// Records feedback on `stage`'s result, and saves.
    pub fn feedback(&mut self, stage: Stage, text: &str) -> Result<(), DirError> {
        self.project.feedback(stage, text, now())?;
        self.save()
    }

    /// Changes the settings and saves; invalid settings are refused and
    /// left as they were.
    pub fn update_settings(&mut self, change: impl FnOnce(&mut Settings)) -> Result<(), DirError> {
        let before = self.project.settings.clone();
        change(&mut self.project.settings);
        if let Err(error) = self.project.validate() {
            self.project.settings = before;
            return Err(error.into());
        }
        self.save()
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
}

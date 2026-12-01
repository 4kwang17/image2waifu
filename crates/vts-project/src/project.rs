//! [`Project`]: the contents of `project.json`. Per stage it keeps the
//! result's fingerprints, the fingerprints of the inputs the result was
//! built from, the user's approval and a history of runs, approvals and
//! feedback. A stage's [`Status`] is derived from these on demand, never
//! stored, so it cannot disagree with them: changing a stage's result makes
//! every stage built from it stale without anything being written to them.
//!
//! No file access here: [`crate::ProjectDir`] does the files.

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::fingerprint::Fingerprints;
use crate::stage::{Input, Stage, Status};

/// The `format` field of every `project.json`.
pub const FORMAT: &str = "vts-project";
/// The schema version this build reads and writes.
pub const VERSION: u32 = 1;

/// The canvas width of a See-through import unless set otherwise:
/// `vts_layers::seethrough::DEFAULT_WIDTH` (checked by a test of the file
/// layer, which depends on vts-layers).
pub const DEFAULT_LAYER_WIDTH: u32 = 1100;

/// The picture file types a project takes (lowercase extensions).
pub const PICTURE_EXTENSIONS: [&str; 4] = ["png", "jpg", "jpeg", "webp"];

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum ProjectError {
    #[error("{stage} cannot run yet: {} is {status}, and must be approved first", .upstream.label())]
    UpstreamNotApproved { stage: Stage, upstream: Stage, status: Status },
    #[error("{0} has no result to approve")]
    NothingToApprove(Stage),
    #[error("{stage} records the outputs {expected:?}, not {got:?}")]
    Outputs { stage: Stage, expected: Vec<String>, got: Vec<String> },
    #[error("feedback is empty")]
    EmptyFeedback,
    #[error("not a vtuber-studio project: {0}")]
    Format(String),
    #[error("project.json: {0}")]
    Parse(String),
    #[error("invalid project: {0}")]
    Invalid(String),
}

/// A character project: what `project.json` holds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Project {
    /// Always [`FORMAT`].
    pub format: String,
    /// [`VERSION`].
    pub version: u32,
    /// The character's name.
    pub name: String,
    /// The picture's file name in the project folder (`picture.png`,
    /// `picture.jpg`, ...), once there is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub picture: Option<String>,
    /// How the stages run when they are redone.
    #[serde(default)]
    pub settings: Settings,
    #[serde(default)]
    stages: Stages,
}

/// Per-stage settings, kept so a redo runs the way the last run did unless
/// the user changes them.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    #[serde(default)]
    pub layers: LayerSettings,
    #[serde(default)]
    pub rig: RigSettings,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayerSettings {
    /// The canvas width a See-through import is scaled to.
    #[serde(default = "default_layer_width")]
    pub width: u32,
    /// The folder the layers were last imported from (See-through output
    /// or a layer set), offered again on a redo.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

impl Default for LayerSettings {
    fn default() -> Self {
        Self { width: DEFAULT_LAYER_WIDTH, source: None }
    }
}

fn default_layer_width() -> u32 {
    DEFAULT_LAYER_WIDTH
}

/// The rigger's options (`vts_rig::Options`, which the app maps these to).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RigSettings {
    /// The model's display name; the project's name when unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Texture resolution relative to the layers, in `(0, 1]`.
    #[serde(default = "one")]
    pub texture_scale: f32,
    /// Run the fold check.
    #[serde(default = "yes")]
    pub check_folds: bool,
}

impl Default for RigSettings {
    fn default() -> Self {
        Self { name: None, texture_scale: 1.0, check_folds: true }
    }
}

fn one() -> f32 {
    1.0
}

fn yes() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Stages {
    #[serde(default)]
    picture: StageRecord,
    #[serde(default)]
    layers: StageRecord,
    #[serde(default)]
    rig: StageRecord,
    #[serde(default)]
    persona: StageRecord,
    #[serde(default)]
    voice: StageRecord,
}

/// What a project knows about one stage.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageRecord {
    /// The current result, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<Output>,
    /// The fingerprints of the inputs the result was built from (or kept
    /// for), by [`Input::key`].
    #[serde(default, skip_serializing_if = "Fingerprints::is_empty")]
    pub built_from: Fingerprints,
    /// The last result the user approved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approved: Option<Approval>,
    /// Runs, approvals and feedback, oldest first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub history: Vec<Event>,
}

/// A stage's result, by its fingerprints.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Output {
    /// By output name ([`crate::output`]); exactly [`Stage::outputs`].
    pub fingerprints: Fingerprints,
    /// When it was made, seconds since the Unix epoch.
    pub at: u64,
    /// How it was made ("imported from ...", "texture scale 0.5").
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub note: String,
}

/// The user's approval of a result: of these files, built from these
/// inputs. A result is approved only while both still hold, so files that
/// come back identical from other inputs (a re-import of an old folder
/// after a new picture) wait for a new check.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Approval {
    /// The approved result's fingerprints.
    pub output: Fingerprints,
    /// The fingerprints of the inputs the approved result was built from
    /// (or kept for), as the stage's `built_from` was then. A file written
    /// before approvals kept them has none: it is read as approved for the
    /// stage's `built_from` at the time (`Project::from_json`).
    #[serde(default, skip_serializing_if = "Fingerprints::is_empty")]
    pub built_from: Fingerprints,
    /// Seconds since the Unix epoch.
    pub at: u64,
}

/// One entry of a stage's history.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Event {
    /// Seconds since the Unix epoch.
    pub at: u64,
    pub kind: EventKind,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub note: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventKind {
    /// The stage ran and recorded a result.
    Ran,
    /// The user approved the result.
    Approved,
    /// The user approved a stale result as it is.
    Kept,
    /// The user's feedback on the result, for the next run.
    Feedback,
    /// The result was removed.
    Cleared,
    /// The stage's files changed (or appeared, or went) outside the app.
    ChangedOnDisk,
}

impl EventKind {
    pub fn label(self) -> &'static str {
        match self {
            EventKind::Ran => "ran",
            EventKind::Approved => "approved",
            EventKind::Kept => "kept",
            EventKind::Feedback => "feedback",
            EventKind::Cleared => "cleared",
            EventKind::ChangedOnDisk => "changed on disk",
        }
    }
}

impl Project {
    /// A new project with nothing done yet.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            format: FORMAT.to_owned(),
            version: VERSION,
            name: name.into(),
            picture: None,
            settings: Settings::default(),
            stages: Stages::default(),
        }
    }

    /// Parses and checks `project.json`. A file of another format or of a
    /// version this build does not read is reported as such, not by its
    /// first unknown field.
    pub fn from_json(text: &str) -> Result<Self, ProjectError> {
        let mut project: Project = serde_json::from_str(text)
            .map_err(|e| header_error(text).unwrap_or_else(|| ProjectError::Parse(e.to_string())))?;
        project.validate()?;
        project.upgrade_approvals();
        Ok(project)
    }

    /// Approvals written before they kept what they were built from are
    /// taken as approvals of the inputs the stage records now, which is
    /// what they meant when they were written.
    fn upgrade_approvals(&mut self) {
        for stage in Stage::ALL {
            if stage.inputs().is_empty() {
                continue;
            }
            let record = self.record_mut(stage);
            if let Some(approval) = &mut record.approved
                && approval.built_from.is_empty()
            {
                approval.built_from = record.built_from.clone();
            }
        }
    }

    /// Pretty JSON, after checking the project.
    pub fn to_json(&self) -> Result<String, ProjectError> {
        self.validate()?;
        serde_json::to_string_pretty(self).map_err(|e| ProjectError::Parse(e.to_string()))
    }

    /// Checks the header, that the picture's file name stays inside the
    /// project folder, the settings, and that every result records exactly
    /// its stage's outputs.
    pub fn validate(&self) -> Result<(), ProjectError> {
        if self.format != FORMAT {
            return Err(ProjectError::Format(format!("format is {:?}, expected {FORMAT:?}", self.format)));
        }
        if self.version != VERSION {
            return Err(ProjectError::Format(format!(
                "unsupported version {} (this build reads version {VERSION})",
                self.version
            )));
        }
        if let Some(picture) = &self.picture
            && !is_picture_name(picture)
        {
            return Err(ProjectError::Invalid(format!(
                "picture {picture:?} must be a file name like picture.png in the project folder"
            )));
        }
        if self.picture.is_none() && self.stages.picture.output.is_some() {
            return Err(ProjectError::Invalid(
                "the picture stage has a result but no picture file is named".to_owned(),
            ));
        }
        let scale = self.settings.rig.texture_scale;
        if !(scale > 0.0 && scale <= 1.0) {
            return Err(ProjectError::Invalid(format!("rig texture_scale {scale} is outside (0, 1]")));
        }
        if self.settings.layers.width == 0 {
            return Err(ProjectError::Invalid("layers width must be at least 1".to_owned()));
        }
        for stage in Stage::ALL {
            if let Some(output) = &self.record(stage).output {
                check_outputs(stage, &output.fingerprints)?;
            }
        }
        Ok(())
    }

    /// What the project knows about `stage`.
    pub fn record(&self, stage: Stage) -> &StageRecord {
        let s = &self.stages;
        match stage {
            Stage::Picture => &s.picture,
            Stage::Layers => &s.layers,
            Stage::Rig => &s.rig,
            Stage::Persona => &s.persona,
            Stage::Voice => &s.voice,
        }
    }

    fn record_mut(&mut self, stage: Stage) -> &mut StageRecord {
        let s = &mut self.stages;
        match stage {
            Stage::Picture => &mut s.picture,
            Stage::Layers => &mut s.layers,
            Stage::Rig => &mut s.rig,
            Stage::Persona => &mut s.persona,
            Stage::Voice => &mut s.voice,
        }
    }

    /// Where `stage`'s result stands. Stale when an input's current
    /// fingerprint is not the one the result was built from, or an input
    /// stage has no result or is stale itself, so a change reaches every
    /// stage downstream of it.
    pub fn status(&self, stage: Stage) -> Status {
        let record = self.record(stage);
        let Some(output) = &record.output else {
            return Status::Pending;
        };
        if !self.stale_reasons(stage).is_empty() {
            return Status::Stale;
        }
        match &record.approved {
            Some(approval) if approval.output == output.fingerprints && approval.built_from == record.built_from => {
                Status::Approved
            }
            _ => Status::Ready,
        }
    }

    /// Why `stage`'s result is stale, one line per input; empty when it is
    /// not (or has no result).
    pub fn stale_reasons(&self, stage: Stage) -> Vec<String> {
        let record = self.record(stage);
        if record.output.is_none() {
            return Vec::new();
        }
        let mut reasons = Vec::new();
        for &input in stage.inputs() {
            let upstream = input.stage.label();
            match self.status(input.stage) {
                Status::Pending => reasons.push(format!("{upstream} has no result any more")),
                Status::Stale => reasons.push(format!("{upstream} is stale")),
                Status::Ready | Status::Approved => {
                    if self.current(input) != record.built_from.get(&input.key()) {
                        reasons.push(match input.output {
                            crate::output::VOICE_DESCRIPTION => "the persona's voice description changed".to_owned(),
                            _ => format!("{upstream} changed"),
                        });
                    }
                }
            }
        }
        reasons
    }

    /// Every stage's status, in [`Stage::ALL`] order.
    pub fn statuses(&self) -> [(Stage, Status); 5] {
        Stage::ALL.map(|stage| (stage, self.status(stage)))
    }

    /// The current fingerprint of `input`: its stage's output of that name.
    pub fn current(&self, input: Input) -> Option<&crate::Fingerprint> {
        self.record(input.stage).output.as_ref()?.fingerprints.get(input.output)
    }

    /// The fingerprints of `stage`'s inputs as they are now: what a result
    /// made now is built from (a job notes them when it starts, so the
    /// result is refused if they change before it is recorded).
    pub fn current_inputs(&self, stage: Stage) -> Fingerprints {
        stage.inputs().iter().filter_map(|&input| Some((input.key(), *self.current(input)?))).collect()
    }

    /// Whether `stage` may run: every stage it reads from is approved, so
    /// nothing is built on a result the user has not checked.
    pub fn can_run(&self, stage: Stage) -> Result<(), ProjectError> {
        for input in stage.inputs() {
            let status = self.status(input.stage);
            if status != Status::Approved {
                return Err(ProjectError::UpstreamNotApproved { stage, upstream: input.stage, status });
            }
        }
        Ok(())
    }

    /// Records a new result of `stage` made at `at` from its current
    /// inputs. A result identical to the approved one stays approved (a
    /// redo that changed nothing); any other waits for the user's check,
    /// and every stage built from an output that changed becomes stale.
    pub fn record_output(
        &mut self,
        stage: Stage,
        fingerprints: Fingerprints,
        note: impl Into<String>,
        at: u64,
    ) -> Result<(), ProjectError> {
        check_outputs(stage, &fingerprints)?;
        self.can_run(stage)?;
        let built_from = self.current_inputs(stage);
        let note = note.into();
        let record = self.record_mut(stage);
        record.built_from = built_from;
        record.output = Some(Output { fingerprints, at, note: note.clone() });
        record.history.push(Event { at, kind: EventKind::Ran, note });
        Ok(())
    }

    /// The user approves `stage`'s result. A stale result can be approved
    /// as it is ("kept"): it is then taken as built from the current
    /// inputs. Every input stage must be approved first.
    pub fn approve(&mut self, stage: Stage, at: u64) -> Result<(), ProjectError> {
        if self.record(stage).output.is_none() {
            return Err(ProjectError::NothingToApprove(stage));
        }
        self.can_run(stage)?;
        let kept = self.status(stage) == Status::Stale;
        let note = if kept { self.stale_reasons(stage).join("; ") } else { String::new() };
        let built_from = self.current_inputs(stage);
        let record = self.record_mut(stage);
        let output = record.output.as_ref().map(|o| o.fingerprints.clone()).unwrap_or_default();
        record.built_from = built_from.clone();
        record.approved = Some(Approval { output, built_from, at });
        record.history.push(Event { at, kind: if kept { EventKind::Kept } else { EventKind::Approved }, note });
        Ok(())
    }

    /// Records the user's feedback on `stage`'s result, for its next run.
    pub fn feedback(&mut self, stage: Stage, text: &str, at: u64) -> Result<(), ProjectError> {
        let text = text.trim();
        if text.is_empty() {
            return Err(ProjectError::EmptyFeedback);
        }
        self.record_mut(stage).history.push(Event { at, kind: EventKind::Feedback, note: text.to_owned() });
        Ok(())
    }

    /// Feedback given on `stage` since its last run, oldest first: what
    /// the next run should address.
    pub fn pending_feedback(&self, stage: Stage) -> Vec<&str> {
        let history = &self.record(stage).history;
        let since = history.iter().rposition(|e| e.kind == EventKind::Ran).map_or(0, |i| i + 1);
        history[since..].iter().filter(|e| e.kind == EventKind::Feedback).map(|e| e.note.as_str()).collect()
    }

    /// Removes `stage`'s result (and its approval); every stage built from
    /// it becomes stale.
    pub fn clear(&mut self, stage: Stage, note: impl Into<String>, at: u64) {
        let record = self.record_mut(stage);
        record.output = None;
        record.approved = None;
        record.built_from.clear();
        record.history.push(Event { at, kind: EventKind::Cleared, note: note.into() });
    }

    /// `stage`'s files changed outside the app: `Some` with their new
    /// fingerprints (edited, or found where there was no result), `None`
    /// when they are gone. An edited result keeps what it was built from
    /// and waits for the user's check again; a found one is taken as built
    /// from the current inputs.
    pub fn changed_on_disk(
        &mut self,
        stage: Stage,
        fingerprints: Option<Fingerprints>,
        at: u64,
    ) -> Result<(), ProjectError> {
        if let Some(fingerprints) = &fingerprints {
            check_outputs(stage, fingerprints)?;
        }
        let current = self.current_inputs(stage);
        let record = self.record_mut(stage);
        let note = match fingerprints {
            None => {
                record.output = None;
                "the files are gone"
            }
            Some(fingerprints) => {
                let found = record.output.is_none();
                if found {
                    record.built_from = current;
                }
                record.output = Some(Output { fingerprints, at, note: "changed on disk".to_owned() });
                if found { "found in the project folder" } else { "edited outside the app" }
            }
        };
        record.history.push(Event { at, kind: EventKind::ChangedOnDisk, note: note.to_owned() });
        Ok(())
    }

    /// The first stage that is not approved, in [`Stage::ALL`] order:
    /// where the user has work to do. `None` when all are approved.
    pub fn next_stage(&self) -> Option<Stage> {
        Stage::ALL.into_iter().find(|&stage| self.status(stage) != Status::Approved)
    }

    /// The rigger's model name: the rig setting, else the project's name.
    pub fn model_name(&self) -> &str {
        self.settings.rig.name.as_deref().filter(|n| !n.trim().is_empty()).unwrap_or(&self.name)
    }
}

/// Whether `name` is a plain picture file name: `picture.<ext>` with a
/// supported extension, no directory part.
fn is_picture_name(name: &str) -> bool {
    let Some(ext) = name.strip_prefix("picture.") else {
        return false;
    };
    PICTURE_EXTENSIONS.contains(&ext)
}

fn check_outputs(stage: Stage, fingerprints: &Fingerprints) -> Result<(), ProjectError> {
    let expected: Vec<String> = stage.outputs().iter().map(|s| (*s).to_owned()).collect();
    let got: Vec<String> = fingerprints.keys().cloned().collect();
    let mut sorted = expected.clone();
    sorted.sort();
    if got != sorted {
        return Err(ProjectError::Outputs { stage, expected, got });
    }
    Ok(())
}

/// For a document that failed the strict parse: the format or version
/// error, when it says it is another format or a version this build does
/// not read.
fn header_error(text: &str) -> Option<ProjectError> {
    let value: Value = serde_json::from_str(text).ok()?;
    match value.get("format") {
        Some(Value::String(format)) if format == FORMAT => {}
        Some(other) => return Some(ProjectError::Format(format!("format is {other}, expected {FORMAT:?}"))),
        None => return Some(ProjectError::Format(format!("no format field (expected {FORMAT:?})"))),
    }
    match value.get("version") {
        Some(Value::Number(n)) if n.as_u64() == Some(u64::from(VERSION)) => None,
        Some(version) => {
            Some(ProjectError::Format(format!("unsupported version {version} (this build reads version {VERSION})")))
        }
        None => None,
    }
}

/// `at` (seconds since the Unix epoch) as `2026-12-01 09:30 UTC`.
pub fn format_time(at: u64) -> String {
    let days = (at / 86_400) as i64;
    let seconds = at % 86_400;
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    let mut out = String::new();
    let _ = write!(out, "{year:04}-{month:02}-{day:02} {:02}:{:02} UTC", seconds / 3600, seconds % 3600 / 60);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Fingerprint;
    use crate::output::{FILES, VOICE_DESCRIPTION};
    use Stage::*;

    fn files(content: &str) -> Fingerprints {
        [(FILES.to_owned(), Fingerprint::of(content.as_bytes()))].into()
    }

    fn persona(card: &str, voice: &str) -> Fingerprints {
        [
            (FILES.to_owned(), Fingerprint::of(card.as_bytes())),
            (VOICE_DESCRIPTION.to_owned(), Fingerprint::of(voice.as_bytes())),
        ]
        .into()
    }

    fn statuses(project: &Project) -> Vec<Status> {
        project.statuses().iter().map(|(_, s)| *s).collect()
    }

    /// Every stage run and approved, in order.
    fn approved_project() -> Project {
        let mut p = Project::new("mika");
        for (stage, output) in [
            (Picture, files("picture")),
            (Layers, files("layers")),
            (Rig, files("model")),
            (Persona, persona("card", "a bright, clear voice")),
            (Voice, files("voice")),
        ] {
            p.record_output(stage, output, "", 10).unwrap();
            assert_eq!(p.status(stage), Status::Ready);
            p.approve(stage, 11).unwrap();
        }
        assert_eq!(statuses(&p), [Status::Approved; 5]);
        p
    }

    #[test]
    fn a_new_project_waits_for_its_picture() {
        let p = Project::new("mika");
        assert_eq!(statuses(&p), [Status::Pending; 5]);
        assert_eq!(p.can_run(Picture), Ok(()));
        assert_eq!(
            p.can_run(Layers),
            Err(ProjectError::UpstreamNotApproved { stage: Layers, upstream: Picture, status: Status::Pending })
        );
        assert_eq!(p.next_stage(), Some(Picture));
    }

    #[test]
    fn each_stage_waits_for_the_approval_of_what_it_reads() {
        let mut p = Project::new("mika");
        p.record_output(Picture, files("picture"), "", 1).unwrap();
        let error = p.record_output(Layers, files("layers"), "", 2).unwrap_err();
        assert_eq!(error.to_string(), "layers cannot run yet: Picture is ready, and must be approved first");
        p.approve(Picture, 3).unwrap();
        p.record_output(Layers, files("layers"), "imported", 4).unwrap();
        assert!(p.can_run(Rig).is_err());
        assert_eq!(p.can_run(Persona), Ok(()), "the persona reads only the picture");
        assert_eq!(p.approve(Rig, 5), Err(ProjectError::NothingToApprove(Rig)));
        assert_eq!(p.next_stage(), Some(Layers));
    }

    #[test]
    fn a_new_picture_makes_everything_downstream_stale() {
        let mut p = approved_project();
        p.record_output(Picture, files("another picture"), "", 20).unwrap();
        assert_eq!(statuses(&p), [Status::Ready, Status::Stale, Status::Stale, Status::Stale, Status::Stale]);
        assert_eq!(p.stale_reasons(Layers), ["Picture changed"]);
        assert_eq!(p.stale_reasons(Rig), ["Layers is stale"], "stale through the layers it reads");
        assert_eq!(p.stale_reasons(Voice), ["Persona is stale"]);
        // Approving the picture leaves the stages built from the old one stale.
        p.approve(Picture, 21).unwrap();
        assert_eq!(statuses(&p)[1..], [Status::Stale; 4]);
        assert_eq!(p.next_stage(), Some(Layers));
    }

    #[test]
    fn a_redo_that_changes_nothing_keeps_the_approval_and_everything_after_it() {
        let mut p = approved_project();
        p.record_output(Layers, files("layers"), "same import", 30).unwrap();
        assert_eq!(statuses(&p), [Status::Approved; 5]);
        assert_eq!(p.record(Layers).history.last().unwrap().kind, EventKind::Ran);
    }

    #[test]
    fn redoing_the_layers_touches_only_the_rig() {
        let mut p = approved_project();
        p.record_output(Layers, files("better layers"), "", 30).unwrap();
        assert_eq!(statuses(&p), [Status::Approved, Status::Ready, Status::Stale, Status::Approved, Status::Approved]);
        p.approve(Layers, 31).unwrap();
        assert_eq!(p.status(Rig), Status::Stale, "built from the old layers");
        p.record_output(Rig, files("new model"), "", 32).unwrap();
        assert_eq!(p.status(Rig), Status::Ready);
    }

    #[test]
    fn the_voice_follows_only_the_persona_voice_description() {
        let mut p = approved_project();
        // A redrafted card with the same voice description keeps the voice.
        p.record_output(Persona, persona("a new card", "a bright, clear voice"), "", 40).unwrap();
        assert_eq!(p.status(Persona), Status::Ready);
        assert_eq!(p.status(Voice), Status::Approved);
        assert_eq!(p.status(Rig), Status::Approved, "the rig does not read the persona");
        // A new description makes the voice stale.
        p.record_output(Persona, persona("a new card", "a low, calm voice"), "", 41).unwrap();
        assert_eq!(p.status(Voice), Status::Stale);
        assert_eq!(p.stale_reasons(Voice), ["the persona's voice description changed"]);
        assert!(p.can_run(Voice).is_err(), "the new persona is not approved yet");
        p.approve(Persona, 42).unwrap();
        assert_eq!(p.status(Voice), Status::Stale);
        assert_eq!(p.can_run(Voice), Ok(()));
    }

    #[test]
    fn a_stale_result_can_be_kept() {
        let mut p = approved_project();
        p.record_output(Picture, files("retouched picture"), "", 50).unwrap();
        assert!(p.approve(Layers, 51).is_err(), "the picture must be approved first");
        p.approve(Picture, 52).unwrap();
        p.approve(Layers, 53).unwrap();
        assert_eq!(p.status(Layers), Status::Approved);
        let last = p.record(Layers).history.last().unwrap();
        assert_eq!((last.kind, last.note.as_str()), (EventKind::Kept, "Picture changed"));
        // The rig was built from these very layers, so it is current again.
        assert_eq!(p.status(Rig), Status::Approved);
        assert_eq!(p.status(Persona), Status::Stale, "the persona was not kept");
    }

    #[test]
    fn outputs_must_be_the_stage_outputs() {
        let mut p = Project::new("mika");
        let error = p.record_output(Picture, persona("a", "b"), "", 1).unwrap_err();
        assert!(matches!(error, ProjectError::Outputs { stage: Picture, .. }), "{error}");
        p.record_output(Picture, files("p"), "", 1).unwrap();
        p.approve(Picture, 1).unwrap();
        assert!(p.record_output(Persona, files("card"), "", 1).is_err(), "the persona also has a voice description");
    }

    #[test]
    fn feedback_waits_for_the_next_run() {
        let mut p = Project::new("mika");
        assert_eq!(p.feedback(Picture, "  ", 1), Err(ProjectError::EmptyFeedback));
        p.feedback(Picture, "crop tighter", 1).unwrap();
        assert_eq!(p.pending_feedback(Picture), ["crop tighter"]);
        p.record_output(Picture, files("p"), "", 2).unwrap();
        assert!(p.pending_feedback(Picture).is_empty());
        p.feedback(Picture, "  brighter ", 3).unwrap();
        p.approve(Picture, 4).unwrap();
        p.feedback(Picture, "warmer", 5).unwrap();
        assert_eq!(p.pending_feedback(Picture), ["brighter", "warmer"]);
    }

    #[test]
    fn clearing_a_result_makes_what_was_built_from_it_stale() {
        let mut p = approved_project();
        p.clear(Layers, "removed by hand", 60);
        assert_eq!(
            statuses(&p),
            [Status::Approved, Status::Pending, Status::Stale, Status::Approved, Status::Approved]
        );
        assert_eq!(p.stale_reasons(Rig), ["Layers has no result any more"]);
    }

    #[test]
    fn files_changed_on_disk_wait_for_a_new_check() {
        let mut p = approved_project();
        // The model file deleted.
        p.changed_on_disk(Rig, None, 70).unwrap();
        assert_eq!(p.status(Rig), Status::Pending);
        // A model file found where there was none: built from the current layers.
        p.changed_on_disk(Rig, Some(files("another model")), 71).unwrap();
        assert_eq!(p.status(Rig), Status::Ready);
        assert_eq!(p.record(Rig).history.last().unwrap().note, "found in the project folder");
        // The approved file itself put back is approved again.
        p.changed_on_disk(Rig, Some(files("model")), 72).unwrap();
        assert_eq!(p.status(Rig), Status::Approved);
        // Layers retouched in an image editor.
        p.changed_on_disk(Layers, Some(files("retouched layers")), 73).unwrap();
        assert_eq!(p.status(Layers), Status::Ready);
        assert_eq!(p.status(Rig), Status::Stale);
        p.approve(Layers, 74).unwrap();
        assert_eq!(p.status(Layers), Status::Approved);
        assert!(p.changed_on_disk(Rig, Some(persona("a", "b")), 75).is_err());
    }

    #[test]
    fn identical_files_from_other_inputs_wait_for_a_check() {
        let mut p = approved_project();
        p.record_output(Picture, files("another picture"), "", 80).unwrap();
        p.approve(Picture, 81).unwrap();
        assert_eq!(p.status(Layers), Status::Stale);
        // "Import again" from the old picture's folder gives the same files:
        // approved for the old picture, not for this one.
        p.record_output(Layers, files("layers"), "imported again", 82).unwrap();
        assert_eq!(p.status(Layers), Status::Ready);
        assert_eq!(
            p.can_run(Rig).map_err(|e| e.to_string()),
            Err("rig cannot run yet: Layers is ready, and must be approved first".to_owned())
        );
        p.approve(Layers, 83).unwrap();
        assert_eq!(p.status(Layers), Status::Approved);
        assert_eq!(p.record(Layers).approved.as_ref().unwrap().built_from, p.current_inputs(Layers));
    }

    #[test]
    fn files_put_back_are_not_approved_for_inputs_nobody_checked() {
        let mut p = approved_project();
        p.changed_on_disk(Layers, None, 90).unwrap();
        p.record_output(Picture, files("another picture"), "", 91).unwrap();
        assert_eq!(p.status(Picture), Status::Ready);
        // The approved layers put back while the new picture waits for its check.
        p.changed_on_disk(Layers, Some(files("layers")), 92).unwrap();
        assert_eq!(p.status(Layers), Status::Ready, "approved for the old picture only");
        assert!(p.can_run(Rig).is_err(), "nothing runs on a picture nobody checked");
    }

    #[test]
    fn approvals_written_before_they_kept_their_inputs_still_hold() {
        let mut p = approved_project();
        p.picture = Some("picture.png".into());
        let mut value: Value = serde_json::from_str(&p.to_json().unwrap()).unwrap();
        for stage in Stage::ALL {
            if let Some(approved) = value["stages"][stage.name()].get_mut("approved") {
                approved.as_object_mut().unwrap().remove("built_from");
            }
        }
        let old = Project::from_json(&value.to_string()).unwrap();
        assert_eq!(statuses(&old), [Status::Approved; 5]);
        assert_eq!(old, p, "read as approved for the inputs recorded then");
    }

    #[test]
    fn the_model_name_defaults_to_the_project_name() {
        let mut p = Project::new("mika");
        assert_eq!(p.model_name(), "mika");
        p.settings.rig.name = Some("  ".into());
        assert_eq!(p.model_name(), "mika");
        p.settings.rig.name = Some("Mika v2".into());
        assert_eq!(p.model_name(), "Mika v2");
    }

    #[test]
    fn json_round_trips_and_status_is_never_stored() {
        let mut p = approved_project();
        p.picture = Some("picture.png".into());
        p.settings.rig.texture_scale = 0.5;
        p.feedback(Rig, "the bangs fold at full turn", 12).unwrap();
        let json = p.to_json().unwrap();
        assert!(!json.contains("\"status\""), "{json}");
        assert!(json.contains("\"built_from\""));
        let back = Project::from_json(&json).unwrap();
        assert_eq!(back, p);
        assert_eq!(statuses(&back), [Status::Approved; 5]);
        // Defaults fill what a hand-written file leaves out.
        let minimal = Project::from_json(r#"{"format": "vts-project", "version": 1, "name": "x"}"#).unwrap();
        assert_eq!(minimal, Project::new("x"));
    }

    #[test]
    fn foreign_and_broken_files_are_refused() {
        let error = Project::from_json(r#"{"format": "vts-model", "version": 1}"#).unwrap_err();
        assert!(matches!(error, ProjectError::Format(_)), "{error}");
        let error =
            Project::from_json(r#"{"format": "vts-project", "version": 2, "name": "x", "new": 1}"#).unwrap_err();
        assert_eq!(
            error.to_string(),
            "not a vtuber-studio project: unsupported version 2 (this build reads version 1)"
        );
        for version in [r#""1""#, "-1", "1.5", "null"] {
            let json = format!(r#"{{"format": "vts-project", "version": {version}, "name": "x"}}"#);
            let error = Project::from_json(&json).unwrap_err();
            assert!(matches!(error, ProjectError::Format(_)), "{version}: {error:?}");
        }
        let error = Project::from_json(r#"{"format": "vts-project", "version": 1, "name": "x", "typo": 1}"#);
        assert!(matches!(error, Err(ProjectError::Parse(_))), "{error:?}");
        assert!(matches!(Project::from_json("[1,"), Err(ProjectError::Parse(_))));
        for bad in ["../picture.png", "picture.exe", "picture.png/x", "photo.png", "/picture.png"] {
            let json = format!(r#"{{"format": "vts-project", "version": 1, "name": "x", "picture": "{bad}"}}"#);
            assert!(matches!(Project::from_json(&json), Err(ProjectError::Invalid(_))), "{bad}");
        }
        let json = r#"{"format": "vts-project", "version": 1, "name": "x", "settings": {"rig": {"texture_scale": 0}}}"#;
        assert!(matches!(Project::from_json(json), Err(ProjectError::Invalid(_))));
        let mut wrong = Project::new("x");
        wrong.stages.picture.output = Some(Output { fingerprints: persona("a", "b"), at: 0, note: String::new() });
        wrong.picture = Some("picture.png".into());
        assert!(matches!(wrong.to_json(), Err(ProjectError::Outputs { .. })));
        let mut unnamed = Project::new("x");
        unnamed.record_output(Picture, files("p"), "", 1).unwrap();
        let error = unnamed.to_json().unwrap_err();
        assert!(error.to_string().contains("no picture file is named"), "{error}");
    }

    #[test]
    fn times_are_formatted_in_utc() {
        assert_eq!(format_time(0), "1970-01-01 00:00 UTC");
        assert_eq!(format_time(951_782_400), "2000-02-29 00:00 UTC");
        assert_eq!(format_time(1_796_120_999), "2026-12-01 10:29 UTC");
    }
}

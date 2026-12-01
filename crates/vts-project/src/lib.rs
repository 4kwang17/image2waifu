//! Character projects: one folder per character holding what each stage of
//! the pipeline made from its picture, and how far the user has checked it.
//! The design is `docs/design/app.md`, section 2.
//!
//! ```text
//! picture ──► layers ──► rig
//!    └──────► persona ──► voice   (voice reads the persona's voice description)
//! ```
//!
//! - `stage`: the stages, their dependencies and statuses.
//! - `project`: [`Project`], the contents of `project.json`: per-stage
//!   results (as fingerprints), approvals and feedback history. Pure logic
//!   with no file access, so it also builds for `wasm32-unknown-unknown`.
//! - `dir` (native only): [`ProjectDir`], the folder itself: a stage's new
//!   result made anywhere as a [`Staged`] and written and recorded at once,
//!   fingerprinting the files, noticing files changed by hand, and the step
//!   boundaries ([`PersonaInput`], [`VoiceInput`], ...).

#[cfg(not(target_arch = "wasm32"))]
mod dir;
mod fingerprint;
mod project;
mod stage;

#[cfg(not(target_arch = "wasm32"))]
pub use dir::{
    DirError, ImportedLayers, LayerSource, Layout, PersonaInput, PersonaOutput, ProjectDir, Staged, VOICE_CLIP,
    VoiceInput, VoiceOutput, find_seethrough_output, import_layers,
};
pub use fingerprint::{Fingerprint, Fingerprints};
pub use project::{
    Approval, DEFAULT_LAYER_WIDTH, Event, EventKind, FORMAT, LayerSettings, Output, PICTURE_EXTENSIONS, Project,
    ProjectError, RigSettings, Settings, StageRecord, VERSION, format_time,
};
pub use stage::{Input, Stage, Status, output};

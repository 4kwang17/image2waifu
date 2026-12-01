//! The vtuber-studio model format: a rigged 2D puppet in one JSON file.
//!
//! A [`Model`] is a list of textured triangle meshes ([`Part`]s) drawn back to
//! front, the [`Parameter`]s that move them, and what connects the two:
//! per-vertex [`Morph`]s keyed on parameters, a tree of [`Deformer`]s (warp
//! lattices and rotations) the parts hang from, spring [`PhysicsRig`]s that
//! drive secondary motion such as hair sway, and named [`Expression`]s.
//!
//! Coordinates are canvas pixels: origin at the top-left corner of the canvas,
//! `x` to the right, `y` down. Angles are degrees, positive clockwise on screen.
//! The full contract, including the engine semantics, is in
//! `docs/design/rig.md`.
//!
//! ```no_run
//! # fn main() -> Result<(), vts_model::ModelError> {
//! let model = vts_model::Model::load(std::path::Path::new("character.vts.json"))?;
//! println!("{} parts, {} parameters", model.parts.len(), model.parameters.len());
//! # Ok(())
//! # }
//! ```
//!
//! [`Model::from_json`] and [`Model::load`] validate what they read, so a model
//! they return is safe to hand to the engine; [`Model::validate`] checks one
//! built in code. This crate has no GPU or windowing dependency and builds for
//! `wasm32-unknown-unknown`.

mod error;
mod io;
pub mod param;
mod texture;
mod types;
mod validate;

pub use error::{Issue, ModelError, ValidationError};
pub use texture::Texture;
pub use types::{
    Axis, Blend, Canvas, Deformer, Expression, ExpressionParam, InputMode, Mesh, Model, Morph, MorphKey, Parameter,
    Part, PhysicsInput, PhysicsOutput, PhysicsRig, Rect, RotationDeformer, RotationKey, RotationMorph, WarpDeformer,
};
pub use validate::{MAX_AXES, MAX_MAGNITUDE, MAX_PHYSICS_RATE, MAX_STOPS, MAX_TEXTURE_SIDE, MAX_WARP_CELLS};

/// The value of [`Model::format`]: what a file must say it is.
pub const FORMAT: &str = "vts-model";

/// The format version this crate reads and writes. Any change to the schema
/// bumps it; a reader rejects versions it does not know.
pub const VERSION: u32 = 1;

/// Seconds an expression fades in or out when the model does not say.
pub const DEFAULT_FADE_SECONDS: f32 = 0.4;

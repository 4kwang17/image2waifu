//! Pure-CPU evaluation of vtuber-studio models, independent of any host.
//!
//! - [`Rig`]: a validated [`vts_model::Model`] compiled for evaluation.
//!   [`Rig::evaluate_into`] turns a [`ParamStore`] into a [`Frame`]: every
//!   part's deformed vertex positions (one array, [`Frame::positions`]) and
//!   opacity. Draw order and clip masks are static ([`Rig::draw_order`],
//!   [`Rig::clip_masks`]), so a renderer uploads indices, UVs and textures
//!   once and only positions per frame, in one buffer write.
//! - [`Physics`]: spring secondary motion stepped by a caller-supplied `dt`.
//! - [`Idle`]: blink, breath, gaze and head drift from a seeded generator.
//! - [`Expressions`]: named poses faded in and out.
//! - [`Puppet`]: all of the above composed in the documented order, with
//!   lip-sync input.
//!
//! No wall clock, no threads, no I/O: on one target, the same model, inputs
//! and `dt` sequence always give the same frames. Across targets (native,
//! `wasm32-unknown-unknown`) frames agree to rounding but not bit for bit:
//! `sin` and `cos` come from each platform's math library. The semantics are
//! specified in `docs/design/rig.md`.

mod deform;
mod expression;
mod idle;
mod keyform;
mod params;
mod physics;
mod puppet;
mod rig;
#[cfg(test)]
mod test_model;

pub use deform::Affine;
pub use expression::Expressions;
pub use idle::{Idle, IdleChannels};
pub use params::{ParamInfo, ParamStore};
pub use physics::{FIXED_DT, MAX_DT, MAX_SUBSTEPS, Physics};
pub use puppet::Puppet;
pub use rig::{Frame, MAX_POSITION, PartPose, Rig};

/// Why a model cannot be evaluated.
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error(transparent)]
    Invalid(#[from] vts_model::ValidationError),
}

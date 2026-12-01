//! Layer sets: one character picture split into role-named RGBA layers.
//!
//! A [`LayerSet`] is the contract between the layer-decomposition stage and the
//! auto-rigger. Every layer has the same canvas size and holds one part
//! ("face", "eye_L", "hair_front", ...) painted where it sits on the character,
//! including what other parts hide, so the rig can move parts apart.
//!
//! [`seethrough`] maps the per-tag output of a See-through style decomposition
//! onto a layer set.

mod clean;
mod ops;
mod recolour;
mod role;
pub mod seethrough;
mod set;

pub use role::{ParseRoleError, Role, Side};
pub use set::{LayerSet, LayersError};

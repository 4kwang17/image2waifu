//! Auto-rigger: turns a role-named [`LayerSet`] into a rigged [`Model`]
//! with blink, gaze, lip-sync mouth, head turn, breathing and hair physics,
//! from geometry alone (no machine learning).
//!
//! Not implemented yet: [`rig`] checks its input and returns
//! [`RigError::NotImplemented`]. The plan it follows is the "Auto-rigger"
//! section of `docs/design/rig.md`.

use vts_layers::{LayerSet, Role};
use vts_model::Model;

/// How to rig a layer set.
#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    /// The model's display name.
    pub name: String,
}

impl Default for Options {
    fn default() -> Self {
        Self { name: "character".to_owned() }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum RigError {
    #[error("the layer set lacks required roles: {}", names(.0))]
    MissingRoles(Vec<Role>),
    #[error("auto-rigging is not implemented yet (planned in docs/design/rig.md)")]
    NotImplemented,
}

/// Rigs `layers` into a model.
pub fn rig(layers: &LayerSet, options: &Options) -> Result<Model, RigError> {
    let missing = layers.missing_required();
    if !missing.is_empty() {
        return Err(RigError::MissingRoles(missing));
    }
    let _ = options;
    Err(RigError::NotImplemented)
}

fn names(roles: &[Role]) -> String {
    roles.iter().map(Role::to_string).collect::<Vec<_>>().join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use vts_layers::Side;

    #[test]
    fn reports_missing_roles_before_anything_else() {
        let mut set = LayerSet::new(4, 4);
        set.insert(Role::Face, image::RgbaImage::new(4, 4)).unwrap();
        let err = rig(&set, &Options::default()).unwrap_err();
        assert_eq!(err.to_string(), "the layer set lacks required roles: eye_L, eye_R, mouth");
        for role in [Role::Eye(Side::Left), Role::Eye(Side::Right), Role::Mouth] {
            set.insert(role, image::RgbaImage::new(4, 4)).unwrap();
        }
        assert!(matches!(rig(&set, &Options::default()), Err(RigError::NotImplemented)));
    }
}

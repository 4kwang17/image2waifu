//! Standard parameter ids, with their recommended ranges.
//!
//! The ids match Live2D's standard parameters, so face trackers and other
//! hosts that speak those names drive a model without per-model wiring.
//! `L`/`R` name the character's own side: the left eye is on the viewer's
//! right.
//!
//! Signs, as the viewer sees the canvas:
//! - `AngleX` +: the head turns toward the viewer's right. `AngleY` +: it
//!   looks up. `AngleZ` +: its top tilts toward the viewer's right
//!   (clockwise).
//! - `BodyAngleX/Y/Z`: as the head's, for the upper body.
//! - `EyeBallX` +: the eyes look toward the viewer's right; `EyeBallY` +: up.
//! - `BrowLY/RY` +: raised. `BrowLAngle/RAngle` +: the outer end raised.
//! - `MouthForm` +: smile, −: frown.
//! - `HairFront/Side/Back` +: the hair tips swing toward the viewer's right.

use crate::Parameter;

pub const ANGLE_X: &str = "ParamAngleX";
pub const ANGLE_Y: &str = "ParamAngleY";
pub const ANGLE_Z: &str = "ParamAngleZ";
pub const BODY_ANGLE_X: &str = "ParamBodyAngleX";
pub const BODY_ANGLE_Y: &str = "ParamBodyAngleY";
pub const BODY_ANGLE_Z: &str = "ParamBodyAngleZ";
pub const BREATH: &str = "ParamBreath";
pub const EYE_L_OPEN: &str = "ParamEyeLOpen";
pub const EYE_R_OPEN: &str = "ParamEyeROpen";
pub const EYE_BALL_X: &str = "ParamEyeBallX";
pub const EYE_BALL_Y: &str = "ParamEyeBallY";
pub const BROW_L_Y: &str = "ParamBrowLY";
pub const BROW_R_Y: &str = "ParamBrowRY";
pub const BROW_L_ANGLE: &str = "ParamBrowLAngle";
pub const BROW_R_ANGLE: &str = "ParamBrowRAngle";
/// Lip-sync: 0 closed, 1 fully open.
pub const MOUTH_OPEN: &str = "ParamMouthOpenY";
pub const MOUTH_FORM: &str = "ParamMouthForm";
/// Blush strength.
pub const CHEEK: &str = "ParamCheek";
/// Physics output: front hair sway.
pub const HAIR_FRONT: &str = "ParamHairFront";
/// Physics output: side lock sway.
pub const HAIR_SIDE: &str = "ParamHairSide";
/// Physics output: back hair sway.
pub const HAIR_BACK: &str = "ParamHairBack";
/// A slow zero-mean drift the idle motion writes for hair physics to follow,
/// so the hair stirs while the head is still.
pub const AMBIENT_SWAY: &str = "ParamAmbientSway";

/// A standard parameter's recommended declaration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Standard {
    pub id: &'static str,
    pub name: &'static str,
    pub min: f32,
    pub max: f32,
    pub default: f32,
}

impl Standard {
    pub fn to_parameter(&self) -> Parameter {
        Parameter {
            id: self.id.to_owned(),
            name: self.name.to_owned(),
            min: self.min,
            max: self.max,
            default: self.default,
        }
    }
}

const fn std_param(id: &'static str, name: &'static str, min: f32, max: f32, default: f32) -> Standard {
    Standard { id, name, min, max, default }
}

/// Every standard parameter, in the order an editor lists them.
pub const STANDARD: &[Standard] = &[
    std_param(ANGLE_X, "Head turn", -30.0, 30.0, 0.0),
    std_param(ANGLE_Y, "Head nod", -30.0, 30.0, 0.0),
    std_param(ANGLE_Z, "Head tilt", -30.0, 30.0, 0.0),
    std_param(BODY_ANGLE_X, "Body turn", -10.0, 10.0, 0.0),
    std_param(BODY_ANGLE_Y, "Body lean", -10.0, 10.0, 0.0),
    std_param(BODY_ANGLE_Z, "Body tilt", -10.0, 10.0, 0.0),
    std_param(BREATH, "Breath", 0.0, 1.0, 0.0),
    std_param(EYE_L_OPEN, "Left eye open", 0.0, 1.0, 1.0),
    std_param(EYE_R_OPEN, "Right eye open", 0.0, 1.0, 1.0),
    std_param(EYE_BALL_X, "Gaze X", -1.0, 1.0, 0.0),
    std_param(EYE_BALL_Y, "Gaze Y", -1.0, 1.0, 0.0),
    std_param(BROW_L_Y, "Left brow height", -1.0, 1.0, 0.0),
    std_param(BROW_R_Y, "Right brow height", -1.0, 1.0, 0.0),
    std_param(BROW_L_ANGLE, "Left brow angle", -1.0, 1.0, 0.0),
    std_param(BROW_R_ANGLE, "Right brow angle", -1.0, 1.0, 0.0),
    std_param(MOUTH_OPEN, "Mouth open", 0.0, 1.0, 0.0),
    std_param(MOUTH_FORM, "Mouth form", -1.0, 1.0, 0.0),
    std_param(CHEEK, "Blush", 0.0, 1.0, 0.0),
    std_param(HAIR_FRONT, "Front hair sway", -1.0, 1.0, 0.0),
    std_param(HAIR_SIDE, "Side hair sway", -1.0, 1.0, 0.0),
    std_param(HAIR_BACK, "Back hair sway", -1.0, 1.0, 0.0),
    std_param(AMBIENT_SWAY, "Ambient sway", -1.0, 1.0, 0.0),
];

/// The standard declaration for `id`, if it is a standard id.
pub fn standard(id: &str) -> Option<&'static Standard> {
    STANDARD.iter().find(|s| s.id == id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_ids_are_unique_and_rest_inside_their_range() {
        for (i, s) in STANDARD.iter().enumerate() {
            assert!(s.min < s.max && (s.min..=s.max).contains(&s.default), "{}", s.id);
            assert!(STANDARD[..i].iter().all(|t| t.id != s.id), "duplicate {}", s.id);
        }
    }

    #[test]
    fn looks_up_by_id() {
        assert_eq!(standard(MOUTH_OPEN).map(|s| s.max), Some(1.0));
        assert_eq!(standard(EYE_L_OPEN).map(|s| s.to_parameter().default), Some(1.0));
        assert!(standard("ParamNope").is_none());
    }
}

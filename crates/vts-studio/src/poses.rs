//! The rig's check poses (docs/design/app.md 3.2): the poses `vts render
//! --sheet` draws, cycled one after another with easing. The wizard's rig
//! step shows them natively; the web player shows them when the page that
//! embeds it asks (`embed`).

use vts_engine::Puppet;
use vts_model::param;

/// A named set of parameter values; "left" and "right" are the viewer's.
pub type Pose = (&'static str, &'static [(&'static str, f32)]);

/// The check poses, in the order `vts render --sheet` draws them.
pub const POSES: [Pose; 14] = [
    ("neutral", &[]),
    ("eyes closed", &[(param::EYE_L_OPEN, 0.0), (param::EYE_R_OPEN, 0.0)]),
    ("mouth open", &[(param::MOUTH_OPEN, 1.0)]),
    ("smile", &[(param::MOUTH_FORM, 1.0)]),
    ("head turn left", &[(param::ANGLE_X, -30.0)]),
    ("head turn right", &[(param::ANGLE_X, 30.0)]),
    ("head down", &[(param::ANGLE_Y, -30.0)]),
    ("head up", &[(param::ANGLE_Y, 30.0)]),
    ("head tilt left", &[(param::ANGLE_Z, -30.0)]),
    ("head tilt right", &[(param::ANGLE_Z, 30.0)]),
    ("look left", &[(param::EYE_BALL_X, -1.0)]),
    ("look right", &[(param::EYE_BALL_X, 1.0)]),
    ("look up", &[(param::EYE_BALL_Y, 1.0)]),
    ("look down", &[(param::EYE_BALL_Y, -1.0)]),
];

/// Seconds each pose shows while cycling, easing in and out.
const POSE_SECONDS: f32 = 1.6;
const EASE_SECONDS: f32 = 0.35;

/// How the check preview moves the puppet.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Mode {
    /// Through every check pose the model has, one after another.
    #[default]
    Poses,
    /// Idle motion, as the viewer shows it.
    Idle,
    /// One check pose (an index into [`POSES`]), held.
    #[cfg_attr(target_arch = "wasm32", expect(dead_code, reason = "only the wizard holds a pose"))]
    Hold(usize),
}

/// The pose cycle's clock, and the mode the wizard's rig step chose.
#[derive(Debug, Default)]
pub struct Preview {
    #[cfg_attr(target_arch = "wasm32", expect(dead_code, reason = "the player passes its mode to `apply`"))]
    pub mode: Mode,
    clock: f32,
}

impl Preview {
    /// Starts the cycle from the first pose (a new model).
    pub fn restart(&mut self) {
        self.clock = 0.0;
    }

    /// Poses `puppet` for the frame `dt` seconds after the last, as `mode`
    /// says; returns the index of the check pose shown.
    pub fn apply(&mut self, puppet: &mut Puppet, mode: Mode, dt: f32) -> Option<usize> {
        let available: Vec<usize> =
            (0..POSES.len()).filter(|&i| POSES[i].1.iter().all(|(id, _)| puppet.base().index(id).is_some())).collect();
        puppet.set_idle_enabled(mode == Mode::Idle);
        let (index, weight) = match mode {
            Mode::Idle => {
                puppet.base_mut().reset();
                return None;
            }
            Mode::Hold(index) => (index, 1.0),
            Mode::Poses => {
                if dt.is_finite() {
                    self.clock += dt.clamp(0.0, 0.25);
                }
                let cycle = POSE_SECONDS * available.len().max(1) as f32;
                let t = self.clock.rem_euclid(cycle);
                let slot = ((t / POSE_SECONDS) as usize).min(available.len().saturating_sub(1));
                let local = t - slot as f32 * POSE_SECONDS;
                let ramp = (local.min(POSE_SECONDS - local) / EASE_SECONDS).clamp(0.0, 1.0);
                (available.get(slot).copied().unwrap_or(0), ramp * ramp * (3.0 - 2.0 * ramp))
            }
        };
        pose(puppet, index, weight);
        Some(index)
    }
}

/// Sets the puppet's base values to check pose `index`, `weight` of the
/// way from rest.
fn pose(puppet: &mut Puppet, index: usize, weight: f32) {
    let base = puppet.base_mut();
    base.reset();
    for &(id, value) in POSES.get(index).map_or(&[][..], |p| p.1) {
        if let Some(i) = base.index(id) {
            let rest = base.info(i).default;
            base.set(i, rest + (value - rest) * weight);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::tests::small_model;

    #[test]
    fn the_poses_match_the_check_sheet_and_cycle_with_easing() {
        let mut puppet = Puppet::new(small_model(), 1).unwrap();
        let mut preview = Preview::default();
        let mut seen = Vec::new();
        for _ in 0..200 {
            if let Some(i) = preview.apply(&mut puppet, Mode::Poses, 0.1)
                && seen.last() != Some(&i)
            {
                seen.push(i);
            }
        }
        assert!(!puppet.idle_enabled(), "cycling poses turns idle motion off");
        let names: Vec<&str> = seen.iter().map(|&i| POSES[i].0).collect();
        // The small model has one eye parameter and no AngleY or AngleZ:
        // the poses that need them are left out.
        assert_eq!(names[..5], ["neutral", "mouth open", "smile", "head turn left", "head turn right"], "{names:?}");
        assert!(!names.contains(&"eyes closed") && !names.contains(&"head down"), "{names:?}");

        preview.restart();
        // Frames are at most 0.25 s apart; halfway into the second pose's ease.
        for _ in 0..71 {
            preview.apply(&mut puppet, Mode::Poses, 0.025);
        }
        let half = puppet.base().get_id(param::MOUTH_OPEN).unwrap();
        assert!((0.3..0.7).contains(&half), "easing in: {half}");
        preview.apply(&mut puppet, Mode::Hold(4), 0.0);
        assert_eq!(puppet.base().get_id(param::ANGLE_X), Some(-30.0));
        assert_eq!(puppet.base().get_id(param::MOUTH_OPEN), Some(0.0), "a held pose starts from rest");
        assert_eq!(preview.apply(&mut puppet, Mode::Idle, 0.1), None);
        assert!(puppet.idle_enabled());
        assert_eq!(puppet.base().get_id(param::ANGLE_X), Some(0.0));
    }
}

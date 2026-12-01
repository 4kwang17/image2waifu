//! Per-role part morphs (`docs/design/rig.md` 3.6) and the hang of hair under
//! a roll (3.5): blink folds, gaze, brows, the two-island mouth, blush, hair
//! sway. Each is a morph on the part's own vertices, run before its turn
//! warp, so the turn carries it.
//!
//! Ported from Iki's `packages/editor/src/auto-rig/drivers.ts` (`blinkFold`,
//! `lashFold`, `gazeBindings`, `browBindings`, `mouthForm`, `hairSway`,
//! `lockSway`, `tiltHang`, `hairHangWeight`, `lockHangWeight`), rewritten for
//! canvas pixels with `y` down; the mouth's split opening is this design's.

use vts_layers::Side;
use vts_model::{Axis, Morph, MorphKey, param};

use crate::geom::{Bounds, rotation_offset};
use crate::profile::{
    BLUSH_REST, BROW_RAISE, BROW_TILT_DEG, GAZE_X, GAZE_Y, HEAD_STOPS, LASH_SAG, LASH_THIN, LASH_UNDER,
    MOUTH_FORM_LIFT, MOUTH_FORM_PIVOT, MOUTH_FORM_WIDEN_FROWN, MOUTH_FORM_WIDEN_SMILE, MOUTH_INNER_SHOW,
    MOUTH_OPEN_TAPER, MOUTH_UPPER_SHARE, MOUTH_WIDEN, SWAY, SWAY_CURVE,
};

pub(crate) fn axis(param: &str, stops: &[f32]) -> Axis {
    Axis { param: param.to_owned(), stops: stops.to_vec() }
}

fn key(offsets: Vec<[f32; 2]>) -> MorphKey {
    MorphKey { offsets, opacity: None }
}

/// A key at rest: no offsets.
fn rest() -> MorphKey {
    MorphKey::default()
}

/// A 1D morph whose key at each stop is `f(stop, vertex)` (a stop where
/// every offset is zero stores none).
pub(crate) fn morph_1d(param: &str, stops: &[f32], pos: &[[f32; 2]], f: impl Fn(f32, [f32; 2]) -> [f32; 2]) -> Morph {
    let keys = stops
        .iter()
        .map(|&v| {
            let offsets: Vec<[f32; 2]> = pos.iter().map(|&p| f(v, p)).collect();
            if offsets.iter().all(|o| *o == [0.0, 0.0]) { rest() } else { key(offsets) }
        })
        .collect();
    Morph { axes: vec![axis(param, stops)], keys }
}

pub(crate) fn eye_open_param(side: Side) -> &'static str {
    match side {
        Side::Left => param::EYE_L_OPEN,
        Side::Right => param::EYE_R_OPEN,
    }
}

/// Eye white and lower lash: at `EyeOpen` 0 every vertex folds flat onto
/// the crease.
pub(crate) fn blink(side: Side, pos: &[[f32; 2]], crease: f32) -> Morph {
    morph_1d(eye_open_param(side), &[0.0, 1.0], pos, |v, p| if v == 0.0 { [0.0, crease - p[1]] } else { [0.0, 0.0] })
}

/// Upper lash: shut, its bottom lands just under the crease, its thickness
/// halves and its middle sags, so the closed lid does not read as a smile.
/// `u` is clamped to the landmark box (`lash`): the vertices span the crop,
/// and a faint tail past the box would otherwise swing up by `u²`.
pub(crate) fn lash_blink(side: Side, pos: &[[f32; 2]], crease: f32, eye_h: f32, lash: Bounds) -> Morph {
    let half = (lash.w() / 2.0).max(1e-3);
    morph_1d(eye_open_param(side), &[0.0, 1.0], pos, |v, p| {
        if v != 0.0 {
            return [0.0, 0.0];
        }
        let u = ((p[0] - lash.cx()) / half).clamp(-1.0, 1.0);
        let y = crease + LASH_UNDER * eye_h - LASH_THIN * (lash.y1 - p[1]) + LASH_SAG * lash.h() * (1.0 - u * u);
        [0.0, y - p[1]]
    })
}

/// Iris: the gaze moves it a share of its own width (it is clipped to the
/// eye white, so it never spills and is cut away when the white folds).
pub(crate) fn gaze(pos: &[[f32; 2]], iris_w: f32) -> [Morph; 2] {
    [
        morph_1d(param::EYE_BALL_X, &[-1.0, 1.0], pos, |v, _| [v * GAZE_X * iris_w, 0.0]),
        morph_1d(param::EYE_BALL_Y, &[-1.0, 1.0], pos, |v, _| [0.0, -v * GAZE_Y * iris_w]),
    ]
}

/// Brow: raised and lowered `BROW_RAISE` hh, and tilted about its box's
/// centre so +1 raises its outer end.
pub(crate) fn brow(side: Side, pos: &[[f32; 2]], hh: f32, centre: [f32; 2]) -> [Morph; 2] {
    let (y_param, angle_param, sign) = match side {
        Side::Left => (param::BROW_L_Y, param::BROW_L_ANGLE, -1.0),
        Side::Right => (param::BROW_R_Y, param::BROW_R_ANGLE, 1.0),
    };
    [
        morph_1d(y_param, &[-1.0, 1.0], pos, |v, _| [0.0, -v * BROW_RAISE * hh]),
        morph_1d(angle_param, &[-1.0, 0.0, 1.0], pos, |v, p| rotation_offset(p, centre, sign * v * BROW_TILT_DEG)),
    ]
}

/// How far the mouth opens at `x`, as a share of the full opening: 1 at its
/// centre, tapering to 0 at its corners (`mouth` is its landmark box).
pub(crate) fn mouth_taper(x: f32, mouth: Bounds) -> f32 {
    let u = (x - mouth.cx()) / (mouth.w() / 2.0).max(1e-3);
    (1.0 - u * u).max(0.0).powf(MOUTH_OPEN_TAPER)
}

/// Where the opening's edge goes at `MouthOpenY` 1 from a point at `x` on
/// one lip: the upper lip rises `0.15·H`, the lower lip drops `0.85·H`, both
/// tapered toward the corners, and every point widens.
fn lip_offset(x: f32, upper: bool, mouth: Bounds, open_h: f32) -> [f32; 2] {
    let share = if upper { -MOUTH_UPPER_SHARE } else { 1.0 - MOUTH_UPPER_SHARE };
    [MOUTH_WIDEN * (x - mouth.cx()), share * open_h * mouth_taper(x, mouth)]
}

/// The mouth drawing opens in two islands, parted along its lip line: at
/// `MouthOpenY` 1 every vertex of the upper island moves as the upper lip
/// at its `x`, every vertex of the lower island as the lower lip.
pub(crate) fn mouth_open(pos: &[[f32; 2]], upper: &[bool], mouth: Bounds, open_h: f32) -> Morph {
    let keys = vec![rest(), key(pos.iter().zip(upper).map(|(p, &up)| lip_offset(p[0], up, mouth, open_h)).collect())];
    Morph { axes: vec![axis(param::MOUTH_OPEN, &[0.0, 1.0])], keys }
}

/// The synthesized interior: a strip of rows of vertices collapsed on the
/// parting line, hidden at rest. Opened, its top row follows the upper lip
/// and its bottom row the lower lip (`v`, per vertex, is its row's share of
/// the way down), so it fills the lens between the islands exactly. Its
/// shape opens linearly, but it is fully opaque from `MOUTH_INNER_SHOW` on,
/// so a half-open mouth is not see-through.
pub(crate) fn mouth_inner_open(pos: &[[f32; 2]], v: &[f32], mouth: Bounds, open_h: f32) -> Morph {
    let at = |share: f32| -> Vec<[f32; 2]> {
        pos.iter()
            .zip(v)
            .map(|(p, &v)| {
                let (up, down) = (lip_offset(p[0], true, mouth, open_h), lip_offset(p[0], false, mouth, open_h));
                [share * up[0], share * (up[1] + v * (down[1] - up[1]))]
            })
            .collect()
    };
    let keys = vec![
        MorphKey { offsets: Vec::new(), opacity: Some(0.0) },
        MorphKey { offsets: at(MOUTH_INNER_SHOW), opacity: Some(1.0) },
        MorphKey { offsets: at(1.0), opacity: Some(1.0) },
    ];
    Morph { axes: vec![axis(param::MOUTH_OPEN, &[0.0, MOUTH_INNER_SHOW, 1.0])], keys }
}

/// `MouthForm`: a smile lifts the corners and widens a little, a frown the
/// reverse. `u` is clamped to the landmark box, as in `lash_blink`: soft lip
/// shading past it lifts as the corner does.
pub(crate) fn mouth_form(pos: &[[f32; 2]], mouth: Bounds) -> Morph {
    let (cx, half, lift) = (mouth.cx(), (mouth.w() / 2.0).max(1e-3), MOUTH_FORM_LIFT * mouth.h());
    morph_1d(param::MOUTH_FORM, &[-1.0, 0.0, 1.0], pos, |v, p| {
        if v == 0.0 {
            return [0.0, 0.0];
        }
        let u = ((p[0] - cx) / half).clamp(-1.0, 1.0);
        let widen = if v > 0.0 { MOUTH_FORM_WIDEN_SMILE } else { MOUTH_FORM_WIDEN_FROWN };
        [v * widen * (p[0] - cx), -v * lift * (u * u - MOUTH_FORM_PIVOT)]
    })
}

/// Blush: `Cheek` fades it from `BLUSH_REST` to as drawn.
pub(crate) fn blush() -> Morph {
    Morph {
        axes: vec![axis(param::CHEEK, &[0.0, 1.0])],
        keys: vec![MorphKey { offsets: Vec::new(), opacity: Some(BLUSH_REST) }, MorphKey::default()],
    }
}

/// Hair sway: the tips swing `SWAY` hh at ±1, pinned at `top`, growing as
/// `share^SWAY_CURVE` down to `bottom`, times `free(x)` (0 where the hair is
/// held on a side of the frame, 3.5).
pub(crate) fn sway(param: &str, pos: &[[f32; 2]], top: f32, bottom: f32, hh: f32, free: impl Fn(f32) -> f32) -> Morph {
    let span = (bottom - top).max(1e-3);
    morph_1d(param, &[-1.0, 1.0], pos, |v, p| {
        let share = ((p[1] - top) / span).clamp(0.0, 1.0).powf(SWAY_CURVE);
        [v * SWAY * hh * share * free(p[0]), 0.0]
    })
}

/// A sway whose share at each vertex is `share(p)`: the tips swing `amp`
/// pixels at ±1 (the bangs and the locks split from them, `hair.rs`).
pub(crate) fn sway_by(param: &str, pos: &[[f32; 2]], amp: f32, share: impl Fn([f32; 2]) -> f32) -> Morph {
    morph_1d(param, &[-1.0, 1.0], pos, |v, p| [v * amp * share(p), 0.0])
}

/// Hang under a roll: on `AngleZ` each vertex turns back by `g(y)` of the
/// roll `roll_deg` about `pivot`, so the hair hangs instead of swinging out
/// like a board. `None` when nothing hangs.
pub(crate) fn hang(pos: &[[f32; 2]], pivot: [f32; 2], roll_deg: f32, g: impl Fn(f32) -> f32) -> Option<Morph> {
    if pos.iter().all(|p| g(p[1]) == 0.0) {
        return None;
    }
    Some(morph_1d(param::ANGLE_Z, &HEAD_STOPS, pos, |v, p| rotation_offset(p, pivot, -(v / 30.0) * roll_deg * g(p[1]))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rest_key_stores_no_offsets() {
        let m = blink(Side::Left, &[[0.0, 0.0], [1.0, 4.0]], 3.0);
        assert_eq!(m.keys[0].offsets, vec![[0.0, 3.0], [0.0, -1.0]]);
        assert!(m.keys[1].offsets.is_empty());
    }

    #[test]
    fn brow_angle_raises_the_outer_end() {
        // brow_L sits on the viewer's right: its outer end has the larger x.
        let pos = [[90.0, 50.0], [110.0, 50.0]];
        let [_, tilt] = brow(Side::Left, &pos, 100.0, [100.0, 50.0]);
        let raised = &tilt.keys[2].offsets;
        assert!(raised[1][1] < 0.0 && raised[0][1] > 0.0, "{raised:?}");
        let [_, tilt] = brow(Side::Right, &pos, 100.0, [100.0, 50.0]);
        let raised = &tilt.keys[2].offsets;
        assert!(raised[0][1] < 0.0 && raised[1][1] > 0.0, "{raised:?}");
    }

    #[test]
    fn faint_tails_past_the_landmark_box_do_not_swing_out() {
        // Vertices span the crop (alpha >= 8), the boxes are landmark boxes
        // (alpha >= 128): a faint lash tail or soft lip shading reaches far
        // past them, where u² grew without bound.
        let lash = Bounds::new(90.0, 40.0, 110.0, 46.0);
        let (crease, eye_h) = (60.0, 20.0);
        let pos = [[110.0, 44.0], [160.0, 44.0]];
        let shut = &lash_blink(Side::Left, &pos, crease, eye_h, lash).keys[0].offsets;
        assert!((shut[0][1] - shut[1][1]).abs() < 1e-4, "the tail moves as the box's end: {shut:?}");
        let mouth = Bounds::new(95.0, 100.0, 105.0, 104.0);
        let pos = [[105.0, 102.0], [200.0, 102.0]];
        let smile = &mouth_form(&pos, mouth).keys[2].offsets;
        assert!((smile[0][1] - smile[1][1]).abs() < 1e-4, "the shading lifts as the corner: {smile:?}");
    }

    #[test]
    fn a_smile_lifts_the_corners() {
        let mouth = Bounds::new(90.0, 100.0, 110.0, 110.0);
        let m = mouth_form(&[[90.0, 105.0], [100.0, 105.0]], mouth);
        let smile = &m.keys[2].offsets;
        assert!(smile[0][1] < 0.0, "corner rises");
        assert!(smile[1][1] > 0.0, "middle dips");
    }
}

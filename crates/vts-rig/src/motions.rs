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
    BLUSH_REST, BROW_RAISE, BROW_TILT_DEG, EYE_L_SMILE, EYE_R_SMILE, GAZE_X, GAZE_Y, HEAD_STOPS, LASH_SAG, LASH_THIN,
    LASH_UNDER, MOUTH_FORM_LIFT, MOUTH_FORM_LIFT_WIDE, MOUTH_FORM_PIVOT, MOUTH_FORM_WIDEN_FROWN,
    MOUTH_FORM_WIDEN_SMILE, MOUTH_INNER_SHOW, MOUTH_NARROW, MOUTH_OPEN_TAPER, MOUTH_UPPER_SHARE, MOUTH_WIDE,
    MOUTH_WIDTH, SMILE_ARCH, SMILE_DROP, SMILE_LIFT, SWAY, SWAY_CURVE,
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

pub(crate) fn eye_smile_param(side: Side) -> &'static str {
    match side {
        Side::Left => EYE_L_SMILE,
        Side::Right => EYE_R_SMILE,
    }
}

/// An eye's lid shapes, for the morphs on `EyeOpen × EyeSmile` (stops
/// `[0, 1]` each; key `i + 2j`, `i` over the opening): `eye` its white's
/// landmark box, `crease` where the lid folds shut.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Lids {
    pub eye: Bounds,
    pub crease: f32,
}

impl Lids {
    /// `x` across the eye, `−1..1` over its white.
    fn u(&self, x: f32) -> f32 {
        ((x - self.eye.cx()) / (self.eye.w() / 2.0).max(1e-3)).clamp(-1.0, 1.0)
    }

    /// The line a smiling eye closes onto: an arch, highest in the middle
    /// (`^`), its ends a little under the crease.
    fn arch(&self, x: f32) -> f32 {
        let u = self.u(x);
        self.crease + SMILE_DROP * self.eye.h() - SMILE_ARCH * self.eye.h() * (1.0 - u * u)
    }

    /// How far a smiling open eye's lower lid lifts at `x`: an arc, most in
    /// the middle.
    fn lift(&self, x: f32) -> f32 {
        let u = self.u(x);
        SMILE_LIFT * self.eye.h() * (1.0 - u * u)
    }

    fn morph(&self, side: Side, pos: &[[f32; 2]], key: impl Fn(usize, [f32; 2]) -> [f32; 2]) -> Morph {
        let keys = (0..4)
            .map(|k| {
                let offsets: Vec<[f32; 2]> = pos.iter().map(|&p| key(k, p)).collect();
                if offsets.iter().all(|o| *o == [0.0, 0.0]) { rest() } else { self::key(offsets) }
            })
            .collect();
        Morph { axes: vec![axis(eye_open_param(side), &[0.0, 1.0]), axis(eye_smile_param(side), &[0.0, 1.0])], keys }
    }

    /// Eye white: shut, it folds flat onto the crease (the lower lid rising
    /// `1 − BLINK` of the eye, the upper lid falling the rest); shut and
    /// smiling, onto the arch; open and smiling, its lower half lifts into
    /// an arc (the iris, clipped to it, loses its bottom).
    pub fn white(&self, side: Side, pos: &[[f32; 2]]) -> Morph {
        let mid = self.eye.cy();
        let low = (self.eye.y1 - mid).max(1e-3);
        self.morph(side, pos, |k, [x, y]| match k {
            0 => [0.0, self.crease - y],
            2 => [0.0, self.arch(x) - y],
            3 => [0.0, -self.lift(x) * ((y - mid) / low).clamp(0.0, 1.0)],
            _ => [0.0, 0.0],
        })
    }

    /// Lower lash: as the white's points where it lies (it runs along the
    /// white's lower edge, and up its sides at the corners, where an open
    /// smile lifts the white less: lifted whole, the lash floated over the
    /// lower iris there).
    pub fn lower_lash(&self, side: Side, pos: &[[f32; 2]]) -> Morph {
        self.white(side, pos)
    }

    /// A lid line the rigger painted (`lid.rs`): as the lower lash, and
    /// shown only while the eye smiles open, so the model at rest is the
    /// picture.
    pub fn painted_lid(&self, side: Side, pos: &[[f32; 2]]) -> Morph {
        let mut morph = self.white(side, pos);
        for key in &mut morph.keys[..3] {
            key.opacity = Some(0.0);
        }
        morph
    }

    /// Upper lash (`lash` its landmark box, `bottom(x)` its drawn lower edge
    /// in each column): shut, its bottom lands just under the crease, its
    /// thickness halves and its middle sags, so the closed lid does not read
    /// as a smile; shut and smiling, each column's lower edge lands just
    /// under the arch, its thickness halved, without the sag (`^`). `u` for
    /// the sag is clamped to the lash's landmark box: the vertices span the
    /// crop, and a faint tail past the box would otherwise swing up by
    /// `u²`. (The plain blink measures the thickness from the box's bottom,
    /// which on a lash drawn arched lifts its middle as the sag lowers it;
    /// shut and smiling, from the box's bottom it lifted an arched lash's
    /// middle a fifth of the eye over the arch, and a smiling blink half
    /// way opened skin between the lash and the white.)
    pub fn upper_lash(&self, side: Side, pos: &[[f32; 2]], lash: Bounds, bottom: impl Fn(f32) -> f32) -> Morph {
        let (eye_h, half) = (self.eye.h(), (lash.w() / 2.0).max(1e-3));
        self.morph(side, pos, |k, [x, y]| match k {
            0 => {
                let u = ((x - lash.cx()) / half).clamp(-1.0, 1.0);
                let thin = LASH_UNDER * eye_h - LASH_THIN * (lash.y1 - y);
                [0.0, self.crease + thin + LASH_SAG * lash.h() * (1.0 - u * u) - y]
            }
            2 => [0.0, self.arch(x) + LASH_UNDER * eye_h - LASH_THIN * (bottom(x) - y) - y],
            _ => [0.0, 0.0],
        })
    }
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

/// How the mouth opens at `MouthOpenY` 1: `h` its height, `widen` the share
/// of each point's distance from its centre it moves out by.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Opening {
    pub h: f32,
    pub widen: f32,
}

/// Where the opening's edge goes at `MouthOpenY` 1 from a point at `x` on
/// one lip: the upper lip rises `0.15·H`, the lower lip drops `0.85·H`, both
/// tapered toward the corners, and every point widens.
fn lip_offset(x: f32, upper: bool, mouth: Bounds, open: Opening) -> [f32; 2] {
    let share = if upper { -MOUTH_UPPER_SHARE } else { 1.0 - MOUTH_UPPER_SHARE };
    [open.widen * (x - mouth.cx()), share * open.h * mouth_taper(x, mouth)]
}

/// The mouth drawing opens in two islands, parted along its lip line: at
/// `MouthOpenY` 1 every vertex of the upper island moves as the upper lip
/// at its `x`, every vertex of the lower island as the lower lip.
pub(crate) fn mouth_open(pos: &[[f32; 2]], upper: &[bool], mouth: Bounds, open: Opening) -> Morph {
    let keys = vec![rest(), key(pos.iter().zip(upper).map(|(p, &up)| lip_offset(p[0], up, mouth, open)).collect())];
    Morph { axes: vec![axis(param::MOUTH_OPEN, &[0.0, 1.0])], keys }
}

/// The synthesized interior: a strip of rows of vertices collapsed on the
/// parting line, hidden at rest. Opened, its top row follows the upper lip
/// and its bottom row the lower lip (`v`, per vertex, is its row's share of
/// the way down), so it fills the lens between the islands exactly. Its
/// shape opens linearly, but it is fully opaque from `MOUTH_INNER_SHOW` on,
/// so a half-open mouth is not see-through.
pub(crate) fn mouth_inner_open(pos: &[[f32; 2]], v: &[f32], mouth: Bounds, open: Opening) -> Morph {
    let at = |share: f32| -> Vec<[f32; 2]> {
        pos.iter()
            .zip(v)
            .map(|(p, &v)| {
                let (up, down) = (lip_offset(p[0], true, mouth, open), lip_offset(p[0], false, mouth, open));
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
    let lift = (MOUTH_FORM_LIFT * mouth.h()).max(MOUTH_FORM_LIFT_WIDE * mouth.w());
    let (cx, half) = (mouth.cx(), (mouth.w() / 2.0).max(1e-3));
    morph_1d(param::MOUTH_FORM, &[-1.0, 0.0, 1.0], pos, |v, p| {
        if v == 0.0 {
            return [0.0, 0.0];
        }
        let u = ((p[0] - cx) / half).clamp(-1.0, 1.0);
        let widen = if v > 0.0 { MOUTH_FORM_WIDEN_SMILE } else { MOUTH_FORM_WIDEN_FROWN };
        [v * widen * (p[0] - cx), -v * lift * (u * u - MOUTH_FORM_PIVOT)]
    })
}

/// `ParamMouthWidth` (the rigger's own, for vowels): +1 widens the mouth by
/// `MOUTH_WIDE` of each point's distance from its centre, −1 narrows it by
/// `MOUTH_NARROW` (a pursed "u"). Its offsets depend on `x` alone, as the
/// form's, so the interior and the lips stay together.
pub(crate) fn mouth_width(pos: &[[f32; 2]], mouth: Bounds) -> Morph {
    let cx = mouth.cx();
    morph_1d(MOUTH_WIDTH, &[-1.0, 0.0, 1.0], pos, |v, p| {
        let k = if v > 0.0 { MOUTH_WIDE } else { MOUTH_NARROW };
        [v * k * (p[0] - cx), 0.0]
    })
}

/// Blush: `Cheek` fades it to as drawn, from `BLUSH_REST` for a blush the
/// picture has and from nothing for one the rigger `painted`.
pub(crate) fn blush(painted: bool) -> Morph {
    let rest = if painted { 0.0 } else { BLUSH_REST };
    Morph {
        axes: vec![axis(param::CHEEK, &[0.0, 1.0])],
        keys: vec![MorphKey { offsets: Vec::new(), opacity: Some(rest) }, MorphKey::default()],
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

    fn lids() -> Lids {
        Lids { eye: Bounds::new(-10.0, 0.0, 10.0, 4.0), crease: 3.0 }
    }

    #[test]
    fn a_rest_key_stores_no_offsets() {
        let m = lids().white(Side::Left, &[[0.0, 0.0], [1.0, 4.0]]);
        assert_eq!(m.keys[0].offsets, vec![[0.0, 3.0], [0.0, -1.0]]);
        assert!(m.keys[1].offsets.is_empty());
        assert_eq!(m.axes[1].param, EYE_L_SMILE);
    }

    #[test]
    fn a_smiling_eye_closes_onto_an_arch_and_lifts_its_lower_lid_open() {
        // Regression: the eyes had no smile; the smile only narrowed them.
        let l = Lids { eye: Bounds::new(80.0, 40.0, 120.0, 60.0), crease: 54.4 };
        let pos = [[80.0, 40.0], [100.0, 40.0], [120.0, 60.0], [100.0, 60.0], [100.0, 45.0]];
        let white = l.white(Side::Right, &pos);
        let shut = |k: usize, i: usize| pos[i][1] + white.keys[k].offsets[i][1];
        // Shut and smiling: the middle higher than the ends (`^`), all on
        // one line; shut plain, level on the crease.
        assert!(shut(2, 1) < shut(2, 0) - 0.2 * 20.0 && (shut(2, 3) - shut(2, 1)).abs() < 1e-4);
        assert!((shut(0, 0) - 54.4).abs() < 1e-4 && (shut(0, 1) - 54.4).abs() < 1e-4);
        // Open and smiling: the lower lid's middle lifts, its upper half and
        // the corners stay.
        let open = &white.keys[3].offsets;
        assert!(open[3][1] < -0.2 * 20.0 && open[2][1].abs() < 1e-4 && open[4][1] == 0.0 && open[1][1] == 0.0);
        let lash =
            l.upper_lash(Side::Right, &[[100.0, 38.0], [80.0, 38.0]], Bounds::new(78.0, 36.0, 122.0, 40.0), |_| 40.0);
        let mid = 38.0 + lash.keys[2].offsets[0][1];
        let end = 38.0 + lash.keys[2].offsets[1][1];
        assert!(mid < end, "the shut smiling lash arches: {mid} {end}");
        assert!(lash.keys[3].offsets.is_empty(), "an open smile leaves the upper lash");
    }

    #[test]
    fn an_arched_lash_meets_the_white_through_a_smiling_blink() {
        // Regression: shut and smiling, the upper lash thinned from its
        // box's bottom, so a lash drawn arched (its middle a fifth of the eye
        // above its corners) landed its middle that far over the arch, and
        // half way through a smiling blink skin showed between it and the
        // white. Each column's lower edge now lands just under the arch and
        // follows the white's top edge on the way.
        let eye = Bounds::new(80.0, 40.0, 120.0, 60.0);
        let l = Lids { eye, crease: 54.4 };
        // The lash's lower edge: 41 in the middle, 50 at the corners.
        let bottom = |x: f32| 41.0 + 9.0 * ((x - 100.0) / 20.0).powi(2).min(1.0);
        let lash_box = Bounds::new(78.0, 37.0, 122.0, 50.0);
        let xs = [82.0, 90.0, 100.0, 110.0, 118.0];
        let pos: Vec<[f32; 2]> = xs.iter().map(|&x| [x, bottom(x)]).collect();
        let lash = l.upper_lash(Side::Left, &pos, lash_box, bottom);
        // The white's top edge there: its rest top row, `eye.y0`, at each x.
        let tops: Vec<[f32; 2]> = xs.iter().map(|&x| [x, eye.y0]).collect();
        let white = l.white(Side::Left, &tops);
        for (i, &x) in xs.iter().enumerate() {
            let shut = pos[i][1] + lash.keys[2].offsets[i][1];
            assert!((shut - (l.arch(x) + LASH_UNDER * eye.h())).abs() < 1e-3, "x {x}: {shut} vs {}", l.arch(x));
            // Half way (EyeOpen 0.5, smiling): keys 2 and 3 blended.
            let half = |m: &Morph, p: f32, i: usize| {
                let at = |k: usize| m.keys[k].offsets.get(i).map_or(0.0, |o| o[1]);
                p + 0.5 * at(2) + 0.5 * at(3)
            };
            let (lash_y, white_y) = (half(&lash, pos[i][1], i), half(&white, eye.y0, i));
            assert!(
                lash_y >= white_y - 0.01,
                "x {x}: the lash's lower edge at {lash_y}, over the white's top {white_y}"
            );
        }
    }

    #[test]
    fn an_open_smile_lifts_the_lower_lash_with_the_white() {
        // Regression: the lower lash lifted whole while the white's lower
        // edge lifted less up its sides, so the lash's corners floated over
        // the lower iris. A lash point anywhere moves as the white's point
        // there.
        let l = Lids { eye: Bounds::new(80.0, 40.0, 120.0, 60.0), crease: 54.4 };
        let pos = [[100.0, 60.0], [84.0, 55.0], [116.0, 52.0], [100.0, 61.5]];
        let (lash, white) = (l.lower_lash(Side::Left, &pos), l.white(Side::Left, &pos));
        assert_eq!(lash.keys[3].offsets, white.keys[3].offsets);
        assert!(lash.keys[3].offsets[1][1] > -l.lift(84.0) + 0.5, "the corner lifts less than the middle");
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
        let l = Lids { eye: Bounds::new(90.0, crease - eye_h, 110.0, crease), crease };
        let shut = &l.upper_lash(Side::Left, &pos, lash, |_| lash.y1).keys[0].offsets;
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

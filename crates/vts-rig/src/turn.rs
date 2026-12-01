//! Head turn and nod parallax (`docs/design/rig.md` 3.5): the face plate
//! slides, features in front of it lead it by their depth, the bangs ride
//! it, the back hair follows a little. Every `*_turn` warp carries one 2D
//! morph on `AngleX × AngleY` whose keys are these fields at the extremes.
//!
//! Ported from Iki's `packages/editor/src/auto-rig/profile.ts` (`TURN`,
//! `NOD`) and the turn fields of `fields.ts` / `head.ts`, reduced to the
//! closed forms of rig.md 3.5.

use vts_layers::Side;
use vts_model::{Morph, MorphKey, param};

use crate::geom::{Bounds, rotation_offset, smoothstep};
use crate::measure::{Measure, si};
use crate::motions::axis;
use crate::profile::{
    BROW, Depth, EYE, EYE_FAR_SCALE, EYE_NEAR_SCALE, FACE_CHIN_LEAD, FACE_DOWN_CHIN, FACE_DOWN_TOP, FACE_SLIDE,
    FACE_UP, HAIR_BACK, HAIR_CAP_DOWN, HAIR_CAP_MIN, HAIR_CAP_UP, HAIR_EDGE_MIN, HAIR_FRONT_DOWN, HAIR_FRONT_EDGE_DROP,
    HAIR_FRONT_SLIDE, HAIR_FRONT_UP, HEAD_STOPS, MOUTH, NOSE, NOSE_SWING_DEG,
};

/// Which parallax a turn warp carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Family {
    Face,
    Eye(Side),
    Brow(Side),
    Nose,
    Mouth,
    HairFront,
    HairBack,
}

/// The bangs' turn falls off past the eyes; their cap eases its nod.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Bangs {
    inner: f32,
    outer: f32,
    top: f32,
    /// The edge transition has too little room: slide everywhere alike.
    flat_edge: bool,
    /// The cap has too little room: no easing.
    flat_cap: bool,
}

/// The turn and nod fields of one head.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Turn {
    axis_x: f32,
    hh: f32,
    mouth_y: f32,
    chin_y: f32,
    face_top: f32,
    eye_cx: [f32; 2],
    brow_cx: [f32; 2],
    nose_pivot: [f32; 2],
    bangs: Option<Bangs>,
}

impl Turn {
    pub fn new(m: &Measure, brows: [Option<Bounds>; 2]) -> Self {
        let inner = (m.eye[0].x1 - m.axis_x).max(m.axis_x - m.eye[1].x0);
        let bangs = m.hair_front.map(|h| {
            let outer = h.w() / 2.0;
            Bangs {
                inner,
                outer,
                top: h.y0,
                flat_edge: outer - inner < HAIR_EDGE_MIN * m.hh,
                flat_cap: m.face_top - h.y0 < HAIR_CAP_MIN * m.hh,
            }
        });
        Self {
            axis_x: m.axis_x,
            hh: m.hh,
            mouth_y: m.mouth.cy(),
            chin_y: m.chin_y,
            face_top: m.face_top,
            eye_cx: [m.eye[0].cx(), m.eye[1].cx()],
            brow_cx: [0, 1].map(|i| brows[i].map_or(m.eye[i].cx(), |b| b.cx())),
            nose_pivot: m.nose.map_or([m.axis_x, m.eye_y], |n| [n.cx(), n.y0]),
            bangs,
        }
    }

    /// Whether family `fam`'s turn moves every point of a row alike. The
    /// bangs' turn falls off across their edge band (unless it is too narrow
    /// for it), an eye's narrows or widens it, a nose's swings it.
    pub fn even_turn(&self, fam: Family) -> bool {
        match fam {
            Family::HairFront => self.bangs.is_none_or(|b| b.flat_edge),
            Family::Eye(_) | Family::Nose => false,
            Family::Face | Family::Brow(_) | Family::Mouth | Family::HairBack => true,
        }
    }

    /// Whether a feature centred at `cx` is on the side the head turns
    /// toward (`a` the turn, `−1..1`).
    fn far(&self, cx: f32, a: f32) -> bool {
        a.signum() * (cx - self.axis_x) > 0.0
    }

    /// `turn(p, a) + nod(p, b)` for control point `p` of a warp of family
    /// `fam`, with `a = AngleX / 30` and `b = AngleY / 30` each `−1, 0, 1`.
    pub fn offset(&self, fam: Family, p: [f32; 2], a: f32, b: f32) -> [f32; 2] {
        let [x, y] = p;
        let depth = |d: Depth, cx: f32| Depth { far: if self.far(cx, a) { d.far } else { d.near }, ..d };
        // (T, U, D) for this family at p, and any extra offset of the turn.
        let (t, up, down, extra) = match fam {
            Family::Face => {
                // The jaw (mouth row to chin) leads; a chin measured above the
                // mouth (a degenerate face) has no jaw, rather than a reversed
                // ramp that would make the forehead lead.
                let jaw = if self.chin_y > self.mouth_y { smoothstep(self.mouth_y, self.chin_y, y) } else { 0.0 };
                let t = FACE_SLIDE + FACE_CHIN_LEAD * jaw;
                let k = ((y - self.face_top) / (self.chin_y - self.face_top).max(1e-3)).clamp(0.0, 1.0);
                (t, FACE_UP, FACE_DOWN_TOP + (FACE_DOWN_CHIN - FACE_DOWN_TOP) * k, [0.0, 0.0])
            }
            Family::Eye(side) => {
                let cx = self.eye_cx[si(side)];
                let d = depth(EYE, cx);
                let k = if self.far(cx, a) { EYE_FAR_SCALE } else { EYE_NEAR_SCALE };
                (d.far, d.up, d.down, [a.abs() * (k - 1.0) * (x - cx), 0.0])
            }
            Family::Brow(side) => {
                let d = depth(BROW, self.brow_cx[si(side)]);
                (d.far, d.up, d.down, [0.0, 0.0])
            }
            Family::Nose => (NOSE.far, NOSE.up, NOSE.down, rotation_offset(p, self.nose_pivot, -NOSE_SWING_DEG * a)),
            Family::Mouth => (MOUTH.far, MOUTH.up, MOUTH.down, [0.0, 0.0]),
            Family::HairFront => {
                let (t, c) = match self.bangs {
                    Some(h) => {
                        let t = if h.flat_edge {
                            HAIR_FRONT_SLIDE
                        } else {
                            HAIR_FRONT_SLIDE
                                - HAIR_FRONT_EDGE_DROP * smoothstep(h.inner, h.outer, (x - self.axis_x).abs())
                        };
                        (t, if h.flat_cap { 0.0 } else { smoothstep(self.face_top, h.top, y) })
                    }
                    None => (HAIR_FRONT_SLIDE, 0.0),
                };
                (t, HAIR_FRONT_UP + HAIR_CAP_UP * c, HAIR_FRONT_DOWN + HAIR_CAP_DOWN * c, [0.0, 0.0])
            }
            Family::HairBack => (HAIR_BACK.far, HAIR_BACK.up, HAIR_BACK.down, [0.0, 0.0]),
        };
        let nod = if b > 0.0 {
            up
        } else if b < 0.0 {
            down
        } else {
            0.0
        };
        let (extra, t) = if a == 0.0 { ([0.0, 0.0], 0.0) } else { (extra, t) };
        [a * t * self.hh + extra[0], nod * b.abs() * self.hh + extra[1]]
    }

    /// The warp's turn × nod morph over its control points.
    pub fn morph(&self, fam: Family, points: &[[f32; 2]]) -> Morph {
        let mut keys = Vec::with_capacity(9);
        for &ay in &HEAD_STOPS {
            for &ax in &HEAD_STOPS {
                if ax == 0.0 && ay == 0.0 {
                    keys.push(MorphKey::default());
                    continue;
                }
                let (a, b) = (ax / 30.0, ay / 30.0);
                keys.push(MorphKey {
                    offsets: points.iter().map(|&p| self.offset(fam, p, a, b)).collect(),
                    opacity: None,
                });
            }
        }
        Morph { axes: vec![axis(param::ANGLE_X, &HEAD_STOPS), axis(param::ANGLE_Y, &HEAD_STOPS)], keys }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turn(mouth_y: f32, chin_y: f32) -> Turn {
        Turn {
            axis_x: 100.0,
            hh: 100.0,
            mouth_y,
            chin_y,
            face_top: 0.0,
            eye_cx: [130.0, 70.0],
            brow_cx: [130.0, 70.0],
            nose_pivot: [100.0, 60.0],
            bangs: None,
        }
    }

    #[test]
    fn the_jaw_leads_the_plate_and_a_chin_above_the_mouth_has_no_jaw() {
        let t = turn(150.0, 200.0);
        let forehead = t.offset(Family::Face, [100.0, 20.0], 1.0, 0.0)[0];
        let chin = t.offset(Family::Face, [100.0, 200.0], 1.0, 0.0)[0];
        assert!((forehead - FACE_SLIDE * 100.0).abs() < 1e-3 && (chin - 22.0).abs() < 1e-3, "{forehead} {chin}");
        let t = turn(200.0, 150.0);
        for y in [20.0, 150.0, 175.0, 260.0] {
            let dx = t.offset(Family::Face, [100.0, y], 1.0, 0.0)[0];
            assert!((dx - FACE_SLIDE * 100.0).abs() < 1e-3, "y {y}: {dx}");
        }
    }
}

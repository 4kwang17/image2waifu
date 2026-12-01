//! Body and breath (`docs/design/rig.md` 3.7). Each body motion is stated
//! once in the profile (`BODY_MOTIONS`): a slide, a lean about the canvas
//! bottom, a twist of the torso on a cylinder and a widening of the chest,
//! each weighted by the row weight `w` (1 at and above the shoulders, 0 at
//! the body's bottom, so a waist cut by the frame stays put). `body_warp`
//! takes the whole field; `upper_body`, which carries the head, takes the
//! motion of the neck (the axis on the shoulders' row), so the head rides
//! the body's top. A body cut by a side of the frame is held there: its
//! motion in from that side fades out toward it. The neck's top also follows
//! a share of the chin's turn and nod.
//!
//! `body_warp`'s lattice lies on a grid through the axis and the canvas
//! bottom, so the field the engine evaluates is known before its rect
//! (`Torso::field`): the frame pin (`pin.rs`) rests hair on exactly it.
//!
//! Ported from Iki's `packages/editor/src/auto-rig/body.ts` (the body warp's
//! weight bands and follow motions) and `profile.ts` (`BODY`), simplified to
//! one weight-1 band above the shoulders; the twist, the side hold and the
//! neck follow are this design's own.

use vts_model::{Morph, MorphKey, RotationKey, RotationMorph, param};

use crate::geom::{Grid, bracket, rotation_offset, smoothstep};
use crate::measure::Measure;
use crate::motions::axis;
use crate::profile::{
    BODY_GRID, BODY_MOTIONS, BODY_RAMP, BodyMotion, BodyPose, FRAME_SIDE_BAND, HEAD_STOPS, MAX_HEAD_CELLS, NECK_FOLLOW,
    TORSO_DEPTH,
};
use crate::turn::{Family, Turn, surface_depth};

/// The pivot body rolls turn about: the face's axis at the canvas bottom.
pub(crate) fn body_pivot(m: &Measure) -> [f32; 2] {
    [m.axis_x, m.height]
}

/// The motions that exist for this layer set.
pub(crate) fn motions(has_body: bool) -> impl Iterator<Item = &'static BodyMotion> {
    BODY_MOTIONS.iter().filter(move |b| has_body || b.without_body)
}

/// The body as `body_warp` moves it.
#[derive(Debug, Clone)]
pub(crate) struct Torso<'a> {
    m: &'a Measure,
    turn: &'a Turn,
    grid: Grid,
    /// The weight eases from 1 at `top` (the shoulders' row, or higher
    /// when that lies too near the bottom) to 0 at `end`: the grid row at or
    /// above the body's bottom (a vertex on a cut bottom then lies on that
    /// row and does not blend a moving row above it).
    top: f32,
    end: f32,
    /// The cylinder's half-width and depth.
    half: f32,
    depth: f32,
    /// The body (or an arm) reaches the canvas's left or right edge.
    cut: [bool; 2],
}

impl<'a> Torso<'a> {
    /// `cut`: whether the body's layers reach the canvas's left and right
    /// edges.
    pub fn new(m: &'a Measure, turn: &'a Turn, cut: [bool; 2]) -> Self {
        let cell = (m.hh / BODY_GRID).max(2.0 * m.width.max(m.height) / f32::from(MAX_HEAD_CELLS)).max(1.0);
        let grid = Grid { origin: body_pivot(m), cell };
        let bottom = m.body.map_or(m.height, |b| b.y1);
        let end = m.height - ((m.height - bottom) / cell - 1e-3).max(0.0).ceil() * cell;
        // A shoulders' row measured within a cell or two of the bottom (a
        // crop showing only their top) would take the whole motion up in
        // one lattice cell and fold it: the ramp spans `BODY_RAMP` at least.
        let top = m.shoulder_y.min(end - (BODY_RAMP * m.hh).max(2.0 * cell));
        let half = (m.torso_half_w).max(m.face_w / 2.0);
        Self { m, turn, grid, top, end, half, depth: TORSO_DEPTH * half, cut }
    }

    pub fn grid(&self) -> Grid {
        self.grid
    }

    /// A point's share of the upper body's motion: 1 at or above the
    /// shoulders (`top`), easing to 0 at `end` and below.
    pub fn weight(&self, y: f32) -> f32 {
        if y >= self.end {
            return 0.0;
        }
        if y <= self.top {
            return 1.0;
        }
        1.0 - smoothstep(self.top, self.end, y)
    }

    /// How much of a motion `dx` across a point at `x` keeps near a cut side
    /// of the frame: of a motion in from that side, none from one grid cell
    /// in from the edge (so a vertex on the edge, between two control
    /// points, blends two held ones), all from `FRAME_SIDE_BAND` hh in, or
    /// two cells past the held one where the grid is coarser than that (a
    /// small head on a big canvas: a band inside the held cell turned the
    /// step over, freezing the whole torso while the head moved on). A
    /// motion out past the edge shows no gap and is kept (held both ways, a
    /// lean toward the edge squeezed the cells beside it to 0.11 of their
    /// area on silver).
    fn free(&self, x: f32, dx: f32) -> f32 {
        let pad = self.grid.cell;
        let band = (FRAME_SIDE_BAND * self.m.hh).max(pad + 2.0 * self.grid.cell);
        let left = if self.cut[0] && dx > 0.0 { smoothstep(band, pad, x) } else { 0.0 };
        let right = if self.cut[1] && dx < 0.0 { smoothstep(self.m.width - band, self.m.width - pad, x) } else { 0.0 };
        1.0 - left.max(right)
    }

    /// The twist's motion across at `x` for `deg`: the cylinder turned and
    /// projected, as the head's surface is (3.5).
    fn twist(&self, x: f32, deg: f32) -> f32 {
        if deg == 0.0 {
            return 0.0;
        }
        let rel = x - self.m.axis_x;
        let (sin, cos) = deg.to_radians().sin_cos();
        let r = (rel / self.half).abs();
        let rel = if r > crate::profile::SURFACE_EDGE { rel * crate::profile::SURFACE_EDGE / r } else { rel };
        rel * (cos - 1.0) + self.depth * surface_depth((rel / self.half).abs()) * sin
    }

    /// The analytic offset of body pose `b` at control point `p`.
    pub fn offset(&self, b: &BodyPose, p: [f32; 2]) -> [f32; 2] {
        if *b == BodyPose::default() {
            return [0.0, 0.0];
        }
        let w = self.weight(p[1]);
        if w == 0.0 {
            return [0.0, 0.0];
        }
        let hh = self.m.hh;
        let roll = rotation_offset(p, body_pivot(self.m), b.roll * w);
        let dx = w * (b.offset[0] * hh + b.widen * (p[0] - self.m.axis_x) + self.twist(p[0], b.twist)) + roll[0];
        let dy = w * b.offset[1] * hh + roll[1];
        [dx * self.free(p[0], dx), dy]
    }

    /// The neck's follow of the head's turn and nod at `AngleX = 30·a`,
    /// `AngleY = 30·b`: a share of the chin's motion, from the chin down to
    /// none at the shoulders.
    pub fn neck(&self, p: [f32; 2], a: f32, b: f32) -> [f32; 2] {
        let m = self.m;
        if m.chin_y >= m.shoulder_y || (a == 0.0 && b == 0.0) {
            return [0.0, 0.0];
        }
        let share = NECK_FOLLOW * smoothstep(m.shoulder_y, m.chin_y, p[1]);
        let chin = self.turn.offset(Family::Face, [m.axis_x, m.chin_y], a, b);
        let dx = share * chin[0];
        [dx * self.free(p[0], dx), share * chin[1]]
    }

    /// Where `body_warp` moves `p` at a pose (`value` of each parameter),
    /// as the engine evaluates it: each morph's keys blended at the value
    /// (between keys a rotation's chord, not its arc: the pin asks about
    /// `BodyAngleZ` ±5, between this warp's keys), and the result blended
    /// bilinearly from the corners of `p`'s grid cell.
    pub fn field(&self, p: [f32; 2], has_body: bool, value: impl Fn(&str) -> f32) -> [f32; 2] {
        let (ax, ay) = (bracket(&HEAD_STOPS, value(param::ANGLE_X)), bracket(&HEAD_STOPS, value(param::ANGLE_Y)));
        self.grid.bilinear(p, |q| {
            let mut o = [0.0f32; 2];
            let mut add = |d: [f32; 2], w: f32| o = [o[0] + w * d[0], o[1] + w * d[1]];
            if has_body {
                for (y, wy) in ay {
                    for (x, wx) in ax {
                        if wx * wy != 0.0 {
                            add(self.neck(q, x / 30.0, y / 30.0), wx * wy);
                        }
                    }
                }
            }
            for motion in motions(has_body) {
                for (v, w) in bracket(motion.stops, value(motion.param)) {
                    if w != 0.0 {
                        add(self.offset(&(motion.at)(v), q), w);
                    }
                }
            }
            o
        })
    }

    /// The `body_warp` morphs over its control points: one per motion, and
    /// the neck's follow of the head on `AngleX × AngleY` (last).
    pub fn morphs(&self, points: &[[f32; 2]]) -> Vec<Morph> {
        let mut out: Vec<Morph> = motions(true)
            .map(|b| Morph {
                axes: vec![axis(b.param, b.stops)],
                keys: b
                    .stops
                    .iter()
                    .map(|&v| {
                        let pose = (b.at)(v);
                        if pose == BodyPose::default() {
                            return MorphKey::default();
                        }
                        MorphKey { offsets: points.iter().map(|&p| self.offset(&pose, p)).collect(), opacity: None }
                    })
                    .collect(),
            })
            .collect();
        let mut keys = Vec::with_capacity(9);
        for &ay in &HEAD_STOPS {
            for &ax in &HEAD_STOPS {
                let offsets: Vec<[f32; 2]> = points.iter().map(|&p| self.neck(p, ax / 30.0, ay / 30.0)).collect();
                keys.push(if offsets.iter().all(|o| *o == [0.0, 0.0]) {
                    MorphKey::default()
                } else {
                    MorphKey { offsets, opacity: None }
                });
            }
        }
        if keys.iter().any(|k| !k.offsets.is_empty()) {
            out.push(Morph { axes: vec![axis(param::ANGLE_X, &HEAD_STOPS), axis(param::ANGLE_Y, &HEAD_STOPS)], keys });
        }
        out
    }

    /// `upper_body`'s key for body pose `b`: the neck's motion (the axis on
    /// the shoulders' row, at or below `top`, where `w = 1`) at the head's share, as a rigid
    /// slide and roll about the canvas bottom.
    pub fn upper_key(&self, b: &BodyPose, share: f32) -> RotationKey {
        let hh = self.m.hh;
        let twist = self.twist(self.m.axis_x, b.twist);
        RotationKey {
            angle: b.roll * share,
            offset: [(b.offset[0] * hh + twist) * share, b.offset[1] * hh * share],
            scale: 1.0,
        }
    }
}

/// The `upper_body` rotation's morphs: the body's motions at the neck, at
/// the head's share. Without a body only the breath lifts it (a torso of the
/// face's width).
pub(crate) fn upper_body_morphs(torso: &Torso<'_>, has_body: bool) -> Vec<RotationMorph> {
    motions(has_body)
        .map(|b| RotationMorph {
            axes: vec![axis(b.param, b.stops)],
            keys: b.stops.iter().map(|&v| torso.upper_key(&(b.at)(v), b.head_share)).collect(),
        })
        .collect()
}

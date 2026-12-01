//! Hair cut by the frame (`docs/design/rig.md` 3.5, "Hair cut by the
//! frame"; this design's own). A bust crop often cuts long hair at the
//! canvas bottom. Hung from the head, that cut edge would swing up on a roll
//! (or rise on a nod or a breath) and open a gap at the bottom of the
//! picture. So a hair layer whose crop reaches the canvas bottom gets part
//! morphs that blend it, from the chin down to the cut, from the head's
//! motion to the body's (`body_warp`'s weighted motion, pinned at the bottom):
//! hair resting on the shoulders moves with them.
//!
//! The morphs run before the part's warp, so each key is the offset that the
//! head chain (turn warp, head roll, upper body) maps onto the body's motion,
//! found by inverting that chain at the key.

use vts_model::{Morph, MorphKey, param};

use crate::body::{body_pivot, weight};
use crate::geom::{rotate_about, rotation_offset};
use crate::measure::Measure;
use crate::motions::{axis, morph_1d};
use crate::profile::{BODY_MOTIONS, HEAD_STOPS, head_roll};
use crate::turn::{Family, Turn};

/// The head chain of one hair part and the body it should rest on.
pub(crate) struct Pin<'a> {
    pub m: &'a Measure,
    pub turn: &'a Turn,
    pub family: Family,
    pub has_body: bool,
}

/// A pose of at most two head or body parameters, every other at rest.
#[derive(Debug, Clone, Copy, Default)]
struct Pose {
    values: [(&'static str, f32); 2],
}

impl Pose {
    fn of(pairs: &[(&'static str, f32)]) -> Self {
        let mut values = [("", 0.0); 2];
        values[..pairs.len()].copy_from_slice(pairs);
        Self { values }
    }

    fn get(&self, id: &str) -> f32 {
        self.values.iter().find(|(p, _)| *p == id).map_or(0.0, |(_, v)| *v)
    }
}

impl Pin<'_> {
    fn motions(&self) -> impl Iterator<Item = &'static crate::profile::BodyMotion> + '_ {
        BODY_MOTIONS.iter().filter(|b| self.has_body || b.without_body)
    }

    /// `upper_body`'s angle and offset at `pose`.
    fn upper(&self, pose: &Pose) -> (f32, [f32; 2]) {
        let (mut angle, mut offset) = (0.0, [0.0f32; 2]);
        for b in self.motions() {
            let r = (b.at)(pose.get(b.param));
            angle += r.angle * b.head_share;
            offset[0] += r.offset[0] * self.m.hh * b.head_share;
            offset[1] += r.offset[1] * self.m.hh * b.head_share;
        }
        (angle, offset)
    }

    /// Where the body (`body_warp`, by its row weight) takes `p` at `pose`;
    /// without a body nothing below moves, so `p` stays.
    fn body(&self, p: [f32; 2], pose: &Pose) -> [f32; 2] {
        if !self.has_body {
            return p;
        }
        let w = weight(self.m, p[1]);
        let mut q = p;
        for b in self.motions() {
            let r = (b.at)(pose.get(b.param));
            let turn = rotation_offset(p, body_pivot(self.m), r.angle * w);
            q[0] += w * r.offset[0] * self.m.hh + turn[0];
            q[1] += w * r.offset[1] * self.m.hh + turn[1];
        }
        q
    }

    /// The point the head chain maps onto `q` at `pose`.
    fn unhead(&self, q: [f32; 2], pose: &Pose) -> [f32; 2] {
        let m = self.m;
        let (angle, offset) = self.upper(pose);
        let pivot = body_pivot(m);
        // upper_body: q = pivot + offset + R(angle)(r - pivot).
        let r = rotate_about([q[0] - offset[0], q[1] - offset[1]], pivot, -angle);
        // head: about the chin.
        let s = rotate_about(r, [m.axis_x, m.chin_y], -pose.get(param::ANGLE_Z) / 30.0 * head_roll(self.has_body));
        // The turn warp: p + field(p) = s, by fixed-point iteration (the
        // field's gradient is small).
        let (a, b) = (pose.get(param::ANGLE_X) / 30.0, pose.get(param::ANGLE_Y) / 30.0);
        let mut p = s;
        for _ in 0..4 {
            let f = self.turn.offset(self.family, p, a, b);
            p = [s[0] - f[0], s[1] - f[1]];
        }
        p
    }

    /// The pin offset of rest point `p` at `pose`, blended by `share`.
    fn offset(&self, p: [f32; 2], pose: &Pose, share: f32) -> [f32; 2] {
        if share == 0.0 {
            return [0.0, 0.0];
        }
        let target = self.unhead(self.body(p, pose), pose);
        [share * (target[0] - p[0]), share * (target[1] - p[1])]
    }

    /// The pin morphs over `pos`: `share(y)` for every motion but the roll,
    /// `roll_share(y)` for the roll.
    pub fn morphs(&self, pos: &[[f32; 2]], share: impl Fn(f32) -> f32, roll_share: impl Fn(f32) -> f32) -> Vec<Morph> {
        let mut out = Vec::new();
        // Turn x nod: one 2D morph, keyed like the turn warps.
        let mut keys = Vec::with_capacity(9);
        for &ay in &HEAD_STOPS {
            for &ax in &HEAD_STOPS {
                let pose = Pose::of(&[(param::ANGLE_X, ax), (param::ANGLE_Y, ay)]);
                keys.push(if ax == 0.0 && ay == 0.0 {
                    MorphKey::default()
                } else {
                    MorphKey {
                        offsets: pos.iter().map(|&p| self.offset(p, &pose, share(p[1]))).collect(),
                        opacity: None,
                    }
                });
            }
        }
        out.push(Morph { axes: vec![axis(param::ANGLE_X, &HEAD_STOPS), axis(param::ANGLE_Y, &HEAD_STOPS)], keys });
        out.push(morph_1d(param::ANGLE_Z, &HEAD_STOPS, pos, |v, p| {
            if v == 0.0 { [0.0, 0.0] } else { self.offset(p, &Pose::of(&[(param::ANGLE_Z, v)]), roll_share(p[1])) }
        }));
        for b in self.motions().filter(|b| b.param != param::ANGLE_X && b.param != param::ANGLE_Z) {
            out.push(morph_1d(b.param, b.stops, pos, |v, p| {
                if v == 0.0 { [0.0, 0.0] } else { self.offset(p, &Pose::of(&[(b.param, v)]), share(p[1])) }
            }));
        }
        out
    }
}

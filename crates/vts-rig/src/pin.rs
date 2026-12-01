//! Hair cut by the frame (`docs/design/rig.md` 3.5, "Hair cut by the
//! frame"; this design's own). A bust crop often cuts long hair at the
//! canvas bottom. Hung from the head, that cut edge would swing up on a roll
//! (or rise on a nod or a breath) and open a gap at the bottom of the
//! picture. So a hair layer whose crop reaches the canvas bottom gets part
//! morphs that blend it, from the chin down to the cut, from its own motion
//! (its hang under a roll, its sway) to the body's (`body_warp`'s weighted
//! motion, pinned at the bottom): hair resting on the shoulders moves with
//! them. A layer cut by a side of the frame is held on that side.
//!
//! The morphs run before the part's warp, so each key is the offset that the
//! head chain (turn warp, head roll, upper body) maps onto the wanted place,
//! found by inverting that chain at the key. Morph offsets add, but the chain
//! is not linear (a roll turns every offset that runs before it), so besides
//! one morph per parameter there is one 2D morph per pair of parameters that
//! interact, holding what the pair's combined pose needs beyond the sum of
//! the two single keys.

use vts_model::{Morph, MorphKey, param};

use crate::body::{body_pivot, weight};
use crate::geom::{rotate_about, rotation_offset};
use crate::measure::Measure;
use crate::motions::axis;
use crate::profile::{
    BODY_MOTIONS, HEAD_STOPS, PIN_BODY_ROLL_STOPS, PIN_PAIR_MIN, PIN_ROLL_STOPS, ROLL_DEG, head_roll,
};
use crate::turn::{Family, Turn};

/// The turn warp is inverted by fixed-point iteration until a step moves
/// less than this many pixels, ...
const UNHEAD_STEP: f32 = 1e-3;
/// ... or after this many steps (the turn fields' gradients stay below
/// about 0.7, so 64 steps shrink any error by 1e-10).
const UNHEAD_MAX_STEPS: usize = 64;

/// The head chain of one hair part and the body it should rest on.
pub(crate) struct Pin<'a> {
    pub m: &'a Measure,
    pub turn: &'a Turn,
    pub family: Family,
    pub has_body: bool,
}

/// What the pinned part does by itself, which the pin blends from: its hang
/// under a roll (each vertex turned back by `hang(y)` of the head's world
/// roll about `hang_pivot`, as 3.5's hang morph does) and its sway (a morph
/// of its own on `sway`, whose offsets are linear in its value; `sway_at_one`
/// per vertex at +1, empty for none).
pub(crate) struct Own<'a> {
    pub hang_pivot: [f32; 2],
    pub hang: &'a dyn Fn(f32) -> f32,
    pub sway: &'static str,
    pub sway_at_one: Vec<[f32; 2]>,
}

impl Own<'_> {
    fn sway(&self, i: usize, pose: &Pose) -> [f32; 2] {
        let v = pose.get(self.sway);
        self.sway_at_one.get(i).map_or([0.0, 0.0], |o| [v * o[0], v * o[1]])
    }
}

/// A pose of at most two parameters, every other at rest.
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

/// One parameter the pin answers, with the stops its pair morphs use.
#[derive(Debug, Clone, Copy)]
struct Channel {
    param: &'static str,
    pair_stops: &'static [f32],
    /// Whether the pin has a morph of this parameter alone (the sway has
    /// its own morph instead).
    single: bool,
    /// Whether its pair morphs with the other such channels keep the side
    /// hold (see `Pin::morphs`).
    held: bool,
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
        // The turn warp, as the engine evaluates it (its lattice lies on
        // the family's grid): p + field(p) = s, by fixed-point iteration
        // (the field's gradient is below 1), until it settles.
        let (a, b) = (pose.get(param::ANGLE_X) / 30.0, pose.get(param::ANGLE_Y) / 30.0);
        let mut p = s;
        for _ in 0..UNHEAD_MAX_STEPS {
            let f = self.turn.field(self.family, p, a, b);
            let next = [s[0] - f[0], s[1] - f[1]];
            let step = (next[0] - p[0]).abs().max((next[1] - p[1]).abs());
            p = next;
            if step < UNHEAD_STEP {
                break;
            }
        }
        p
    }

    /// Where the head chain takes `p` at `pose` (the inverse of `unhead`).
    fn head(&self, p: [f32; 2], pose: &Pose) -> [f32; 2] {
        let m = self.m;
        let (a, b) = (pose.get(param::ANGLE_X) / 30.0, pose.get(param::ANGLE_Y) / 30.0);
        let f = self.turn.field(self.family, p, a, b);
        let s = rotate_about(
            [p[0] + f[0], p[1] + f[1]],
            [m.axis_x, m.chin_y],
            pose.get(param::ANGLE_Z) / 30.0 * head_roll(self.has_body),
        );
        let (angle, offset) = self.upper(pose);
        let q = rotate_about(s, body_pivot(m), angle);
        [q[0] + offset[0], q[1] + offset[1]]
    }

    /// The pin offset of vertex `i`, at rest point `p`, at `pose`. The part
    /// alone would go to `own` = `p` + its hang + its sway; the pin blends
    /// that by `share` toward the body's motion of `p` plus the sway (kept
    /// level in the world, so a swaying cut edge slides along the frame),
    /// then holds it by `side` from moving in from a side of the frame:
    /// `side < 0` holds it from moving right of its rest `x` (the left
    /// edge), `side > 0` from moving left of it (the right edge), by
    /// `|side|`. Moving out past the edge shows no gap, so it is left free:
    /// held both ways, a turn's or a roll's large motion near the edge would
    /// fold the band where the hold eases off. The sway has a morph of its
    /// own, so the offset leaves it out.
    fn offset(&self, own: &Own<'_>, i: usize, p: [f32; 2], pose: &Pose, share: f32, side: f32) -> [f32; 2] {
        let sway = own.sway(i, pose);
        let roll = -pose.get(param::ANGLE_Z) / 30.0 * ROLL_DEG * (own.hang)(p[1]);
        let hang = rotation_offset(p, own.hang_pivot, roll);
        let mut q = [p[0] + hang[0] + sway[0], p[1] + hang[1] + sway[1]];
        if share != 0.0 {
            let body = self.body(p, pose);
            let target = self.unhead([body[0] + sway[0], body[1] + sway[1]], pose);
            q = [q[0] + share * (target[0] - q[0]), q[1] + share * (target[1] - q[1])];
        }
        if side != 0.0 {
            let world = self.head(q, pose);
            let inward = if side < 0.0 { world[0] > p[0] } else { world[0] < p[0] };
            if inward {
                q = self.unhead([world[0] + side.abs() * (p[0] - world[0]), world[1]], pose);
            }
        }
        [q[0] - p[0] - sway[0], q[1] - p[1] - sway[1]]
    }

    /// The parameters the pin answers: the head angles, the body motions
    /// that exist, and the part's sway.
    fn channels(&self, own: &Own<'_>) -> Vec<Channel> {
        let channel = |param, pair_stops| Channel {
            param,
            pair_stops,
            single: true,
            held: param == param::ANGLE_Y || param == param::ANGLE_Z || param == param::BODY_ANGLE_Z,
        };
        let mut out = vec![
            channel(param::ANGLE_X, &HEAD_STOPS[..]),
            channel(param::ANGLE_Y, &HEAD_STOPS[..]),
            channel(param::ANGLE_Z, &HEAD_STOPS[..]),
        ];
        for b in self.motions().filter(|b| b.param != param::ANGLE_X && b.param != param::ANGLE_Z) {
            out.push(channel(b.param, b.stops));
        }
        if !own.sway_at_one.is_empty() {
            out.push(Channel { param: own.sway, pair_stops: &[-1.0, 0.0, 1.0], single: false, held: false });
        }
        out
    }

    /// The pin morphs over `pos`: `share(y)` toward the body and `side(x)`
    /// (signed as in `offset`) holding the points at a side of the frame.
    /// One morph per head and body parameter (the turn and the nod
    /// together, keyed like the turn warps; the rolls on finer stops, since a
    /// rotation's offsets are not linear in its angle), then one 2D morph per
    /// pair of parameters whose combined pose needs more than the sum of
    /// their single keys by at least `PIN_PAIR_MIN` somewhere.
    ///
    /// The side hold moves a point back only when it moves inward, which
    /// does not add across keys: pair morphs that all kept it set the
    /// corners of their own pair right but went wrong where three or more
    /// motions meet (on the silver set the left edge came 26 px in at random
    /// full-range poses). Pair morphs that all left it out kept every pair
    /// but the two rolls' (10 px) and the nod with the head roll (2.6 px).
    /// So, as measured, the pairs among the nod and the two rolls (`AngleY`,
    /// `AngleZ`, `BodyAngleZ`) keep the hold and the others leave it out:
    /// every pair then stays within 0.6 px and random full-range poses within
    /// 1.4 px. (Keeping it for the turn too broke the full-range poses
    /// again: the turn alone carries the edge straight in or out.)
    pub fn morphs(
        &self,
        pos: &[[f32; 2]],
        own: &Own<'_>,
        share: impl Fn(f32) -> f32,
        side: impl Fn(f32) -> f32,
    ) -> Vec<Morph> {
        let at = |pose: &Pose, held: bool| -> Vec<[f32; 2]> {
            pos.iter()
                .enumerate()
                .map(|(i, &p)| self.offset(own, i, p, pose, share(p[1]), if held { side(p[0]) } else { 0.0 }))
                .collect()
        };
        let key = |offsets: Vec<[f32; 2]>| {
            if offsets.iter().all(|o| *o == [0.0, 0.0]) {
                MorphKey::default()
            } else {
                MorphKey { offsets, opacity: None }
            }
        };
        let mut out = Vec::new();
        // Turn x nod: one 2D morph, keyed like the turn warps.
        let mut keys = Vec::with_capacity(9);
        for &ay in &HEAD_STOPS {
            for &ax in &HEAD_STOPS {
                keys.push(key(at(&Pose::of(&[(param::ANGLE_X, ax), (param::ANGLE_Y, ay)]), true)));
            }
        }
        out.push(Morph { axes: vec![axis(param::ANGLE_X, &HEAD_STOPS), axis(param::ANGLE_Y, &HEAD_STOPS)], keys });
        let single = |id: &'static str, stops: &[f32]| Morph {
            axes: vec![axis(id, stops)],
            keys: stops.iter().map(|&v| key(at(&Pose::of(&[(id, v)]), true))).collect(),
        };
        out.push(single(param::ANGLE_Z, &PIN_ROLL_STOPS));
        for b in self.motions().filter(|b| b.param != param::ANGLE_X && b.param != param::ANGLE_Z) {
            let stops = if b.param == param::BODY_ANGLE_Z { &PIN_BODY_ROLL_STOPS[..] } else { b.stops };
            out.push(single(b.param, stops));
        }

        // Pairs: what the combined pose needs beyond the two single keys.
        let channels = self.channels(own);
        let alone = |c: &Channel, v: f32, held: bool| {
            if c.single && v != 0.0 { at(&Pose::of(&[(c.param, v)]), held) } else { vec![[0.0, 0.0]; pos.len()] }
        };
        for (n, a) in channels.iter().enumerate() {
            for b in &channels[n + 1..] {
                if a.param == param::ANGLE_X && b.param == param::ANGLE_Y {
                    continue; // already one 2D morph
                }
                let roll = |p: &str| p == param::ANGLE_Z || p == param::BODY_ANGLE_Z;
                if a.param == param::ANGLE_X && !roll(b.param) && !self.turn.even_turn(self.family) {
                    // Where the turn varies across a row (the bangs' edge
                    // band), its pairs change sharply from column to column,
                    // and with the slides and the sway stacked as well they
                    // folded a narrow lock there at a corner of the parameter
                    // box; with the rolls alone they do not.
                    continue;
                }
                let held = a.held && b.held;
                let mut keys = Vec::with_capacity(a.pair_stops.len() * b.pair_stops.len());
                let mut largest = 0.0f32;
                for &vb in b.pair_stops {
                    let lone_b = alone(b, vb, held);
                    for &va in a.pair_stops {
                        if va == 0.0 || vb == 0.0 {
                            keys.push(MorphKey::default());
                            continue;
                        }
                        let both = at(&Pose::of(&[(a.param, va), (b.param, vb)]), held);
                        let lone_a = alone(a, va, held);
                        let extra: Vec<[f32; 2]> = (0..pos.len())
                            .map(|i| {
                                let o = [0, 1].map(|k| both[i][k] - lone_a[i][k] - lone_b[i][k]);
                                largest = largest.max(o[0].abs()).max(o[1].abs());
                                o
                            })
                            .collect();
                        keys.push(key(extra));
                    }
                }
                if largest >= PIN_PAIR_MIN {
                    out.push(Morph { axes: vec![axis(a.param, a.pair_stops), axis(b.param, b.pair_stops)], keys });
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use vts_layers::Role;

    use super::*;
    use crate::measure::Layers;
    use crate::tests::{full_set, layer, rect};

    #[test]
    fn unhead_inverts_the_steepest_bangs_field() {
        // Bangs whose edge drop has just enough room (outer − inner a hair
        // over 0.2 hh): the turn field's gradient across the band peaks
        // near 0.63, where four fixed-point steps left pixels of error.
        let mut set = full_set();
        set.insert(Role::HairFront, layer(|i| rect(i, 108, 60, 292, 140, [70, 50, 40, 255]))).unwrap();
        let mut dropped = Vec::new();
        let layers = Layers::collect(&set, &mut dropped).unwrap();
        let m = Measure::new(&layers).unwrap();
        let turn = Turn::new(&m);
        let pin = Pin { m: &m, turn: &turn, family: Family::HairFront, has_body: true };
        let mut worst = 0.0f32;
        for ax in [-30.0, 30.0] {
            for ay in [-30.0, 0.0, 30.0] {
                let pose = Pose::of(&[(param::ANGLE_X, ax), (param::ANGLE_Y, ay)]);
                for x in (100..300).step_by(3) {
                    for y in [60.0, 100.0, 140.0, 300.0] {
                        let p = [x as f32, y];
                        let back = pin.unhead(pin.head(p, &pose), &pose);
                        worst = worst.max((back[0] - p[0]).abs()).max((back[1] - p[1]).abs());
                    }
                }
            }
        }
        assert!(worst < 0.01, "unhead(head(p)) misses p by {worst} px");
    }
}

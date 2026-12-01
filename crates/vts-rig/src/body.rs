//! Body and breath (`docs/design/rig.md` 3.7): each body motion is stated
//! once in the profile as the rigid motion of the body's top rows, and both
//! the `body_warp` keys (scaled by the row weight `w`) and the `upper_body`
//! keys (which carry the head) are derived from it, so the neck and the chin
//! always move together.
//!
//! Ported from Iki's `packages/editor/src/auto-rig/body.ts` (the body warp's
//! weight bands and follow motions) and `profile.ts` (`BODY`), simplified to
//! one weight-1 band above the shoulders.

use vts_model::{Morph, MorphKey, RotationKey, RotationMorph};

use crate::geom::{rotation_offset, smoothstep};
use crate::measure::Measure;
use crate::motions::axis;
use crate::profile::{BODY_MOTIONS, BodyMotion, Rigid};

/// The pivot body rolls turn about: the face's axis at the canvas bottom.
pub(crate) fn body_pivot(m: &Measure) -> [f32; 2] {
    [m.axis_x, m.height]
}

/// A point's share of the upper body's motion: 1 at or above the shoulders,
/// easing to 0 at the body's bottom (`Measure` keeps the shoulders above
/// it; were they not, the weight would still be 0 at and below the bottom).
pub(crate) fn weight(m: &Measure, y: f32) -> f32 {
    weight_to(m, y, m.body.map_or(m.height, |b| b.y1))
}

/// The weight easing to 0 at `end` instead.
fn weight_to(m: &Measure, y: f32, end: f32) -> f32 {
    if y >= end {
        return 0.0;
    }
    if y <= m.shoulder_y {
        return 1.0;
    }
    1.0 - smoothstep(m.shoulder_y, end, y)
}

/// The motions that exist for this layer set.
fn motions(has_body: bool) -> impl Iterator<Item = &'static BodyMotion> {
    BODY_MOTIONS.iter().filter(move |b| has_body || b.without_body)
}

/// The rigid motion of motion `b` at `v`, in pixels.
fn rigid(b: &BodyMotion, v: f32, hh: f32) -> Rigid {
    let r = (b.at)(v);
    Rigid { offset: [r.offset[0] * hh, r.offset[1] * hh], angle: r.angle }
}

/// The `body_warp` morphs over its control points.
/// The weight reaches 0 at the lattice row at or above the body's bottom,
/// not at the bottom itself: a vertex on a waist cut at the canvas edge lies
/// in a cell between that row and the next, and blends both, so with a
/// moving row above it the cut edge lifted (half a pixel on the sample).
pub(crate) fn body_warp_morphs(m: &Measure, points: &[[f32; 2]]) -> Vec<Morph> {
    let pivot = body_pivot(m);
    let bottom = m.body.map_or(m.height, |b| b.y1);
    let end = points.iter().map(|p| p[1]).filter(|&y| y <= bottom + 1e-3).reduce(f32::max).unwrap_or(bottom);
    motions(true)
        .map(|b| Morph {
            axes: vec![axis(b.param, b.stops)],
            keys: b
                .stops
                .iter()
                .map(|&v| {
                    let r = rigid(b, v, m.hh);
                    if r.offset == [0.0, 0.0] && r.angle == 0.0 {
                        return MorphKey::default();
                    }
                    let offsets = points
                        .iter()
                        .map(|&p| {
                            let w = weight_to(m, p[1], end);
                            let turn = rotation_offset(p, pivot, r.angle * w);
                            [w * r.offset[0] + turn[0], w * r.offset[1] + turn[1]]
                        })
                        .collect();
                    MorphKey { offsets, opacity: None }
                })
                .collect(),
        })
        .collect()
}

/// The `upper_body` rotation's morphs: the same motions, rigid, at the
/// head's share.
pub(crate) fn upper_body_morphs(m: &Measure, has_body: bool) -> Vec<RotationMorph> {
    motions(has_body)
        .map(|b| RotationMorph {
            axes: vec![axis(b.param, b.stops)],
            keys: b
                .stops
                .iter()
                .map(|&v| {
                    let r = rigid(b, v, m.hh);
                    let s = b.head_share;
                    RotationKey { angle: r.angle * s, offset: [r.offset[0] * s, r.offset[1] * s], scale: 1.0 }
                })
                .collect(),
        })
        .collect()
}

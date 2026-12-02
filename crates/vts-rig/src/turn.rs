//! Head turn and nod as a pseudo-3D projection (`docs/design/rig.md` 3.5).
//!
//! The head is an ellipsoid fitted to the face (`Measure::head`). Every
//! control point of a turn warp is lifted onto its family's surface (the
//! face; a feature a little in front of it, the nose most; glasses at the
//! nose's bridge; the bangs on a shell in front of the face), rotated by
//! the key's yaw and pitch about the head's
//! centre and projected back orthographically. The far half of the face
//! narrows and the near half widens, the far eye compresses, the outline
//! moves with the surface under it, and a nod foreshortens the forehead and
//! the chin, because that is what a turned curved surface looks like. The
//! back hair sits behind the centre and moves the other way.
//!
//! Points far from the head are not on it: past `SURFACE_EDGE` a point
//! moves as the point of the edge ellipse on its ray from the centre does,
//! so the field stays bounded and smooth and a lattice reaching the
//! shoulders does not shrink toward the head.
//!
//! Every `*_turn` warp carries one 2D morph on `AngleX × AngleY` whose keys
//! are these fields at the extremes. The lattice is laid on a fixed grid
//! per family (`Turn::grid`), so the field the engine evaluates (bilinear
//! between the control points) is known before the warp's rect is: the
//! frame pin (`pin.rs`) inverts exactly that field (`Turn::field`).
//!
//! This design's own: Iki's turn (`profile.ts` `TURN`/`NOD`) is the
//! translation parallax this replaces.

use vts_model::{Morph, MorphKey, param};

use crate::geom::{Grid, bracket, smoothstep};
use crate::measure::{Head, Measure};
use crate::motions::axis;
use crate::profile::{
    BROW_GRID, BROW_LIFT, EYE_GRID, EYE_LIFT, EYEWEAR_GRID, EYEWEAR_LIFT, EYEWEAR_RIM, FACE_GRID, HAIR_BACK_DEPTH,
    HAIR_BACK_GRID, HAIR_FRONT_GRID, HAIR_SHELL, HEAD_STOPS, MAX_HEAD_CELLS, MOUTH_GRID, MOUTH_LIFT, NOD_PITCH_DEG,
    NOSE_GRID, NOSE_LIFT_TIP, NOSE_LIFT_TOP, NOSE_RAMP, SURFACE_EDGE, SURFACE_SPHERE, TURN_YAW_DEG,
};

/// Which surface a turn warp's points lie on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Family {
    Face,
    Eye(vts_layers::Side),
    Brow(vts_layers::Side),
    Nose,
    Mouth,
    /// Glasses: the face's surface lifted to the nose's bridge.
    Eyewear,
    HairFront,
    HairBack,
}

/// The depth profile of the head's surface over its normalized radius `r`
/// (0 at the centre, 1 on the ellipse): a sphere, `√(1 − r²)`, out to
/// `SURFACE_SPHERE`, then a cubic easing to 0 with a level tangent at
/// `SURFACE_EDGE`. A sphere's slope grows without bound at its rim, where a
/// turned far side would fold over itself; the easing keeps the slope
/// below about 1.6 (the far side then still keeps 0.4 of its width at a
/// 25° turn) and makes the depth meet the flat outside smoothly.
pub(crate) fn surface_depth(r: f32) -> f32 {
    let (rs, re) = (SURFACE_SPHERE, SURFACE_EDGE);
    if r <= rs {
        return (1.0 - r * r).max(0.0).sqrt();
    }
    if r >= re {
        return 0.0;
    }
    let g0 = (1.0 - rs * rs).sqrt();
    let m0 = -rs / g0;
    let l = re - rs;
    let t = (r - rs) / l;
    let (t2, t3) = (t * t, t * t * t);
    (2.0 * t3 - 3.0 * t2 + 1.0) * g0 + (t3 - 2.0 * t2 + t) * l * m0
}

/// An ellipsoid: centre and semi-axes on the canvas, and its depth at the
/// centre (all pixels).
#[derive(Debug, Clone, Copy, PartialEq)]
struct Shell {
    c: [f32; 2],
    r: [f32; 2],
    depth: f32,
}

impl Shell {
    /// The point of the surface whose motion `p` takes and its depth: `p`
    /// itself inside the edge ellipse, else where the ray from the centre
    /// through `p` meets the edge ellipse (depth 0 there).
    fn lift(&self, p: [f32; 2]) -> ([f32; 2], f32) {
        let (u, v) = ((p[0] - self.c[0]) / self.r[0], (p[1] - self.c[1]) / self.r[1]);
        let r = (u * u + v * v).sqrt();
        if r <= SURFACE_EDGE {
            return (p, self.depth * surface_depth(r));
        }
        let k = SURFACE_EDGE / r;
        ([self.c[0] + (p[0] - self.c[0]) * k, self.c[1] + (p[1] - self.c[1]) * k], 0.0)
    }
}

/// Where the point `rel` (from the head's centre) at depth `z` (toward the
/// viewer) appears after pitching by `pitch` and then turning by `yaw`
/// (radians): pitch about the screen's horizontal axis, a positive pitch
/// raising the front; yaw about the vertical axis, a positive yaw carrying
/// the front to the viewer's right. Orthographic: depth is dropped.
fn rotate(rel: [f32; 2], z: f32, yaw: f32, pitch: f32) -> [f32; 2] {
    let (sp, cp) = pitch.sin_cos();
    let (sy, cy) = yaw.sin_cos();
    let y1 = rel[1] * cp - z * sp;
    let z1 = rel[1] * sp + z * cp;
    [rel[0] * cy + z1 * sy, y1]
}

/// The turn and nod fields of one head.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Turn {
    head: Head,
    hh: f32,
    /// The nose's rows: its lift grows from the top of its box to the tip.
    nose_rows: Option<[f32; 2]>,
    /// The largest canvas side, which bounds every lattice's extent.
    extent: f32,
}

impl Turn {
    pub fn new(m: &Measure) -> Self {
        Self { head: m.head, hh: m.hh, nose_rows: m.nose.map(|n| [n.y0, n.y1]), extent: m.width.max(m.height) }
    }

    /// Whether family `fam`'s turn moves every point alike (the back
    /// hair's): only then do its turn's pin pairs with the slides stay
    /// smooth across a row (`pin.rs`).
    pub fn even_turn(&self, fam: Family) -> bool {
        fam == Family::HairBack
    }

    /// The surface a family's points lie on.
    fn shell(&self, fam: Family) -> Shell {
        let h = self.head;
        let shell = Shell { c: h.c, r: h.r, depth: h.depth };
        if fam == Family::HairFront {
            // In front of the face by a share of its depth there: the bangs
            // over the forehead lead it, while a lock beside a cheek, where
            // the surface has turned away, moves as the cheek's edge does
            // (on a larger ellipse it slid over the near cheek).
            Shell { depth: h.depth * (1.0 + HAIR_SHELL), ..shell }
        } else {
            shell
        }
    }

    /// How far in front of the face's surface a feature lies at `p`, pixels.
    fn lift(&self, fam: Family, p: [f32; 2]) -> f32 {
        let share = match fam {
            Family::Eye(_) => EYE_LIFT,
            Family::Brow(_) => BROW_LIFT,
            Family::Mouth => MOUTH_LIFT,
            // The bridge's, but toward the rim never more than a share of
            // the bangs' lead over the face there: the end pieces and
            // temples, under the bangs, never lead them, and past the
            // surface's edge move as the face does.
            Family::Eyewear => {
                let h = self.head;
                let (u, v) = ((p[0] - h.c[0]) / h.r[0], (p[1] - h.c[1]) / h.r[1]);
                EYEWEAR_LIFT.min(EYEWEAR_RIM * HAIR_SHELL * surface_depth((u * u + v * v).sqrt()))
            }
            // Rising over the nose's box, or at least `NOSE_RAMP` of the
            // head's depth up from its tip: across a small nose (a dot, a
            // dash) the whole rise fell within one lattice cell, which a turn
            // sheared and a nod squeezed flat (it flipped on a head wider than
            // 1.7 hh); the mark now moves as the tip does.
            Family::Nose => match self.nose_rows {
                Some([top, tip]) => {
                    let from = top.min(tip - (NOSE_RAMP * self.head.depth).max(1.0));
                    NOSE_LIFT_TOP + (NOSE_LIFT_TIP - NOSE_LIFT_TOP) * smoothstep(from, tip, p[1])
                }
                None => NOSE_LIFT_TOP,
            },
            Family::Face | Family::HairFront | Family::HairBack => 0.0,
        };
        share * self.head.depth
    }

    /// The control-point offset of family `fam` at `p` for the key at
    /// `AngleX = 30·a`, `AngleY = 30·b` (`a`, `b` in `−1..=1`): `p` lifted
    /// onto its surface, rotated by `a` times the yaw and `b` times the
    /// pitch, projected back, less where it was.
    pub fn offset(&self, fam: Family, p: [f32; 2], a: f32, b: f32) -> [f32; 2] {
        if a == 0.0 && b == 0.0 {
            return [0.0, 0.0];
        }
        let (yaw, pitch) = ((a * TURN_YAW_DEG).to_radians(), (b * NOD_PITCH_DEG).to_radians());
        let c = self.head.c;
        if fam == Family::HairBack {
            // A point behind the centre: every point of the back hair moves
            // as it does, the other way from the face.
            return rotate([0.0, 0.0], -HAIR_BACK_DEPTH * self.head.depth, yaw, pitch);
        }
        let (q, z) = self.shell(fam).lift(p);
        let rel = [q[0] - c[0], q[1] - c[1]];
        let moved = rotate(rel, z + self.lift(fam, p), yaw, pitch);
        [moved[0] - rel[0], moved[1] - rel[1]]
    }

    /// The grid a family's lattice is laid on: lines through the head's
    /// centre, about `hh / per_hh` apart (coarser if the canvas would need
    /// more than `MAX_HEAD_CELLS` a side).
    pub fn grid(&self, fam: Family) -> Grid {
        let per_hh = match fam {
            Family::Face => FACE_GRID,
            Family::Eye(_) => EYE_GRID,
            Family::Brow(_) => BROW_GRID,
            Family::Nose => NOSE_GRID,
            Family::Mouth => MOUTH_GRID,
            Family::Eyewear => EYEWEAR_GRID,
            Family::HairFront => HAIR_FRONT_GRID,
            Family::HairBack => HAIR_BACK_GRID,
        };
        let cell = (self.hh / per_hh).max(2.0 * self.extent / f32::from(MAX_HEAD_CELLS)).max(1.0);
        Grid { origin: self.head.c, cell }
    }

    /// The field a turn warp of family `fam` applies at `p` for
    /// `AngleX = 30·a`, `AngleY = 30·b`, as the engine evaluates it: the
    /// keys around the pose blended (between keys a chord of the rotation,
    /// not its arc), at the corners of `p`'s grid cell (the lattice's
    /// control points sit on the grid), blended bilinearly.
    pub fn field(&self, fam: Family, p: [f32; 2], a: f32, b: f32) -> [f32; 2] {
        if a == 0.0 && b == 0.0 {
            return [0.0, 0.0];
        }
        let (ka, kb) = (bracket(&HEAD_STOPS, 30.0 * a), bracket(&HEAD_STOPS, 30.0 * b));
        self.grid(fam).bilinear(p, |q| {
            let mut o = [0.0f32; 2];
            for (y, wy) in kb {
                for (x, wx) in ka {
                    if wx * wy != 0.0 {
                        let d = self.offset(fam, q, x / 30.0, y / 30.0);
                        o = [o[0] + wx * wy * d[0], o[1] + wx * wy * d[1]];
                    }
                }
            }
            o
        })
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
    use vts_layers::Side;

    use super::*;
    use crate::geom::doubled_area;

    /// A head 200 px wide (semi-axes 110 x 150) centred at (500, 400).
    fn turn() -> Turn {
        Turn {
            head: Head { c: [500.0, 400.0], r: [110.0, 150.0], depth: 80.0 },
            hh: 120.0,
            nose_rows: Some([420.0, 440.0]),
            extent: 1000.0,
        }
    }

    const FAMILIES: [Family; 8] = [
        Family::Face,
        Family::Eye(Side::Left),
        Family::Brow(Side::Right),
        Family::Nose,
        Family::Mouth,
        Family::Eyewear,
        Family::HairFront,
        Family::HairBack,
    ];

    const KEYS: [(f32, f32); 8] =
        [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)];

    #[test]
    fn the_depth_profile_is_a_sphere_easing_smoothly_to_flat() {
        assert_eq!(surface_depth(0.0), 1.0);
        assert!((surface_depth(0.6) - 0.8).abs() < 1e-6);
        assert_eq!(surface_depth(SURFACE_EDGE), 0.0);
        assert_eq!(surface_depth(5.0), 0.0);
        // Continuous, falling, and never steeper than about 1.6.
        let mut last = surface_depth(0.0);
        let step = 1e-3;
        let mut r = step;
        while r < SURFACE_EDGE + 0.1 {
            let g = surface_depth(r);
            assert!(g <= last + 1e-6, "rises at {r}");
            assert!((last - g) / step < 1.62, "slope {} at {r}", (last - g) / step);
            last = g;
            r += step;
        }
    }

    #[test]
    fn a_small_nose_moves_as_its_tip_without_folding() {
        // Regression: the nose's lift rose from its top to its tip however
        // short the nose, so a 4 px dash on a head wider than 1.7 hh had the
        // whole rise in one lattice cell: a nod flipped it. The rise now
        // spans at least NOSE_RAMP of the head's depth.
        let t = Turn {
            head: Head { c: [500.0, 400.0], r: [230.0, 150.0], depth: 165.0 },
            hh: 120.0,
            nose_rows: Some([436.0, 440.0]),
            // A canvas small enough that the lattice keeps its hh/16 cells.
            extent: 500.0,
        };
        let moved = |p: [f32; 2], a: f32, b: f32| {
            let f = t.field(Family::Nose, p, a, b);
            [p[0] + f[0], p[1] + f[1]]
        };
        for (a, b) in KEYS {
            for y in (400..470).step_by(2) {
                for x in (470..530).step_by(3) {
                    let p = [x as f32 + 0.25, y as f32 + 0.25];
                    let (o, r, d) = (moved(p, a, b), moved([p[0] + 1.0, p[1]], a, b), moved([p[0], p[1] + 1.0], a, b));
                    let det = doubled_area(o, r, d);
                    assert!(det > 0.4, "({a}, {b}) at {p:?}: a unit cell keeps {det} of its area");
                }
            }
        }
    }

    #[test]
    fn no_turn_moves_nothing() {
        let t = turn();
        for fam in FAMILIES {
            for p in [[500.0, 400.0], [420.0, 300.0], [900.0, 950.0]] {
                assert_eq!(t.offset(fam, p, 0.0, 0.0), [0.0, 0.0]);
                assert_eq!(t.field(fam, p, 0.0, 0.0), [0.0, 0.0]);
            }
        }
    }

    #[test]
    fn a_turn_mirrors_the_other_way() {
        let t = turn();
        for fam in FAMILIES {
            for p in [[430.0, 330.0], [560.0, 470.0], [380.0, 610.0], [700.0, 200.0]] {
                let mirror = [1000.0 - p[0], p[1]];
                for b in [-1.0, 0.0, 1.0] {
                    let (o, m) = (t.offset(fam, p, 1.0, b), t.offset(fam, mirror, -1.0, b));
                    assert!((o[0] + m[0]).abs() < 1e-3 && (o[1] - m[1]).abs() < 1e-3, "{fam:?} {p:?}: {o:?} {m:?}");
                    let (o, m) = (t.field(fam, p, 1.0, b), t.field(fam, mirror, -1.0, b));
                    assert!((o[0] + m[0]).abs() < 1e-3 && (o[1] - m[1]).abs() < 1e-3, "{fam:?} {p:?}: {o:?} {m:?}");
                }
            }
        }
    }

    #[test]
    fn the_far_half_narrows_and_the_near_half_widens() {
        // Turning to the viewer's right: the right half of the face is far.
        let t = turn();
        let x = |p: [f32; 2]| p[0] + t.offset(Family::Face, p, 1.0, 0.0)[0];
        let (left, centre, right) = (x([400.0, 400.0]), x([500.0, 400.0]), x([600.0, 400.0]));
        assert!(right - centre < 0.75 * 100.0, "far half {}", right - centre);
        assert!(centre - left > 1.05 * 100.0, "near half {}", centre - left);
        // The outline moves with the surface: the far edge less than the
        // centre, the near edge less still (it is nearer the rim).
        assert!(centre - 500.0 > right - 600.0 && right - 600.0 > 0.0);
        // A far eye's width shrinks, a near one's grows.
        let eye = |x0: f32, x1: f32| {
            let f = |x: f32| x + t.offset(Family::Eye(Side::Left), [x, 380.0], 1.0, 0.0)[0];
            f(x1) - f(x0)
        };
        assert!(eye(530.0, 570.0) < 0.85 * 40.0 && eye(430.0, 470.0) > 40.0);
    }

    #[test]
    fn features_lead_the_face_the_nose_most_and_the_back_hair_goes_the_other_way() {
        let t = turn();
        let dx = |fam, p| t.offset(fam, p, 1.0, 0.0)[0];
        let p = [500.0, 430.0];
        let face = dx(Family::Face, p);
        assert!(face > 0.0);
        assert!(dx(Family::Eye(Side::Left), p) > face);
        assert!(dx(Family::Mouth, p) > face);
        assert!(dx(Family::Nose, p) > dx(Family::Mouth, p) && dx(Family::Nose, p) > dx(Family::Brow(Side::Left), p));
        // The nose's tip leads its top.
        assert!(dx(Family::Nose, [500.0, 440.0]) > dx(Family::Nose, [500.0, 420.0]));
        // The bangs ride a larger shell, in front of the forehead.
        assert!(dx(Family::HairFront, [500.0, 300.0]) > dx(Family::Face, [500.0, 300.0]));
        assert!(dx(Family::HairBack, p) < 0.0);
        // Looking up raises the face and the nose more.
        let up = |fam| t.offset(fam, p, 0.0, 1.0)[1];
        assert!(up(Family::Nose) < up(Family::Face) && up(Family::Face) < 0.0);
        assert!(t.offset(Family::HairBack, p, 0.0, 1.0)[1] > 0.0);
    }

    #[test]
    fn glasses_ride_the_surface_at_the_nose_bridges_depth() {
        // Above the nose's rise (its top at y 420 less the ramp), and out to
        // where the surface's depth falls to 0.8 (r 0.6), glasses move
        // exactly as the nose's bridge would there, at every key and between
        // keys; they lead the eyes and the brows (in front of them) and trail
        // the nose's tip.
        let t = turn();
        for (a, b) in KEYS.into_iter().chain([(0.5, 0.0), (-0.25, 0.75)]) {
            for p in [[500.0, 380.0], [440.0, 370.0], [560.0, 395.0], [455.0, 340.0]] {
                let (g, n) = (t.offset(Family::Eyewear, p, a, b), t.offset(Family::Nose, p, a, b));
                assert!((g[0] - n[0]).abs() < 1e-4 && (g[1] - n[1]).abs() < 1e-4, "({a}, {b}) {p:?}: {g:?} {n:?}");
            }
        }
        // On a pure turn the lead over a feature at the same point is the
        // depth between them times the yaw's sine; on a nod, the pitch's.
        let p = [460.0, 375.0];
        let depth = |share: f32| share * 80.0;
        let dx = |fam| t.offset(fam, p, 1.0, 0.0)[0];
        let yaw = TURN_YAW_DEG.to_radians().sin();
        assert!(
            (dx(Family::Eyewear) - dx(Family::Eye(Side::Left)) - depth(EYEWEAR_LIFT - EYE_LIFT) * yaw).abs() < 1e-3
        );
        assert!(dx(Family::Eyewear) > dx(Family::Brow(Side::Left)) && dx(Family::Brow(Side::Left)) > dx(Family::Face));
        assert!(dx(Family::Nose) <= dx(Family::Eyewear) + 1e-4, "above the nose, its bridge");
        let tip = [500.0, 440.0];
        assert!(t.offset(Family::Nose, tip, 1.0, 0.0)[0] > t.offset(Family::Eyewear, tip, 1.0, 0.0)[0]);
        let dy = |fam| t.offset(fam, p, 0.0, 1.0)[1];
        let pitch = NOD_PITCH_DEG.to_radians().sin();
        assert!(
            (dy(Family::Eyewear) - dy(Family::Eye(Side::Left)) + depth(EYEWEAR_LIFT - EYE_LIFT) * pitch).abs() < 1e-3
        );
    }

    #[test]
    fn glasses_never_lead_the_bangs_and_move_as_the_face_past_its_edge() {
        // A constant lift put the glasses' end pieces and temples, which the
        // bangs are drawn over, in front of the bangs' shell past r 0.85
        // (leading them on a turn), and past the surface's edge floated them
        // ahead of the ears by the bridge's depth.
        let t = turn();
        for (a, b) in KEYS.into_iter().chain([(0.5, 0.0), (-0.25, 0.75)]) {
            for r in [0.0f32, 0.3, 0.6, 0.75, 0.85, 0.95, 1.05, 1.2, 1.29, 1.4, 2.0] {
                for angle in [0.0f32, 0.7, 1.6, 2.5, 3.0, 4.0, 5.5] {
                    let p = [500.0 + r * 110.0 * angle.cos(), 400.0 + r * 150.0 * angle.sin()];
                    let [g, f, h] =
                        [Family::Eyewear, Family::Face, Family::HairFront].map(|fam| t.offset(fam, p, a, b));
                    for k in 0..2 {
                        let (lead, bangs) = (g[k] - f[k], h[k] - f[k]);
                        // In front of the face, and at most two thirds of the
                        // way to the bangs.
                        assert!(lead * bangs >= -1e-6, "({a}, {b}) r {r} at {p:?}: {lead} against {bangs}");
                        assert!(lead.abs() <= EYEWEAR_RIM * bangs.abs() + 1e-3, "({a}, {b}) r {r}: {lead} {bangs}");
                        if r >= SURFACE_EDGE {
                            assert!(lead.abs() < 1e-4, "({a}, {b}) r {r}: {lead}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_lock_beside_a_cheek_moves_as_the_cheek_does() {
        // Regression: on a larger shell the bangs' locks beside the cheeks
        // led the cheeks' edges and slid over the near cheek on a turn. On
        // the face's own ellipse they lead by a share of the depth there,
        // which has nearly run out at the edge (a 10 % larger shell led it
        // by about 10 px here).
        let t = turn();
        let dx = |fam, p| t.offset(fam, p, -1.0, 0.0)[0];
        let (cheek, forehead) = ([500.0 - 0.95 * 110.0, 440.0], [500.0, 300.0]);
        let lead = |p| dx(Family::HairFront, p) - dx(Family::Face, p);
        assert!(lead(forehead).abs() > 2.0 * lead(cheek).abs(), "{} {}", lead(forehead), lead(cheek));
        assert!(lead(cheek).abs() < 2.0, "{}", lead(cheek));
    }

    #[test]
    fn a_nod_foreshortens_the_forehead_and_the_chin() {
        let t = turn();
        let y = |p: [f32; 2], b: f32| p[1] + t.offset(Family::Face, p, 0.0, b)[1];
        for b in [-1.0, 1.0] {
            let (top, bottom) = (y([500.0, 300.0], b), y([500.0, 500.0], b));
            assert!(bottom - top < 200.0, "b {b}: {}", bottom - top);
        }
    }

    #[test]
    fn far_points_move_as_the_edge_on_their_ray() {
        let t = turn();
        let edge = [500.0 + SURFACE_EDGE * 110.0, 400.0];
        for fam in [Family::Face, Family::Eye(Side::Left)] {
            let o = t.offset(fam, [900.0, 400.0], 1.0, 1.0);
            let e = t.offset(fam, edge, 1.0, 1.0);
            assert!((o[0] - e[0]).abs() < 1e-3 && (o[1] - e[1]).abs() < 1e-3);
        }
        // Bounded however far.
        let o = t.offset(Family::Face, [5000.0, 9000.0], 1.0, -1.0);
        assert!(o[0].abs() < 30.0 && o[1].abs() < 30.0, "{o:?}");
    }

    #[test]
    fn the_field_is_bilinear_between_grid_points() {
        let t = turn();
        for fam in FAMILIES {
            let g = t.grid(fam);
            // On a grid point it is the offset.
            let p = [g.origin[0] + 3.0 * g.cell, g.origin[1] - 2.0 * g.cell];
            let (f, o) = (t.field(fam, p, 1.0, -1.0), t.offset(fam, p, 1.0, -1.0));
            assert!((f[0] - o[0]).abs() < 1e-3 && (f[1] - o[1]).abs() < 1e-3);
            // Midway along an edge, the mean of its ends.
            let q = [p[0] + 0.5 * g.cell, p[1]];
            let r = t.offset(fam, [p[0] + g.cell, p[1]], 1.0, -1.0);
            let f = t.field(fam, q, 1.0, -1.0);
            assert!((f[0] - (o[0] + r[0]) / 2.0).abs() < 1e-3 && (f[1] - (o[1] + r[1]) / 2.0).abs() < 1e-3);
        }
        let g = Grid { origin: [500.0, 400.0], cell: 20.0 };
        assert_eq!(g.span(0, 455.0, 541.0), (440.0, 6));
        assert_eq!(g.span(1, 400.0, 400.0), (400.0, 1));
    }

    #[test]
    fn no_key_folds_a_lattice() {
        // Every cell of a lattice over the head and well past it keeps at
        // least a fifth of its area at every key, alone and blended halfway
        // with its neighbours.
        let t = turn();
        for fam in FAMILIES {
            let g = t.grid(fam);
            let n = (600.0 / g.cell).ceil() as i32;
            let at = |i: i32, j: i32, a: f32, b: f32| {
                let p = [g.origin[0] + i as f32 * g.cell, g.origin[1] + j as f32 * g.cell];
                let o = t.offset(fam, p, a, b);
                [p[0] + o[0], p[1] + o[1]]
            };
            let rest = g.cell * g.cell;
            let mut keys: Vec<(f32, f32)> = KEYS.to_vec();
            keys.extend([(0.5, 0.0), (0.5, 0.5), (-0.5, 1.0)]);
            for (a, b) in keys {
                let blend = |i, j| {
                    // A morph blends keys: midway poses lie between them.
                    let (fa, fb) = (a.abs().ceil() * a.signum(), b.abs().ceil() * b.signum());
                    let (wa, wb) = (if fa == 0.0 { 0.0 } else { a / fa }, if fb == 0.0 { 0.0 } else { b / fb });
                    let p = at(i, j, 0.0, 0.0);
                    let (x, y, xy) = (at(i, j, fa, 0.0), at(i, j, 0.0, fb), at(i, j, fa, fb));
                    [0, 1].map(|k| {
                        p[k] + wa * (1.0 - wb) * (x[k] - p[k])
                            + (1.0 - wa) * wb * (y[k] - p[k])
                            + wa * wb * (xy[k] - p[k])
                    })
                };
                for i in -n..n {
                    for j in -n..n {
                        let (p00, p10, p01, p11) = (blend(i, j), blend(i + 1, j), blend(i, j + 1), blend(i + 1, j + 1));
                        for area in [doubled_area(p00, p10, p11), doubled_area(p00, p11, p01)] {
                            assert!(area / rest > 0.2, "{fam:?} key ({a}, {b}) cell ({i}, {j}): {}", area / rest);
                        }
                    }
                }
            }
        }
    }
}

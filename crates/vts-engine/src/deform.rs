//! Deformer math: rotation affines and warp lattice sampling.
//!
//! Warp sampling is ported in spirit from Iki's `packages/engine/src/warp-grid.ts`
//! (bind a point to its rest cell, sample the same bilinear position in the
//! deformed cell); see `third_party/licenses/iki-LICENSE.txt`. Unlike Iki, the
//! rest lattice is implicit (a regular grid over a rect, so binding is O(1))
//! and points outside it extrapolate linearly instead of clamping to the edge.

use vts_model::WarpDeformer;

/// A 2D affine map: `x' = a·x + c·y + e`, `y' = b·x + d·y + f`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Affine {
    pub a: f32,
    pub b: f32,
    pub c: f32,
    pub d: f32,
    pub e: f32,
    pub f: f32,
}

impl Affine {
    pub const IDENTITY: Affine = Affine { a: 1.0, b: 0.0, c: 0.0, d: 1.0, e: 0.0, f: 0.0 };

    /// Scales by `scale` and rotates by `degrees` (clockwise on screen, with
    /// `y` down) about `pivot`, then moves the pivot by `offset`.
    pub fn about(pivot: [f32; 2], degrees: f32, offset: [f32; 2], scale: f32) -> Affine {
        let (sin, cos) = degrees.to_radians().sin_cos();
        let (a, b, c, d) = (scale * cos, scale * sin, -scale * sin, scale * cos);
        let [px, py] = pivot;
        Affine { a, b, c, d, e: px + offset[0] - (a * px + c * py), f: py + offset[1] - (b * px + d * py) }
    }

    pub fn apply(&self, [x, y]: [f32; 2]) -> [f32; 2] {
        [self.a * x + self.c * y + self.e, self.b * x + self.d * y + self.f]
    }
}

/// Fills `points` with the warp's rest lattice, row by row from the top.
pub(crate) fn rest_lattice(w: &WarpDeformer, points: &mut Vec<[f32; 2]>) {
    points.clear();
    for row in 0..=w.rows {
        for col in 0..=w.cols {
            points.push(w.rest_point(col, row));
        }
    }
}

/// Where model point `p` lands through warp `w` whose control points are now
/// at `points` (rest lattice plus morph offsets).
///
/// Inside the rect, `p` keeps its bilinear coordinates within its rest cell.
/// Outside, it continues linearly from the nearest edge of the lattice along
/// that edge's tangent, so parts that stick out of a warp neither flatten
/// onto its border nor blow up.
pub(crate) fn warp_point(w: &WarpDeformer, points: &[[f32; 2]], [x, y]: [f32; 2]) -> [f32; 2] {
    let cols = usize::from(w.cols);
    let rows = usize::from(w.rows);
    // Lattice coordinates: one unit per cell.
    let u = (x - w.rect.x) / w.rect.width * cols as f32;
    let v = (y - w.rect.y) / w.rect.height * rows as f32;
    let col = cell(u, cols);
    let row = cell(v, rows);
    let s = u - col as f32;
    let t = v - row as f32;
    let (sc, tc) = (s.clamp(0.0, 1.0), t.clamp(0.0, 1.0));

    let stride = cols + 1;
    let p00 = points[row * stride + col];
    let p10 = points[row * stride + col + 1];
    let p01 = points[(row + 1) * stride + col];
    let p11 = points[(row + 1) * stride + col + 1];
    let lerp = |a: [f32; 2], b: [f32; 2], k: f32| [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k];
    let top = lerp(p00, p10, sc);
    let bottom = lerp(p01, p11, sc);
    let mut out = lerp(top, bottom, tc);
    if s != sc {
        // d/ds at the clamped point.
        let ds = lerp(sub(p10, p00), sub(p11, p01), tc);
        out = [out[0] + (s - sc) * ds[0], out[1] + (s - sc) * ds[1]];
    }
    if t != tc {
        let dt = lerp(sub(p01, p00), sub(p11, p10), sc);
        out = [out[0] + (t - tc) * dt[0], out[1] + (t - tc) * dt[1]];
    }
    out
}

/// The cell holding lattice coordinate `u`, clamped to the lattice.
fn cell(u: f32, cells: usize) -> usize {
    // A float-to-int cast saturates, and `u` is finite for validated input.
    (u.floor().max(0.0) as usize).min(cells - 1)
}

fn sub(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

#[cfg(test)]
mod tests {
    use super::*;
    use vts_model::Rect;

    fn close(a: [f32; 2], b: [f32; 2]) -> bool {
        (a[0] - b[0]).abs() < 1e-3 && (a[1] - b[1]).abs() < 1e-3
    }

    fn warp(cols: u16, rows: u16) -> WarpDeformer {
        WarpDeformer {
            id: "w".to_owned(),
            parent: None,
            rect: Rect { x: 10.0, y: 20.0, width: 40.0, height: 20.0 },
            cols,
            rows,
            morphs: Vec::new(),
        }
    }

    #[test]
    fn rotation_is_clockwise_on_screen_about_the_pivot() {
        let a = Affine::about([10.0, 10.0], 90.0, [0.0, 0.0], 1.0);
        // A point right of the pivot swings below it (y grows downward).
        assert!(close(a.apply([20.0, 10.0]), [10.0, 20.0]));
        assert!(close(a.apply([10.0, 10.0]), [10.0, 10.0]));
        let b = Affine::about([0.0, 0.0], 0.0, [3.0, -2.0], 2.0);
        assert!(close(b.apply([1.0, 1.0]), [5.0, 0.0]));
        assert_eq!(Affine::about([4.0, 5.0], 0.0, [0.0, 0.0], 1.0).apply([7.0, 9.0]), [7.0, 9.0]);
    }

    #[test]
    fn a_rest_lattice_maps_every_point_to_itself() {
        let w = warp(4, 3);
        let mut pts = Vec::new();
        rest_lattice(&w, &mut pts);
        assert_eq!(pts.len(), w.point_count());
        for p in [[10.0, 20.0], [50.0, 40.0], [23.3, 31.7], [-40.0, 5.0], [90.0, 100.0], [30.0, -7.0]] {
            assert!(close(warp_point(&w, &pts, p), p), "{p:?} → {:?}", warp_point(&w, &pts, p));
        }
    }

    #[test]
    fn moving_one_control_point_bends_its_cells_bilinearly() {
        let w = warp(2, 1);
        let mut pts = Vec::new();
        rest_lattice(&w, &mut pts);
        // Lift the top middle point (30, 20) by 10 px.
        pts[1][1] -= 10.0;
        assert!(close(warp_point(&w, &pts, [30.0, 20.0]), [30.0, 10.0]));
        // Halfway down the middle column it moves half as far.
        assert!(close(warp_point(&w, &pts, [30.0, 30.0]), [30.0, 25.0]));
        // Halfway across the left cell, on its top edge: half the lift.
        assert!(close(warp_point(&w, &pts, [20.0, 20.0]), [20.0, 15.0]));
        // The far corners stay.
        assert!(close(warp_point(&w, &pts, [10.0, 40.0]), [10.0, 40.0]));
    }

    #[test]
    fn points_outside_continue_the_edge_linearly() {
        let w = warp(2, 2);
        let mut pts = Vec::new();
        rest_lattice(&w, &mut pts);
        // Translate the whole lattice: outside points translate with it.
        for p in &mut pts {
            p[0] += 5.0;
        }
        assert!(close(warp_point(&w, &pts, [0.0, 0.0]), [5.0, 0.0]));
        // Scale it 2x about the rect's left edge: a point 10 px right of the
        // rect lands 20 px right of the scaled edge.
        rest_lattice(&w, &mut pts);
        for p in &mut pts {
            p[0] = 10.0 + (p[0] - 10.0) * 2.0;
        }
        assert!(close(warp_point(&w, &pts, [60.0, 30.0]), [110.0, 30.0]));
        // Continuous across the border.
        let inside = warp_point(&w, &pts, [49.999, 30.0]);
        let outside = warp_point(&w, &pts, [50.001, 30.0]);
        assert!((inside[0] - outside[0]).abs() < 0.01);
    }
}

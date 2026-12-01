//! Small geometry helpers in canvas pixels (`y` down).
//!
//! `smoothstep` and `cells_for` follow Iki's
//! `packages/editor/src/auto-rig/layout.ts`.

use vts_model::Rect;

/// An axis-aligned box, `x0..x1` by `y0..y1`, in canvas pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Bounds {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

impl Bounds {
    pub fn new(x0: f32, y0: f32, x1: f32, y1: f32) -> Self {
        Self { x0, y0, x1, y1 }
    }

    pub fn w(&self) -> f32 {
        self.x1 - self.x0
    }

    pub fn h(&self) -> f32 {
        self.y1 - self.y0
    }

    pub fn cx(&self) -> f32 {
        (self.x0 + self.x1) / 2.0
    }

    pub fn cy(&self) -> f32 {
        (self.y0 + self.y1) / 2.0
    }

    pub fn union(self, o: Bounds) -> Bounds {
        Bounds { x0: self.x0.min(o.x0), y0: self.y0.min(o.y0), x1: self.x1.max(o.x1), y1: self.y1.max(o.y1) }
    }

    pub fn include(&mut self, p: [f32; 2]) {
        self.x0 = self.x0.min(p[0]);
        self.y0 = self.y0.min(p[1]);
        self.x1 = self.x1.max(p[0]);
        self.y1 = self.y1.max(p[1]);
    }

    pub fn grow(self, d: f32) -> Bounds {
        Bounds { x0: self.x0 - d, y0: self.y0 - d, x1: self.x1 + d, y1: self.y1 + d }
    }

    pub fn contains(&self, p: [f32; 2], eps: f32) -> bool {
        p[0] >= self.x0 - eps && p[0] <= self.x1 + eps && p[1] >= self.y0 - eps && p[1] <= self.y1 + eps
    }

    pub fn to_rect(self) -> Rect {
        Rect { x: self.x0, y: self.y0, width: self.w(), height: self.h() }
    }
}

/// `s²(3 − 2s)` with `s = clamp((v − e0)/(e1 − e0), 0, 1)`; `e0 > e1` is
/// allowed (the step then falls as `v` grows). Equal edges step at `e0`.
pub(crate) fn smoothstep(e0: f32, e1: f32, v: f32) -> f32 {
    if e0 == e1 {
        return if v < e0 { 0.0 } else { 1.0 };
    }
    let s = ((v - e0) / (e1 - e0)).clamp(0.0, 1.0);
    s * s * (3.0 - 2.0 * s)
}

/// `p` rotated by `deg` (clockwise on screen) about `pivot`.
pub(crate) fn rotate_about(p: [f32; 2], pivot: [f32; 2], deg: f32) -> [f32; 2] {
    let (sin, cos) = deg.to_radians().sin_cos();
    let (dx, dy) = (p[0] - pivot[0], p[1] - pivot[1]);
    [pivot[0] + cos * dx - sin * dy, pivot[1] + sin * dx + cos * dy]
}

/// The offset that rotates `p` by `deg` about `pivot`.
pub(crate) fn rotation_offset(p: [f32; 2], pivot: [f32; 2], deg: f32) -> [f32; 2] {
    if deg == 0.0 {
        // Exactly zero, which a round trip through the pivot is not.
        return [0.0, 0.0];
    }
    let q = rotate_about(p, pivot, deg);
    [q[0] - p[0], q[1] - p[1]]
}

/// Cells for a span of `size` pixels at about `cell` pixels each,
/// `min..=max` of them.
pub(crate) fn cells_for(size: f32, cell: f32, min: u16, max: u16) -> u16 {
    let n = (size / cell.max(1e-3)).ceil();
    if n.is_nan() {
        return min;
    }
    // Clamped into u16 range first, so the cast cannot truncate.
    (n.clamp(f32::from(min), f32::from(max)) as u16).max(1)
}

/// Doubled signed area of the triangle `a, b, c`.
pub(crate) fn doubled_area(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f32 {
    (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoothstep_runs_either_way_and_steps_on_equal_edges() {
        assert_eq!(smoothstep(0.0, 10.0, -1.0), 0.0);
        assert_eq!(smoothstep(0.0, 10.0, 5.0), 0.5);
        assert_eq!(smoothstep(0.0, 10.0, 11.0), 1.0);
        assert_eq!(smoothstep(10.0, 0.0, 0.0), 1.0);
        assert_eq!(smoothstep(10.0, 0.0, 10.0), 0.0);
        assert_eq!(smoothstep(3.0, 3.0, 2.0), 0.0);
        assert_eq!(smoothstep(3.0, 3.0, 3.0), 1.0);
    }

    #[test]
    fn rotation_is_clockwise_on_a_y_down_screen() {
        let p = rotate_about([10.0, 0.0], [0.0, 0.0], 90.0);
        assert!((p[0]).abs() < 1e-4 && (p[1] - 10.0).abs() < 1e-4, "{p:?}");
    }

    #[test]
    fn cells_are_clamped() {
        assert_eq!(cells_for(100.0, 10.0, 2, 8), 8);
        assert_eq!(cells_for(15.0, 10.0, 2, 8), 2);
        assert_eq!(cells_for(35.0, 10.0, 2, 8), 4);
    }
}

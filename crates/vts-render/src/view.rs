//! Which part of the model a render shows, and how it maps onto the target.
//!
//! The aspect-preserving fit is ported from Iki's
//! `packages/engine/src/view.ts` (`projectView`), with our canvas-pixel,
//! `y`-down model space instead of Iki's centred, `y`-up one.

use vts_model::{Canvas, Rect};

/// A model area fitted into a render target.
///
/// The area (canvas pixels) is scaled uniformly to the largest size that fits
/// the target and centred, so its aspect is kept and the rest of the target
/// shows whatever lies around the area in the model (or the background).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct View {
    /// The model area to show, in canvas pixels.
    pub area: Rect,
    /// The render target's size in pixels: the viewport the pass draws to.
    pub target_size: [u32; 2],
}

impl View {
    pub fn new(area: Rect, target_size: [u32; 2]) -> Self {
        Self { area, target_size }
    }

    /// The whole canvas fitted into the target.
    pub fn canvas(canvas: Canvas, target_size: [u32; 2]) -> Self {
        let area = Rect { x: 0.0, y: 0.0, width: canvas.width as f32, height: canvas.height as f32 };
        Self { area, target_size }
    }

    /// Target pixels per canvas pixel; 0 when the view is degenerate (an
    /// area without a positive, finite size, or an empty target), which
    /// draws nothing.
    pub fn scale(&self) -> f32 {
        let Rect { x, y, width, height } = self.area;
        let [tw, th] = self.target_size;
        let finite = x.is_finite() && y.is_finite();
        if !finite || !(width > 0.0 && height > 0.0) || !width.is_finite() || !height.is_finite() || tw == 0 || th == 0
        {
            return 0.0;
        }
        (tw as f32 / width).min(th as f32 / height)
    }

    /// A canvas point's position on the target, in pixels from its top-left
    /// corner.
    pub fn to_target(&self, p: [f32; 2]) -> [f32; 2] {
        let s = self.scale();
        let ([cx, cy], [tw, th]) = (self.centre(), self.target_size);
        [(p[0] - cx) * s + tw as f32 / 2.0, (p[1] - cy) * s + th as f32 / 2.0]
    }

    /// The canvas point under a target pixel position (the inverse of
    /// [`View::to_target`]), e.g. for the mouse; `None` for a degenerate view.
    pub fn to_model(&self, p: [f32; 2]) -> Option<[f32; 2]> {
        let s = self.scale();
        if s == 0.0 {
            return None;
        }
        let ([cx, cy], [tw, th]) = (self.centre(), self.target_size);
        Some([(p[0] - tw as f32 / 2.0) / s + cx, (p[1] - th as f32 / 2.0) / s + cy])
    }

    /// `(scale, offset)` with `clip = p · scale + offset`: canvas pixels to
    /// clip space, `y` flipped (clip space points up).
    pub(crate) fn clip_transform(&self) -> ([f32; 2], [f32; 2]) {
        let s = self.scale();
        if s == 0.0 {
            return ([0.0; 2], [0.0; 2]);
        }
        let ([cx, cy], [tw, th]) = (self.centre(), self.target_size);
        let (sx, sy) = (2.0 * s / tw as f32, -2.0 * s / th as f32);
        ([sx, sy], [-cx * sx, -cy * sy])
    }

    fn centre(&self) -> [f32; 2] {
        [self.area.x + self.area.width / 2.0, self.area.y + self.area.height / 2.0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clip(view: &View, p: [f32; 2]) -> [f32; 2] {
        let (s, o) = view.clip_transform();
        [p[0] * s[0] + o[0], p[1] * s[1] + o[1]]
    }

    fn close(a: [f32; 2], b: [f32; 2]) -> bool {
        (a[0] - b[0]).abs() < 1e-5 && (a[1] - b[1]).abs() < 1e-5
    }

    #[test]
    fn the_canvas_fills_a_target_of_its_own_aspect() {
        let view = View::canvas(Canvas { width: 200, height: 100 }, [400, 200]);
        assert_eq!(view.scale(), 2.0);
        assert!(close(clip(&view, [0.0, 0.0]), [-1.0, 1.0]));
        assert!(close(clip(&view, [200.0, 100.0]), [1.0, -1.0]));
        assert!(close(view.to_target([50.0, 25.0]), [100.0, 50.0]));
    }

    #[test]
    fn a_wider_target_letterboxes_left_and_right() {
        let view = View::canvas(Canvas { width: 100, height: 100 }, [300, 100]);
        assert_eq!(view.scale(), 1.0);
        assert!(close(view.to_target([0.0, 0.0]), [100.0, 0.0]));
        assert!(close(clip(&view, [0.0, 0.0]), [-1.0 / 3.0, 1.0]));
        assert!(close(clip(&view, [100.0, 100.0]), [1.0 / 3.0, -1.0]));
    }

    #[test]
    fn an_area_zooms_in() {
        let area = Rect { x: 40.0, y: 10.0, width: 20.0, height: 10.0 };
        let view = View::new(area, [100, 50]);
        assert_eq!(view.scale(), 5.0);
        assert!(close(view.to_target([40.0, 10.0]), [0.0, 0.0]));
        assert!(close(view.to_model([50.0, 25.0]).unwrap(), [50.0, 15.0]));
        let p = [43.0, 17.5];
        assert!(close(view.to_model(view.to_target(p)).unwrap(), p));
    }

    #[test]
    fn a_degenerate_view_draws_nothing() {
        let empty = View::canvas(Canvas { width: 100, height: 100 }, [0, 100]);
        assert_eq!(empty.clip_transform(), ([0.0; 2], [0.0; 2]));
        assert_eq!(empty.to_model([1.0, 1.0]), None);
        let flat = View::new(Rect { x: 0.0, y: 0.0, width: 10.0, height: 0.0 }, [10, 10]);
        assert_eq!(flat.scale(), 0.0);
        let nan = View::new(Rect { x: f32::NAN, y: 0.0, width: 10.0, height: 10.0 }, [10, 10]);
        assert_eq!(nan.scale(), 0.0);
    }
}

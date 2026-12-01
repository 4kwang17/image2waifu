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
    /// area without a positive, finite size or centre, an empty target, or a
    /// fit too large or small for `f32`), which draws nothing.
    pub fn scale(&self) -> f32 {
        self.fit().map_or(0.0, |(scale, _)| scale)
    }

    /// A canvas point's position on the target, in pixels from its top-left
    /// corner; the target's centre for a degenerate view.
    pub fn to_target(&self, p: [f32; 2]) -> [f32; 2] {
        let [tw, th] = self.target_size;
        let half = [tw as f32 / 2.0, th as f32 / 2.0];
        let Some((s, [cx, cy])) = self.fit() else {
            return half;
        };
        [(p[0] - cx) * s + half[0], (p[1] - cy) * s + half[1]]
    }

    /// The canvas point under a target pixel position (the inverse of
    /// [`View::to_target`]), e.g. for the mouse; `None` for a degenerate view.
    pub fn to_model(&self, p: [f32; 2]) -> Option<[f32; 2]> {
        let (s, [cx, cy]) = self.fit()?;
        let [tw, th] = self.target_size;
        Some([(p[0] - tw as f32 / 2.0) / s + cx, (p[1] - th as f32 / 2.0) / s + cy])
    }

    /// `(scale, offset)` with `clip = p · scale + offset`: canvas pixels to
    /// clip space, `y` flipped (clip space points up). All zero, drawing
    /// nothing, for a degenerate view or one whose transform is not finite.
    pub(crate) fn clip_transform(&self) -> ([f32; 2], [f32; 2]) {
        const NOTHING: ([f32; 2], [f32; 2]) = ([0.0; 2], [0.0; 2]);
        let Some((s, [cx, cy])) = self.fit() else {
            return NOTHING;
        };
        let [tw, th] = self.target_size;
        let (sx, sy) = (2.0 * s / tw as f32, -2.0 * s / th as f32);
        let transform = ([sx, sy], [-cx * sx, -cy * sy]);
        let finite = transform.0.iter().chain(&transform.1).all(|v| v.is_finite());
        if finite { transform } else { NOTHING }
    }

    /// The fit's scale and the area's centre, each finite and the scale
    /// positive; `None` for a degenerate view.
    fn fit(&self) -> Option<(f32, [f32; 2])> {
        let Rect { x, y, width, height } = self.area;
        let [tw, th] = self.target_size;
        if tw == 0 || th == 0 || !(width > 0.0 && height > 0.0) {
            return None;
        }
        let scale = (tw as f32 / width).min(th as f32 / height);
        let centre = [x + width / 2.0, y + height / 2.0];
        let finite = [x, y, width, height, scale, centre[0], centre[1]].iter().all(|v| v.is_finite());
        (finite && scale > 0.0).then_some((scale, centre))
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
        assert_eq!(nan.to_target([3.0, 4.0]), [5.0, 5.0], "the target's centre, not NaN");
        assert_eq!(nan.clip_transform(), ([0.0; 2], [0.0; 2]));
    }

    /// Finite areas whose fit overflows `f32` are degenerate too, rather
    /// than handing the GPU infinities or NaN.
    #[test]
    fn a_view_whose_fit_overflows_draws_nothing() {
        let nothing = ([0.0; 2], [0.0; 2]);
        // A tiny area: 100 / 1e-38 overflows the scale.
        let tiny = View::new(Rect { x: 0.0, y: 0.0, width: 1e-38, height: 1e-38 }, [100, 100]);
        assert_eq!((tiny.scale(), tiny.clip_transform()), (0.0, nothing));
        assert_eq!(tiny.to_model([1.0, 1.0]), None);
        // A huge one: its centre overflows.
        let huge = View::new(Rect { x: 3e38, y: 0.0, width: 3e38, height: 3e38 }, [100, 100]);
        assert_eq!((huge.scale(), huge.clip_transform()), (0.0, nothing));
        assert_eq!(huge.to_target([0.0, 0.0]), [50.0, 50.0]);
        // A finite scale and centre whose offset overflows: 1e30 · 2e10.
        let far = View::new(Rect { x: 1e30, y: 0.0, width: 1e-10, height: 1e-10 }, [100, 100]);
        assert!(far.scale() > 0.0);
        assert_eq!(far.clip_transform(), nothing);
    }
}

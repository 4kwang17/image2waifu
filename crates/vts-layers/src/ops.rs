//! Pixel operations on straight-alpha RGBA images.

use image::{Rgba, Rgba32FImage, RgbaImage, imageops};

/// An axis-aligned box in pixels, `x0..x1` by `y0..y1` (ends exclusive).
/// Coordinates may lie outside an image, as a crop box can.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Rect {
    pub x0: i64,
    pub y0: i64,
    pub x1: i64,
    pub y1: i64,
}

impl Rect {
    pub fn width(&self) -> i64 {
        self.x1 - self.x0
    }

    pub fn height(&self) -> i64 {
        self.y1 - self.y0
    }

    pub fn center_x(&self) -> f32 {
        (self.x0 + self.x1) as f32 / 2.0
    }

    pub fn center_y(&self) -> f32 {
        (self.y0 + self.y1) as f32 / 2.0
    }
}

/// Composites `src` over `dst` in place. Both must be the same size.
pub(crate) fn over(dst: &mut RgbaImage, src: &RgbaImage) {
    debug_assert_eq!(dst.dimensions(), src.dimensions());
    for (d, s) in dst.pixels_mut().zip(src.pixels()) {
        over_pixel(d, s);
    }
}

/// Composites the pixel `s` over `d` in place.
pub(crate) fn over_pixel(d: &mut Rgba<u8>, s: &Rgba<u8>) {
    let sa = f32::from(s[3]) / 255.0;
    if sa == 0.0 {
        return;
    }
    let da = f32::from(d[3]) / 255.0;
    let oa = sa + da * (1.0 - sa);
    for c in 0..3 {
        let v = (f32::from(s[c]) * sa + f32::from(d[c]) * da * (1.0 - sa)) / oa;
        d[c] = to_u8(v / 255.0);
    }
    d[3] = to_u8(oa);
}

/// The tight box of the pixels whose alpha is at least `threshold`.
pub(crate) fn alpha_bbox(img: &RgbaImage, threshold: u8) -> Option<Rect> {
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
    for (x, y, p) in img.enumerate_pixels() {
        if p[3] >= threshold {
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x + 1);
            y1 = y1.max(y + 1);
        }
    }
    (x0 != u32::MAX).then(|| Rect { x0: x0.into(), y0: y0.into(), x1: x1.into(), y1: y1.into() })
}

/// True when no pixel has any alpha.
pub(crate) fn is_empty(img: &RgbaImage) -> bool {
    img.pixels().all(|p| p[3] == 0)
}

/// Zeroes the alpha of pixels below `threshold` (decomposition noise).
pub(crate) fn clear_faint(img: &mut RgbaImage, threshold: u8) {
    for p in img.pixels_mut() {
        if p[3] < threshold {
            p[3] = 0;
        }
    }
}

/// A copy of `img` with alpha cleared wherever `keep(x, y)` is false.
pub(crate) fn masked(img: &RgbaImage, keep: impl Fn(u32, u32) -> bool) -> RgbaImage {
    let mut out = img.clone();
    for (x, y, p) in out.enumerate_pixels_mut() {
        if !keep(x, y) {
            p[3] = 0;
        }
    }
    out
}

/// Copies `rect` out of `img`; whatever falls outside the image is transparent.
pub(crate) fn crop_pad(img: &RgbaImage, rect: Rect) -> RgbaImage {
    let w = u32::try_from(rect.width().max(1)).unwrap_or(1);
    let h = u32::try_from(rect.height().max(1)).unwrap_or(1);
    let mut out = RgbaImage::new(w, h);
    let sx0 = rect.x0.max(0);
    let sy0 = rect.y0.max(0);
    let sx1 = rect.x1.min(i64::from(img.width()));
    let sy1 = rect.y1.min(i64::from(img.height()));
    for sy in sy0..sy1 {
        for sx in sx0..sx1 {
            // In range by construction: sx/sy lie inside both the image and the rect.
            let p = *img.get_pixel(sx as u32, sy as u32);
            out.put_pixel((sx - rect.x0) as u32, (sy - rect.y0) as u32, p);
        }
    }
    out
}

/// Resizes with premultiplied alpha, so transparent pixels do not bleed a dark
/// fringe into the edges of a part.
pub(crate) fn resize(img: &RgbaImage, width: u32, height: u32) -> RgbaImage {
    let mut pre = Rgba32FImage::new(img.width(), img.height());
    for (o, p) in pre.pixels_mut().zip(img.pixels()) {
        let a = f32::from(p[3]) / 255.0;
        o.0 = [f32::from(p[0]) / 255.0 * a, f32::from(p[1]) / 255.0 * a, f32::from(p[2]) / 255.0 * a, a];
    }
    let scaled = imageops::resize(&pre, width, height, imageops::FilterType::Lanczos3);
    let mut out = RgbaImage::new(width, height);
    for (o, p) in out.pixels_mut().zip(scaled.pixels()) {
        let a = p[3].clamp(0.0, 1.0);
        if a < 1.0 / 512.0 {
            continue; // stays transparent black
        }
        o.0 = [to_u8(p[0] / a), to_u8(p[1] / a), to_u8(p[2] / a), to_u8(a)];
    }
    out
}

fn to_u8(unit: f32) -> u8 {
    // Clamped to 0..=255 first, so the cast cannot truncate.
    (unit * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    fn solid(w: u32, h: u32, p: [u8; 4]) -> RgbaImage {
        RgbaImage::from_pixel(w, h, Rgba(p))
    }

    #[test]
    fn opaque_over_replaces_and_clear_over_keeps() {
        let mut dst = solid(2, 1, [0, 0, 255, 255]);
        let mut src = solid(2, 1, [255, 0, 0, 255]);
        src.put_pixel(1, 0, Rgba([255, 0, 0, 0]));
        over(&mut dst, &src);
        assert_eq!(dst.get_pixel(0, 0).0, [255, 0, 0, 255]);
        assert_eq!(dst.get_pixel(1, 0).0, [0, 0, 255, 255]);
    }

    #[test]
    fn half_over_transparent_keeps_colour_and_alpha() {
        let mut dst = solid(1, 1, [0, 0, 0, 0]);
        over(&mut dst, &solid(1, 1, [200, 100, 50, 128]));
        assert_eq!(dst.get_pixel(0, 0).0, [200, 100, 50, 128]);
    }

    #[test]
    fn bbox_respects_threshold() {
        let mut img = solid(10, 10, [0, 0, 0, 0]);
        img.put_pixel(2, 3, Rgba([0, 0, 0, 255]));
        img.put_pixel(7, 8, Rgba([0, 0, 0, 40]));
        assert_eq!(alpha_bbox(&img, 128), Some(Rect { x0: 2, y0: 3, x1: 3, y1: 4 }));
        assert_eq!(alpha_bbox(&img, 1), Some(Rect { x0: 2, y0: 3, x1: 8, y1: 9 }));
        assert_eq!(alpha_bbox(&solid(3, 3, [9, 9, 9, 0]), 1), None);
    }

    #[test]
    fn crop_pads_outside_the_image() {
        let img = solid(4, 4, [1, 2, 3, 255]);
        let out = crop_pad(&img, Rect { x0: -2, y0: 2, x1: 2, y1: 6 });
        assert_eq!(out.dimensions(), (4, 4));
        assert_eq!(out.get_pixel(0, 0)[3], 0); // left of the image
        assert_eq!(out.get_pixel(2, 0).0, [1, 2, 3, 255]); // inside
        assert_eq!(out.get_pixel(2, 3)[3], 0); // below the image
    }

    #[test]
    fn resize_does_not_darken_edges() {
        let mut img = solid(8, 8, [0, 0, 0, 0]);
        for y in 0..8 {
            for x in 0..4 {
                img.put_pixel(x, y, Rgba([250, 250, 250, 255]));
            }
        }
        let out = resize(&img, 4, 4);
        for p in out.pixels().filter(|p| p[3] > 0) {
            assert!(p[0] >= 245, "fringe darkened to {:?}", p.0);
        }
    }
}

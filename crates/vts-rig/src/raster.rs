//! Pixel reads on straight-alpha RGBA layers: alpha boxes, coverage
//! queries, crops, premultiplied resizing and connected islands.

use image::{Rgba32FImage, RgbaImage, imageops};

use crate::geom::Bounds;

/// The tight box of the pixels whose alpha is at least `threshold`, as a
/// pixel-edge box (`x1`, `y1` exclusive), or `None` when there are none.
pub(crate) fn alpha_box(img: &RgbaImage, threshold: u8) -> Option<Bounds> {
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
    for (x, y, p) in img.enumerate_pixels() {
        if p[3] >= threshold {
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x + 1);
            y1 = y1.max(y + 1);
        }
    }
    (x0 != u32::MAX).then(|| Bounds::new(x0 as f32, y0 as f32, x1 as f32, y1 as f32))
}

/// A summed-area table of the pixels with alpha at least a threshold, for
/// "is any such pixel in this rectangle" in O(1). It covers one region of
/// the image (a layer's crop box, which holds every pixel the threshold
/// keeps), so a small feature on a large canvas costs a small table.
pub(crate) struct Coverage {
    x0: usize,
    y0: usize,
    width: usize,
    height: usize,
    /// `(width + 1) × (height + 1)`, row-major; entry `(x, y)` counts the
    /// covered pixels of the region left of `x` and above `y`.
    sums: Vec<u32>,
}

impl Coverage {
    /// The table over the whole image.
    #[cfg(test)]
    pub fn new(img: &RgbaImage, threshold: u8) -> Self {
        Self::within(img, threshold, Bounds::new(0.0, 0.0, img.width() as f32, img.height() as f32))
    }

    /// The table over the pixels of `region` (clipped to the image); pixels
    /// outside it count as uncovered.
    pub fn within(img: &RgbaImage, threshold: u8, region: Bounds) -> Self {
        let clip = |v: f32, max: u32| v.clamp(0.0, max as f32) as usize;
        let (x0, x1) = (clip(region.x0.floor(), img.width()), clip(region.x1.ceil(), img.width()));
        let (y0, y1) = (clip(region.y0.floor(), img.height()), clip(region.y1.ceil(), img.height()));
        let (width, height) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
        let stride = width + 1;
        let mut sums = vec![0u32; stride * (height + 1)];
        for y in 0..height {
            let mut row = 0u32;
            for x in 0..width {
                // In range: the region is clipped to the image.
                row += u32::from(img.get_pixel((x0 + x) as u32, (y0 + y) as u32)[3] >= threshold);
                sums[(y + 1) * stride + x + 1] = sums[y * stride + x + 1] + row;
            }
        }
        Self { x0, y0, width, height, sums }
    }

    /// How many covered pixels lie in `x0..x1` by `y0..y1`, image pixels
    /// (clipped to the region; empty ranges count none).
    pub fn count(&self, x0: i64, y0: i64, x1: i64, y1: i64) -> u32 {
        let clip = |v: i64, origin: usize, max: usize| (v - origin as i64).clamp(0, max as i64) as usize;
        let (x0, x1) = (clip(x0, self.x0, self.width), clip(x1, self.x0, self.width));
        let (y0, y1) = (clip(y0, self.y0, self.height), clip(y1, self.y0, self.height));
        if x0 >= x1 || y0 >= y1 {
            return 0;
        }
        let s = self.width + 1;
        // Each difference is a non-negative count, so nothing wraps.
        (self.sums[y1 * s + x1] - self.sums[y0 * s + x1]) - (self.sums[y1 * s + x0] - self.sums[y0 * s + x0])
    }

    /// Whether any covered pixel touches the box `b` grown by `reach`.
    pub fn any_near(&self, b: Bounds, reach: f32) -> bool {
        let x0 = (b.x0 - reach).floor() as i64;
        let y0 = (b.y0 - reach).floor() as i64;
        let x1 = (b.x1 + reach).ceil() as i64;
        let y1 = (b.y1 + reach).ceil() as i64;
        self.count(x0, y0, x1, y1) > 0
    }
}

/// Copies the integer pixel box `b` out of `img`, zeroing the colour of
/// fully transparent pixels (it compresses better and never shows).
pub(crate) fn crop(img: &RgbaImage, b: Bounds) -> RgbaImage {
    let (x0, y0) = (b.x0.max(0.0) as u32, b.y0.max(0.0) as u32);
    let w = (b.w().max(1.0) as u32).min(img.width().saturating_sub(x0)).max(1);
    let h = (b.h().max(1.0) as u32).min(img.height().saturating_sub(y0)).max(1);
    let mut out = imageops::crop_imm(img, x0, y0, w, h).to_image();
    for p in out.pixels_mut() {
        if p[3] == 0 {
            p.0 = [0; 4];
        }
    }
    out
}

/// Resizes with premultiplied alpha, so transparent texels never bleed a
/// dark fringe into a part's edge.
pub(crate) fn resize(img: &RgbaImage, width: u32, height: u32) -> RgbaImage {
    if img.dimensions() == (width, height) {
        return img.clone();
    }
    let mut pre = Rgba32FImage::new(img.width(), img.height());
    for (o, p) in pre.pixels_mut().zip(img.pixels()) {
        let a = f32::from(p[3]) / 255.0;
        o.0 = [f32::from(p[0]) / 255.0 * a, f32::from(p[1]) / 255.0 * a, f32::from(p[2]) / 255.0 * a, a];
    }
    let scaled = imageops::resize(&pre, width, height, imageops::FilterType::Triangle);
    let mut out = RgbaImage::new(width, height);
    for (o, p) in out.pixels_mut().zip(scaled.pixels()) {
        let a = p[3].clamp(0.0, 1.0);
        if a < 1.0 / 512.0 {
            continue;
        }
        o.0 = [to_u8(p[0] / a), to_u8(p[1] / a), to_u8(p[2] / a), to_u8(a)];
    }
    out
}

pub(crate) fn to_u8(unit: f32) -> u8 {
    // Clamped to 0..=255 first, so the cast cannot truncate.
    (unit * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

/// Rec. 601 luma of an RGB colour, 0..=255.
pub(crate) fn luma(rgb: [f32; 3]) -> f32 {
    0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
}

/// A 4-connected island of pixels with alpha at least a threshold.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Island {
    pub pixels: u32,
    pub bounds: Bounds,
    /// Mean straight colour.
    pub mean: [f32; 3],
}

/// The islands of `img` (alpha >= `threshold`) inside `region` (clipped to
/// the image; a layer's crop box holds all of them, and searching only it
/// keeps the work and memory to the layer's size, not the canvas's),
/// largest first.
pub(crate) fn islands(img: &RgbaImage, threshold: u8, region: Bounds) -> Vec<Island> {
    let clip = |v: f32, max: u32| v.clamp(0.0, max as f32) as usize;
    let (rx0, rx1) = (clip(region.x0.floor(), img.width()), clip(region.x1.ceil(), img.width()));
    let (ry0, ry1) = (clip(region.y0.floor(), img.height()), clip(region.y1.ceil(), img.height()));
    let (w, h) = (rx1.saturating_sub(rx0), ry1.saturating_sub(ry0));
    let stride = img.width() as usize;
    let raw = img.as_raw();
    // Region index -> image index.
    let at = |i: usize| (ry0 + i / w.max(1)) * stride + rx0 + i % w.max(1);
    let solid = |i: usize| raw[at(i) * 4 + 3] >= threshold;
    let mut seen = vec![false; w * h];
    let mut stack = Vec::new();
    let mut out = Vec::new();
    for start in 0..w * h {
        if seen[start] || !solid(start) {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        let mut count = 0u32;
        let mut sum = [0f64; 3];
        let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            count += 1;
            for (c, s) in sum.iter_mut().enumerate() {
                *s += f64::from(raw[at(i) * 4 + c]);
            }
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x + 1);
            y1 = y1.max(y + 1);
            let mut visit = |j: usize| {
                if !seen[j] && solid(j) {
                    seen[j] = true;
                    stack.push(j);
                }
            };
            if x > 0 {
                visit(i - 1);
            }
            if x + 1 < w {
                visit(i + 1);
            }
            if y > 0 {
                visit(i - w);
            }
            if y + 1 < h {
                visit(i + w);
            }
        }
        let n = f64::from(count);
        out.push(Island {
            pixels: count,
            bounds: Bounds::new((rx0 + x0) as f32, (ry0 + y0) as f32, (rx0 + x1) as f32, (ry0 + y1) as f32),
            mean: [(sum[0] / n) as f32, (sum[1] / n) as f32, (sum[2] / n) as f32],
        });
    }
    out.sort_by_key(|a| std::cmp::Reverse(a.pixels));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    #[test]
    fn alpha_box_respects_the_threshold() {
        let mut img = RgbaImage::new(10, 10);
        img.put_pixel(2, 3, Rgba([0, 0, 0, 255]));
        img.put_pixel(7, 8, Rgba([0, 0, 0, 40]));
        assert_eq!(alpha_box(&img, 128), Some(Bounds::new(2.0, 3.0, 3.0, 4.0)));
        assert_eq!(alpha_box(&img, 8), Some(Bounds::new(2.0, 3.0, 8.0, 9.0)));
        assert_eq!(alpha_box(&RgbaImage::new(3, 3), 1), None);
    }

    #[test]
    fn coverage_counts_rectangles_and_clips() {
        let mut img = RgbaImage::new(6, 5);
        img.put_pixel(1, 1, Rgba([0, 0, 0, 255]));
        img.put_pixel(4, 3, Rgba([0, 0, 0, 255]));
        let cov = Coverage::new(&img, 8);
        assert_eq!(cov.count(0, 0, 6, 5), 2);
        assert_eq!(cov.count(-5, -5, 2, 2), 1);
        assert_eq!(cov.count(2, 0, 4, 5), 0);
        assert!(cov.any_near(Bounds::new(2.5, 2.5, 3.5, 3.0), 1.0));
        assert!(!cov.any_near(Bounds::new(2.5, 2.5, 3.0, 3.0), 0.0));
        // Over a region only: the same counts inside it, none outside.
        let part = Coverage::within(&img, 8, Bounds::new(3.0, 2.0, 6.0, 5.0));
        assert_eq!(part.count(0, 0, 6, 5), 1);
        assert_eq!(part.count(4, 3, 5, 4), 1);
        assert_eq!(part.count(0, 0, 3, 5), 0);
        assert!(part.any_near(Bounds::new(4.5, 3.5, 4.6, 3.6), 0.0));
    }

    #[test]
    fn islands_are_found_inside_a_region_in_image_pixels() {
        let mut img = RgbaImage::new(20, 10);
        img.put_pixel(15, 6, Rgba([9, 9, 9, 255]));
        img.put_pixel(16, 6, Rgba([9, 9, 9, 255]));
        img.put_pixel(2, 2, Rgba([9, 9, 9, 255]));
        let found = islands(&img, 128, Bounds::new(12.0, 4.0, 20.0, 9.0));
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(found[0].bounds, Bounds::new(15.0, 6.0, 17.0, 7.0));
    }

    #[test]
    fn islands_are_found_largest_first() {
        let mut img = RgbaImage::new(8, 4);
        for x in 0..3 {
            img.put_pixel(x, 0, Rgba([10, 10, 10, 255]));
        }
        img.put_pixel(6, 3, Rgba([200, 200, 200, 255]));
        let found = islands(&img, 128, Bounds::new(0.0, 0.0, 8.0, 4.0));
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].pixels, 3);
        assert_eq!(found[1].bounds, Bounds::new(6.0, 3.0, 7.0, 4.0));
        assert_eq!(found[1].mean, [200.0; 3]);
    }

    #[test]
    fn resize_keeps_edges_bright() {
        let mut img = RgbaImage::new(8, 8);
        for y in 0..8 {
            for x in 0..4 {
                img.put_pixel(x, y, Rgba([250, 250, 250, 255]));
            }
        }
        for p in resize(&img, 4, 4).pixels().filter(|p| p[3] > 0) {
            assert!(p[0] >= 245, "fringe darkened to {:?}", p.0);
        }
    }
}

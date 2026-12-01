//! Cleanup of decomposed layers against the source picture.
//!
//! A decomposition model paints every layer anew, so a layer can hold paint
//! the picture never showed: See-through drew the silver set's soft nose
//! shading as an opaque skin disc with a dark rim (it slides over the face on
//! a head turn), and it hallucinated a grey strip of "headwear" beside the
//! sample's hair, over the white background. The source picture is the
//! ground truth of what is visible at rest, so both are checked against it:
//!
//! - [`matte_feature`] re-derives the alpha of a small feature drawn on the
//!   face (the nose, the mouth) from the picture: each pixel keeps only as
//!   much opacity as it takes for the feature over the face to reproduce the
//!   picture there.
//! - [`unseen_islands`] finds the islands of an accessory layer that the
//!   picture does not show at all.

use image::{Rgba, RgbaImage};

/// Features smaller than this many source pixels on their longer side are
/// left alone: decomposed layers sit up to a few pixels off the picture, so
/// a feature that small cannot be compared reliably.
pub(crate) const MIN_FEATURE_PX: i64 = 8;
/// The feature is aligned to the picture by the shift (up to this many
/// pixels each way) that best reproduces it ...
const MAX_SHIFT: i64 = 3;
/// ... and each pixel may still be explained by the picture this many pixels
/// away (the decomposition's edges are a little soft and offset).
const REACH: i64 = 1;
/// The face under a feature counts when this opaque, ...
const FACE_OPAQUE: u8 = 250;
/// ... and a pixel covered this much by a part drawn above the face (hair,
/// glasses, eyes) is left alone: the picture shows that part there, not the
/// feature.
const GUARD_ALPHA: u8 = 64;
/// Where the feature differs from the face by less than this (RGB distance),
/// its opacity is invisible and so unreliable; it fades in over the next
/// `UNSURE_RAMP`.
const UNSURE: f32 = 4.0;
const UNSURE_RAMP: f32 = 12.0;
/// A neighbour's colour explains a pixel when it misses the line from the
/// face colour through the feature's by at most this share of its distance
/// from the face colour (plus 8 levels).
const NEIGHBOUR_MISS: f32 = 0.35;
/// A picture pixel this opaque shows something (the source has a
/// transparent letterbox).
const SHOWN: u8 = 128;

/// What [`matte_feature`] did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Matte {
    /// The feature is too small in the picture to compare; left as it was.
    TooSmall { side: i64 },
    /// The feature has no opaque pixel.
    Empty,
    /// The alpha was re-derived: `kept` is the share of the alpha mass that
    /// stayed, `shift` the alignment to the picture in pixels.
    Cleaned { kept: f32, shift: (i64, i64) },
    /// The picture explains no opaque pixel of the feature (it may be
    /// covered there, or the layer and the picture disagree); left as it
    /// was rather than erased.
    Unseen { kept: f32 },
}

fn rgb(p: &Rgba<u8>) -> [f32; 3] {
    [f32::from(p[0]), f32::from(p[1]), f32::from(p[2])]
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn at(img: &RgbaImage, x: i64, y: i64) -> Option<&Rgba<u8>> {
    let (x, y) = (u32::try_from(x).ok()?, u32::try_from(y).ok()?);
    (x < img.width() && y < img.height()).then(|| img.get_pixel(x, y))
}

/// Tight box `(x0, y0, x1, y1)`, ends exclusive, of pixels with alpha at least `threshold`.
fn bbox(img: &RgbaImage, threshold: u8) -> Option<(i64, i64, i64, i64)> {
    let mut b: Option<(i64, i64, i64, i64)> = None;
    for (x, y, p) in img.enumerate_pixels() {
        if p[3] >= threshold {
            let (x, y) = (i64::from(x), i64::from(y));
            b =
                Some(b.map_or((x, y, x + 1, y + 1), |(x0, y0, x1, y1)| {
                    (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1))
                }));
        }
    }
    b
}

/// Re-derives the alpha of `feature`, a small part drawn on `face` (the
/// nose, the mouth), from `source`, the picture the layers were decomposed
/// from: wherever the face lies opaque underneath and no part drawn above it
/// (`guard`, an alpha per pixel) covers the spot, a pixel of feature colour
/// `N` over face colour `F` keeps the opacity `a` that best explains the
/// picture's colour `S` there, `S ≈ a·N + (1 − a)·F`, at most its own. Paint
/// the picture does not show (a skin disc, a dark rim) fades out; strokes and
/// shading the picture does show stay. All images share one size.
pub(crate) fn matte_feature(feature: &mut RgbaImage, face: &RgbaImage, source: &RgbaImage, guard: &[u8]) -> Matte {
    let Some((fx0, fy0, fx1, fy1)) = bbox(feature, 128) else {
        return Matte::Empty;
    };
    let side = (fx1 - fx0).max(fy1 - fy0);
    if side < MIN_FEATURE_PX {
        return Matte::TooSmall { side };
    }
    let Some((x0, y0, x1, y1)) = bbox(feature, 1) else {
        return Matte::Empty;
    };
    let width = i64::from(feature.width());
    let guarded = |x: i64, y: i64| guard.get((y * width + x) as usize).is_some_and(|&g| g >= GUARD_ALPHA);
    let usable = |x: i64, y: i64| !guarded(x, y) && at(face, x, y).is_some_and(|p| p[3] >= FACE_OPAQUE);

    // Align: the shift whose picture best matches the feature over the face.
    let mut best = (f32::INFINITY, (0, 0));
    for sy in -MAX_SHIFT..=MAX_SHIFT {
        for sx in -MAX_SHIFT..=MAX_SHIFT {
            let mut err = 0.0;
            for y in y0..y1 {
                for x in x0..x1 {
                    let n = at(feature, x, y).expect("inside the feature's box");
                    if n[3] < 13 || !usable(x, y) {
                        continue;
                    }
                    let Some(s) = at(source, x + sx, y + sy).filter(|s| s[3] >= SHOWN) else {
                        err += 255.0;
                        continue;
                    };
                    let (a, f) = (f32::from(n[3]) / 255.0, rgb(at(face, x, y).expect("usable")));
                    let c = [0, 1, 2].map(|i| rgb(n)[i] * a + f[i] * (1.0 - a));
                    err += sub(c, rgb(s)).iter().map(|d| d.abs()).sum::<f32>();
                }
            }
            if err < best.0 {
                best = (err, (sx, sy));
            }
        }
    }
    let (sx, sy) = best.1;

    let original = feature.clone();
    let (mut before, mut after) = (0.0f64, 0.0f64);
    for y in y0..y1 {
        for x in x0..x1 {
            let n = *at(feature, x, y).expect("inside the feature's box");
            if n[3] == 0 {
                continue;
            }
            before += f64::from(n[3]);
            if !usable(x, y) {
                after += f64::from(n[3]);
                continue;
            }
            let f = rgb(at(face, x, y).expect("usable"));
            let d = sub(rgb(&n), f);
            let len = dot(d, d).sqrt();
            let sure = ((len - UNSURE) / UNSURE_RAMP).clamp(0.0, 1.0);
            let mut explained = 0.0f32;
            if sure > 0.0 {
                for dy in -REACH..=REACH {
                    for dx in -REACH..=REACH {
                        if dx * dx + dy * dy > REACH * REACH {
                            continue;
                        }
                        let Some(s) = at(source, x + sx + dx, y + sy + dy).filter(|s| s[3] >= SHOWN) else {
                            continue;
                        };
                        let e = sub(rgb(s), f);
                        let t = (dot(e, d) / (len * len)).clamp(0.0, 1.0);
                        // A neighbour explains the pixel only with a colour
                        // like the feature's: a dark stroke next to a skin
                        // disc must not keep the disc's pixel beside it.
                        let miss = sub(e, d.map(|c| c * t));
                        let near =
                            dx == 0 && dy == 0 || dot(miss, miss).sqrt() <= NEIGHBOUR_MISS * dot(e, e).sqrt() + 8.0;
                        if near {
                            explained = explained.max(t);
                        }
                    }
                }
            }
            let a = (f32::from(n[3]) / 255.0).min(explained * sure);
            let a8 = (a * 255.0).round() as u8;
            after += f64::from(a8);
            let (ux, uy) = (x as u32, y as u32);
            feature.get_pixel_mut(ux, uy)[3] = a8;
        }
    }
    let kept = if before > 0.0 { (after / before) as f32 } else { 1.0 };
    if bbox(feature, 128).is_none() {
        *feature = original;
        return Matte::Unseen { kept };
    }
    Matte::Cleaned { kept, shift: (sx, sy) }
}

/// An island of a layer: 8-connected pixels with any alpha.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Island {
    /// Source pixels `(x0, y0, x1, y1)`, ends exclusive.
    pub bbox: (i64, i64, i64, i64),
    /// How many pixels it has.
    pub pixels: usize,
    /// The share of its opaque pixels whose colour the picture shows there.
    pub seen: f32,
    members: Vec<(u32, u32)>,
}

impl Island {
    /// Clears this island's pixels from `img`.
    pub fn erase(&self, img: &mut RgbaImage) {
        for &(x, y) in &self.members {
            img.get_pixel_mut(x, y)[3] = 0;
        }
    }
}

/// An island pixel counts as shown when the picture holds a colour within
/// this RGB distance of it, here or one pixel away.
const SEEN_DISTANCE: f32 = 40.0;
/// Islands of which the picture shows less than this share are unseen.
pub(crate) const MIN_SEEN: f32 = 0.25;

/// The islands of `layer` that `source` does not show: fewer than
/// `MIN_SEEN` of their opaque pixels (all of their pixels when none is
/// opaque) have their colour in the picture. An accessory drawn on top of
/// another part (headwear over the bangs) is visible at rest wherever it
/// lies, so an island of it the picture lacks was hallucinated, or belongs
/// behind something and would be drawn in front of it.
pub(crate) fn unseen_islands(layer: &RgbaImage, source: &RgbaImage) -> Vec<Island> {
    let (w, h) = layer.dimensions();
    let mut seen_label = vec![false; (w as usize) * (h as usize)];
    let mut out = Vec::new();
    let index = |x: u32, y: u32| (y as usize) * (w as usize) + x as usize;
    for (sx, sy, p) in layer.enumerate_pixels() {
        if p[3] == 0 || seen_label[index(sx, sy)] {
            continue;
        }
        // Flood the island.
        let mut members = Vec::new();
        let mut stack = vec![(sx, sy)];
        seen_label[index(sx, sy)] = true;
        while let Some((x, y)) = stack.pop() {
            members.push((x, y));
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    let (nx, ny) = (i64::from(x) + dx, i64::from(y) + dy);
                    if let Some(q) = at(layer, nx, ny)
                        && q[3] > 0
                    {
                        let (nx, ny) = (nx as u32, ny as u32);
                        if !seen_label[index(nx, ny)] {
                            seen_label[index(nx, ny)] = true;
                            stack.push((nx, ny));
                        }
                    }
                }
            }
        }
        let opaque = members.iter().filter(|&&(x, y)| layer.get_pixel(x, y)[3] >= 128).count();
        let judged = |x: u32, y: u32| opaque == 0 || layer.get_pixel(x, y)[3] >= 128;
        let (mut total, mut shown) = (0usize, 0usize);
        let mut b = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);
        for &(x, y) in &members {
            let (xi, yi) = (i64::from(x), i64::from(y));
            b = (b.0.min(xi), b.1.min(yi), b.2.max(xi + 1), b.3.max(yi + 1));
            if !judged(x, y) {
                continue;
            }
            total += 1;
            let c = rgb(layer.get_pixel(x, y));
            let near = (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (dx, dy))).any(|(dx, dy)| {
                at(source, xi + dx, yi + dy)
                    .filter(|s| s[3] >= SHOWN)
                    .is_some_and(|s| dot(sub(rgb(s), c), sub(rgb(s), c)) < SEEN_DISTANCE * SEEN_DISTANCE)
            });
            shown += usize::from(near);
        }
        let seen = shown as f32 / total.max(1) as f32;
        if seen < MIN_SEEN {
            out.push(Island { bbox: b, pixels: members.len(), seen, members });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const SKIN: [u8; 3] = [250, 225, 210];
    const MARK: [u8; 3] = [150, 60, 60];

    fn fill(w: u32, h: u32, c: [u8; 3]) -> RgbaImage {
        RgbaImage::from_pixel(w, h, Rgba([c[0], c[1], c[2], 255]))
    }

    fn disc(img: &mut RgbaImage, cx: f32, cy: f32, r: f32, c: [u8; 4]) {
        let (w, h) = img.dimensions();
        for y in 0..h {
            for x in 0..w {
                let (dx, dy) = (x as f32 + 0.5 - cx, y as f32 + 0.5 - cy);
                if dx * dx + dy * dy <= r * r {
                    img.put_pixel(x, y, Rgba(c));
                }
            }
        }
    }

    /// A picture with a small nose mark on skin, and a See-through style
    /// nose layer: the mark inside an opaque, slightly darker skin disc with
    /// a dark rim.
    fn nose_scene(shift: (u32, u32)) -> (RgbaImage, RgbaImage, RgbaImage) {
        let face = fill(64, 64, SKIN);
        let mut source = fill(64, 64, SKIN);
        let mark = |img: &mut RgbaImage, ox: u32, oy: u32| {
            for y in 30..34 {
                for x in 33..35 {
                    img.put_pixel(x + ox, y + oy, Rgba([MARK[0], MARK[1], MARK[2], 255]));
                }
            }
        };
        mark(&mut source, shift.0, shift.1);
        let mut nose = RgbaImage::new(64, 64);
        disc(&mut nose, 32.0, 32.0, 12.0, [120, 100, 95, 255]); // the rim
        disc(&mut nose, 32.0, 32.0, 10.0, [235, 205, 190, 255]); // the skin disc
        mark(&mut nose, 0, 0);
        (nose, face, source)
    }

    #[test]
    fn a_skin_disc_fades_and_the_mark_stays() {
        let (mut nose, face, source) = nose_scene((0, 0));
        let m = matte_feature(&mut nose, &face, &source, &[]);
        let Matte::Cleaned { kept, shift } = m else { panic!("{m:?}") };
        assert_eq!(shift, (0, 0));
        assert!(kept < 0.2, "kept {kept}");
        assert_eq!(nose.get_pixel(33, 31)[3], 255, "the mark stays");
        assert_eq!(nose.get_pixel(25, 32)[3], 0, "the disc goes");
        assert_eq!(nose.get_pixel(20, 32)[3], 0, "the rim goes");
    }

    #[test]
    fn a_layer_a_few_pixels_off_the_picture_still_keeps_its_mark() {
        let (mut nose, face, source) = nose_scene((2, 1));
        let m = matte_feature(&mut nose, &face, &source, &[]);
        assert!(matches!(m, Matte::Cleaned { shift: (2, 1), .. }), "{m:?}");
        assert_eq!(nose.get_pixel(33, 31)[3], 255);
        assert_eq!(nose.get_pixel(25, 32)[3], 0);
    }

    #[test]
    fn shading_the_picture_shows_keeps_part_of_its_opacity() {
        let face = fill(40, 40, SKIN);
        let mut source = face.clone();
        // The picture: half-strength shading of the layer's colour.
        disc(&mut source, 20.0, 20.0, 8.0, [230, 195, 180, 255]);
        let mut nose = RgbaImage::new(40, 40);
        disc(&mut nose, 20.0, 20.0, 8.0, [210, 165, 150, 255]);
        matte_feature(&mut nose, &face, &source, &[]);
        let a = nose.get_pixel(20, 20)[3];
        assert!((115..=140).contains(&a), "alpha {a}");
    }

    #[test]
    fn guarded_and_unbacked_pixels_keep_their_alpha() {
        let (mut nose, face, source) = nose_scene((0, 0));
        let mut guard = vec![0u8; 64 * 64];
        for x in 0..32 {
            guard[32 * 64 + x] = 255;
        }
        let mut face = face;
        face.put_pixel(40, 32, Rgba([0, 0, 0, 0]));
        matte_feature(&mut nose, &face, &source, &guard);
        assert_eq!(nose.get_pixel(25, 32)[3], 255, "under the guard");
        assert_eq!(nose.get_pixel(40, 32)[3], 255, "no face under it");
        assert_eq!(nose.get_pixel(25, 33)[3], 0);
    }

    #[test]
    fn a_feature_the_picture_lacks_entirely_is_kept() {
        let face = fill(40, 40, SKIN);
        let mut mouth = RgbaImage::new(40, 40);
        disc(&mut mouth, 20.0, 20.0, 6.0, [160, 60, 60, 255]);
        let before = mouth.clone();
        let m = matte_feature(&mut mouth, &face, &face, &[]);
        assert!(matches!(m, Matte::Unseen { .. }), "{m:?}");
        assert_eq!(mouth, before);
    }

    #[test]
    fn a_feature_too_small_to_compare_is_left_alone() {
        let face = fill(20, 20, SKIN);
        let mut nose = RgbaImage::new(20, 20);
        disc(&mut nose, 10.0, 10.0, 2.0, [100, 80, 80, 255]);
        let before = nose.clone();
        let m = matte_feature(&mut nose, &face, &face, &[]);
        assert!(matches!(m, Matte::TooSmall { side: 4 }), "{m:?}");
        assert_eq!(nose, before);
    }

    #[test]
    fn an_island_the_picture_lacks_is_unseen() {
        let mut source = fill(80, 40, [255, 255, 255]);
        disc(&mut source, 20.0, 20.0, 10.0, [200, 60, 60, 255]); // a real ribbon
        let mut wear = RgbaImage::new(80, 40);
        disc(&mut wear, 20.0, 20.0, 10.0, [205, 62, 58, 255]);
        disc(&mut wear, 60.0, 20.0, 8.0, [150, 150, 150, 255]); // grey, over white
        let unseen = unseen_islands(&wear, &source);
        assert_eq!(unseen.len(), 1, "{unseen:?}");
        let island = &unseen[0];
        assert!(island.bbox.0 >= 50 && island.seen < 0.05, "{island:?}");
        island.erase(&mut wear);
        assert_eq!(wear.get_pixel(60, 20)[3], 0);
        assert_eq!(wear.get_pixel(20, 20)[3], 255);
    }
}

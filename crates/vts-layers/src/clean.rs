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
//! - [`clean_accessory`] keeps the parts of an accessory layer the picture
//!   shows and erases the rest.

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
/// A cleaned feature with fewer than `KEPT_MIN_PX` pixels left at alpha
/// `KEPT_ALPHA` or more is one the picture does not show; it is left as it
/// was.
const KEPT_ALPHA: u8 = 24;
const KEPT_MIN_PX: usize = 4;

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
    /// No pixel of the feature lies uncovered on opaque face, so the
    /// picture cannot show it; left as it was.
    Covered,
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
    let paint = |x: i64, y: i64| at(feature, x, y).is_some_and(|n| n[3] >= 13);
    if !(y0..y1).any(|y| (x0..x1).any(|x| paint(x, y) && usable(x, y))) {
        return Matte::Covered;
    }

    // Align: the shift whose picture best matches the feature over the face,
    // compared by the colour step from each pixel to its right and lower
    // neighbour rather than by colour. A smooth shading of the face, or a
    // flat fill the picture lacks (a skin disc), steps alike at every shift,
    // so only edges the picture shares (the mark's) pick the shift; compared
    // by colour, a disc painted in the face's shading matched the darker
    // face a few pixels over better than the small mark matched itself.
    let over = |x: i64, y: i64| -> Option<[f32; 3]> {
        let (n, f) = (at(feature, x, y)?, at(face, x, y)?);
        let a = f32::from(n[3]) / 255.0;
        Some([0, 1, 2].map(|i| rgb(n)[i] * a + rgb(f)[i] * (1.0 - a)))
    };
    let shown = |x: i64, y: i64| at(source, x, y).filter(|s| s[3] >= SHOWN).map(rgb);
    let mut best = (f32::INFINITY, (0, 0));
    for sy in -MAX_SHIFT..=MAX_SHIFT {
        for sx in -MAX_SHIFT..=MAX_SHIFT {
            let mut err = 0.0;
            for y in y0..y1 {
                for x in x0..x1 {
                    if !paint(x, y) || !usable(x, y) {
                        continue;
                    }
                    for (dx, dy) in [(1, 0), (0, 1)] {
                        if !usable(x + dx, y + dy) {
                            continue;
                        }
                        let (Some(c0), Some(c1)) = (over(x, y), over(x + dx, y + dy)) else { continue };
                        // A step the picture cannot show (off it, or on its
                        // transparent letterbox) costs the most a step can.
                        let (Some(s0), Some(s1)) = (shown(x + sx, y + sy), shown(x + sx + dx, y + sy + dy)) else {
                            err += 3.0 * 510.0;
                            continue;
                        };
                        err += (0..3).map(|i| ((c1[i] - c0[i]) - (s1[i] - s0[i])).abs()).sum::<f32>();
                    }
                }
            }
            // Ties go to the smaller shift.
            let closer = sx * sx + sy * sy < best.1.0 * best.1.0 + best.1.1 * best.1.1;
            if err < best.0 || (err == best.0 && closer) {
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
    // Reverted only when the picture explains next to nothing of it (a few
    // stray pixels): such a feature is covered there, or the layer is off.
    // A soft nose the picture shows faintly keeps its faint alpha (reverting
    // whenever nothing stayed at alpha 128 put the opaque disc back).
    let left = feature.pixels().filter(|p| p[3] >= KEPT_ALPHA).count();
    if left < KEPT_MIN_PX {
        *feature = original;
        return Matte::Unseen { kept };
    }
    Matte::Cleaned { kept, shift: (sx, sy) }
}

/// What [`clean_accessory`] did to one island of an accessory layer
/// (8-connected pixels with any alpha).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct IslandNote {
    /// Source pixels `(x0, y0, x1, y1)`, ends exclusive.
    pub bbox: (i64, i64, i64, i64),
    /// How many pixels it had.
    pub pixels: usize,
    /// The share of its judged pixels (opaque, not under the guard) whose
    /// colour the picture shows there, at the island's best alignment.
    pub seen: f32,
    /// The whole island was erased.
    pub dropped: bool,
    /// How many of its pixels were erased (all of them when dropped).
    pub erased: usize,
}

/// An island pixel counts as shown when the picture holds a colour within
/// this RGB distance of it, here or one pixel away (after the island's
/// alignment).
const SEEN_DISTANCE: f32 = 40.0;
/// Islands of which the picture shows less than this share, ...
pub(crate) const MIN_SEEN: f32 = 0.25;
/// ... and no solid block of shown pixels (every pixel within this many of
/// one shown), are dropped whole: what little matches is speckle or a thin
/// coincidence along another part's edge, not a visible piece of it.
const SOLID: i64 = 2;
/// A connected run of an island's unshown pixels at least this big is
/// erased; smaller ones are colour noise or a missed rim and stay.
const HIDDEN_MIN_PX: usize = 16;
/// A translucent pixel goes with erased pixels this near unless kept
/// pixels are as near.
const FRINGE: i64 = 2;

/// Cleans an accessory layer (headwear, earwear) against `source`: keeps
/// the parts of each island the picture shows and erases the rest. See-
/// through paints accessories whole, hidden parts included, but the rig
/// draws headwear over the bangs and earwear in the face, so a part the
/// picture does not show was either hallucinated or lies behind something
/// it would now be drawn in front of. Only opaque pixels (alpha >= 128) not
/// under `guard` (an alpha per pixel of what the rig draws above the
/// accessory; empty for none) are judged: a translucent pixel's straight
/// colour is not what the picture shows, and a guarded one may be hidden
/// there rightly. Each island is first aligned to the picture by the shift
/// within ±`MAX_SHIFT` that shows most of it (the layers sit a few pixels
/// off the picture, which a thin accessory would not survive). An island
/// with no judged pixel is left as it is. One the picture shows under
/// `MIN_SEEN` of, with no solid shown block, is dropped whole; otherwise
/// each connected run of at least `HIDDEN_MIN_PX` unshown judged pixels is
/// erased, with the translucent fringe nearer to it than to what stays.
/// Returns a note per island that lost any pixel.
pub(crate) fn clean_accessory(layer: &mut RgbaImage, source: &RgbaImage, guard: &[u8]) -> Vec<IslandNote> {
    let (w, h) = layer.dimensions();
    let index = |x: i64, y: i64| (y as usize) * (w as usize) + x as usize;
    let inside = |x: i64, y: i64| x >= 0 && y >= 0 && x < i64::from(w) && y < i64::from(h);
    let guarded = |x: i64, y: i64| guard.get(index(x, y)).is_some_and(|&g| g >= GUARD_ALPHA);
    let mut labelled = vec![false; (w as usize) * (h as usize)];
    let mut notes = Vec::new();
    for sy in 0..i64::from(h) {
        for sx in 0..i64::from(w) {
            if labelled[index(sx, sy)] || layer.get_pixel(sx as u32, sy as u32)[3] == 0 {
                continue;
            }
            let members = flood(layer, &mut labelled, (sx, sy), |p| p[3] > 0);
            let judged: Vec<(i64, i64)> = members
                .iter()
                .copied()
                .filter(|&(x, y)| layer.get_pixel(x as u32, y as u32)[3] >= 128 && !guarded(x, y))
                .collect();
            if judged.is_empty() {
                continue;
            }
            let shown_at = |x: i64, y: i64, (ox, oy): (i64, i64)| {
                let c = rgb(layer.get_pixel(x as u32, y as u32));
                (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (dx, dy))).any(|(dx, dy)| {
                    at(source, x + ox + dx, y + oy + dy)
                        .filter(|s| s[3] >= SHOWN)
                        .is_some_and(|s| dot(sub(rgb(s), c), sub(rgb(s), c)) < SEEN_DISTANCE * SEEN_DISTANCE)
                })
            };
            // Align: the shift that shows the most, the smallest on a tie.
            let mut best = (0usize, (0i64, 0i64));
            for oy in -MAX_SHIFT..=MAX_SHIFT {
                for ox in -MAX_SHIFT..=MAX_SHIFT {
                    let n = judged.iter().filter(|&&(x, y)| shown_at(x, y, (ox, oy))).count();
                    let closer = ox * ox + oy * oy < best.1.0 * best.1.0 + best.1.1 * best.1.1;
                    if n > best.0 || (n == best.0 && closer) {
                        best = (n, (ox, oy));
                    }
                }
            }
            let mut state = vec![0u8; members.len()]; // 0 other, 1 shown, 2 hidden
            let slot: std::collections::HashMap<(i64, i64), usize> =
                members.iter().enumerate().map(|(k, &p)| (p, k)).collect();
            for &(x, y) in &judged {
                state[slot[&(x, y)]] = if shown_at(x, y, best.1) { 1 } else { 2 };
            }
            let seen = best.0 as f32 / judged.len() as f32;
            let is = |x: i64, y: i64, v: u8| slot.get(&(x, y)).is_some_and(|&k| state[k] == v);
            let solid = judged
                .iter()
                .any(|&(x, y)| (-SOLID..=SOLID).all(|dy| (-SOLID..=SOLID).all(|dx| is(x + dx, y + dy, 1))));
            let bbox = members.iter().fold((i64::MAX, i64::MAX, i64::MIN, i64::MIN), |b, &(x, y)| {
                (b.0.min(x), b.1.min(y), b.2.max(x + 1), b.3.max(y + 1))
            });
            if seen < MIN_SEEN && !solid {
                for &(x, y) in &members {
                    layer.get_pixel_mut(x as u32, y as u32)[3] = 0;
                }
                notes.push(IslandNote { bbox, pixels: members.len(), seen, dropped: true, erased: members.len() });
                continue;
            }
            // The unshown runs big enough to erase.
            let mut erase = vec![false; members.len()];
            let mut visited = vec![false; members.len()];
            for &(x, y) in &judged {
                let k = slot[&(x, y)];
                if state[k] != 2 || visited[k] {
                    continue;
                }
                let mut run = vec![k];
                let mut stack = vec![(x, y)];
                visited[k] = true;
                while let Some((cx, cy)) = stack.pop() {
                    for (dx, dy) in (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (dx, dy))) {
                        if let Some(&n) = slot.get(&(cx + dx, cy + dy))
                            && state[n] == 2
                            && !visited[n]
                        {
                            visited[n] = true;
                            run.push(n);
                            stack.push(members[n]);
                        }
                    }
                }
                if run.len() >= HIDDEN_MIN_PX {
                    run.into_iter().for_each(|n| erase[n] = true);
                }
            }
            // Translucent fringe: goes with the erased pixels near it unless
            // kept opaque or guarded pixels are as near.
            let near = |x: i64, y: i64, keep: bool| {
                (-FRINGE..=FRINGE).any(|dy| {
                    (-FRINGE..=FRINGE).any(|dx| {
                        let (nx, ny) = (x + dx, y + dy);
                        inside(nx, ny)
                            && slot.get(&(nx, ny)).is_some_and(|&n| {
                                let opaque = layer.get_pixel(nx as u32, ny as u32)[3] >= 128;
                                if keep { opaque && !erase[n] } else { erase[n] }
                            })
                    })
                })
            };
            let fringe: Vec<usize> = members
                .iter()
                .enumerate()
                .filter(|&(k, &(x, y))| {
                    !erase[k] && layer.get_pixel(x as u32, y as u32)[3] < 128 && near(x, y, false) && !near(x, y, true)
                })
                .map(|(k, _)| k)
                .collect();
            fringe.into_iter().for_each(|k| erase[k] = true);
            let erased = erase.iter().filter(|&&e| e).count();
            if erased == 0 {
                continue;
            }
            for (k, &(x, y)) in members.iter().enumerate() {
                if erase[k] {
                    layer.get_pixel_mut(x as u32, y as u32)[3] = 0;
                }
            }
            notes.push(IslandNote { bbox, pixels: members.len(), seen, dropped: false, erased });
        }
    }
    notes
}

/// The 8-connected pixels around `start` that pass `keep`, marking them in
/// `labelled` (row by row over the image).
fn flood(
    img: &RgbaImage,
    labelled: &mut [bool],
    start: (i64, i64),
    keep: impl Fn(&Rgba<u8>) -> bool,
) -> Vec<(i64, i64)> {
    let w = i64::from(img.width());
    let mut members = Vec::new();
    let mut stack = vec![start];
    labelled[(start.1 * w + start.0) as usize] = true;
    while let Some((x, y)) = stack.pop() {
        members.push((x, y));
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (nx, ny) = (x + dx, y + dy);
                if let Some(q) = at(img, nx, ny)
                    && keep(q)
                    && !labelled[(ny * w + nx) as usize]
                {
                    labelled[(ny * w + nx) as usize] = true;
                    stack.push((nx, ny));
                }
            }
        }
    }
    members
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
    fn a_shaded_face_does_not_pull_the_alignment_off_the_mark() {
        // The face darkens to the right by 2 levels a pixel and the picture
        // sits on the layers (shift 0). The skin disc is painted in the
        // shading just right of the mark, with a dark rim; neither is in the
        // picture. Compared colour for colour, the disc matched the face 3 px
        // to the right better, which outweighed the small mark: the shift
        // went to (3, -3) (the -3 from breaking ties toward the first shift
        // tried) and the mark was erased to alpha 25.
        let face = RgbaImage::from_fn(64, 64, |x, _| {
            let d = (2 * x) as u8;
            Rgba([SKIN[0] - d, SKIN[1] - d, SKIN[2] - d, 255])
        });
        let mut source = face.clone();
        let mark = |img: &mut RgbaImage| {
            for y in 30..34 {
                for x in 33..35 {
                    img.put_pixel(x, y, Rgba([MARK[0], MARK[1], MARK[2], 255]));
                }
            }
        };
        mark(&mut source);
        let mut nose = RgbaImage::new(64, 64);
        disc(&mut nose, 32.0, 32.0, 12.0, [120, 100, 95, 255]);
        disc(&mut nose, 32.0, 32.0, 10.0, face.get_pixel(36, 32).0);
        mark(&mut nose);
        let m = matte_feature(&mut nose, &face, &source, &[]);
        assert!(matches!(m, Matte::Cleaned { shift: (0, 0), .. }), "{m:?}");
        assert_eq!(nose.get_pixel(33, 31)[3], 255, "the mark stays");
        assert!(nose.get_pixel(22, 32)[3] < KEPT_ALPHA, "the rim goes (to a trace the shading explains)");
    }

    #[test]
    fn a_soft_nose_the_picture_shows_faintly_is_kept_faint() {
        // The picture shows the nose at a third of its strength: every pixel
        // re-derives to about alpha 85, under 128, which reverted the whole
        // cleanup to the opaque disc.
        let face = fill(40, 40, SKIN);
        let mut source = face.clone();
        disc(&mut source, 20.0, 20.0, 6.0, [217, 168, 157, 255]);
        let mut nose = RgbaImage::new(40, 40);
        disc(&mut nose, 20.0, 20.0, 6.0, [150, 55, 50, 255]);
        let m = matte_feature(&mut nose, &face, &source, &[]);
        assert!(matches!(m, Matte::Cleaned { .. }), "{m:?}");
        let a = nose.get_pixel(20, 20)[3];
        assert!((70..=100).contains(&a), "alpha {a}");
    }

    #[test]
    fn a_feature_wholly_under_a_guard_is_covered_not_cleaned() {
        let (mut nose, face, source) = nose_scene((0, 0));
        let before = nose.clone();
        let m = matte_feature(&mut nose, &face, &source, &vec![255; 64 * 64]);
        assert_eq!(m, Matte::Covered);
        assert_eq!(nose, before);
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

    fn rect(img: &mut RgbaImage, x0: u32, y0: u32, x1: u32, y1: u32, c: [u8; 4]) {
        for y in y0..y1 {
            for x in x0..x1 {
                img.put_pixel(x, y, Rgba(c));
            }
        }
    }

    #[test]
    fn an_island_the_picture_lacks_is_dropped() {
        let mut source = fill(80, 40, [255, 255, 255]);
        disc(&mut source, 20.0, 20.0, 10.0, [200, 60, 60, 255]); // a real ribbon
        let mut wear = RgbaImage::new(80, 40);
        disc(&mut wear, 20.0, 20.0, 10.0, [205, 62, 58, 255]);
        disc(&mut wear, 60.0, 20.0, 8.0, [150, 150, 150, 255]); // grey, over white
        let notes = clean_accessory(&mut wear, &source, &[]);
        assert_eq!(notes.len(), 1, "{notes:?}");
        assert!(notes[0].dropped && notes[0].bbox.0 >= 50 && notes[0].seen < 0.05, "{notes:?}");
        assert_eq!(wear.get_pixel(60, 20)[3], 0);
        assert_eq!(wear.get_pixel(20, 20)[3], 255);
    }

    #[test]
    fn a_mostly_hidden_accessory_keeps_its_visible_part_and_loses_the_rest() {
        // A hairband painted whole (See-through paints accessories amodally);
        // in the picture the bangs hide all of it but its left 18 %.
        let mut source = fill(160, 40, [60, 50, 70]);
        rect(&mut source, 20, 10, 42, 18, [230, 40, 60, 255]);
        let mut band = RgbaImage::new(160, 40);
        rect(&mut band, 20, 10, 140, 18, [230, 40, 60, 255]);
        let notes = clean_accessory(&mut band, &source, &[]);
        assert_eq!(notes.len(), 1, "{notes:?}");
        assert!(!notes[0].dropped && notes[0].erased > 0, "{notes:?}");
        assert_eq!(band.get_pixel(30, 14)[3], 255, "the end the picture shows stays");
        assert_eq!(band.get_pixel(100, 14)[3], 0, "the part behind the bangs, drawn over them, goes");
        // Seen 30 %, the band's hidden 70 % still goes rather than staying
        // drawn over the bangs.
        let mut source = fill(160, 40, [60, 50, 70]);
        rect(&mut source, 20, 10, 56, 18, [230, 40, 60, 255]);
        let mut band = RgbaImage::new(160, 40);
        rect(&mut band, 20, 10, 140, 18, [230, 40, 60, 255]);
        clean_accessory(&mut band, &source, &[]);
        assert_eq!((band.get_pixel(50, 14)[3], band.get_pixel(120, 14)[3]), (255, 0));
    }

    #[test]
    fn earwear_hidden_by_hair_is_not_judged_there() {
        // An earring mostly under the side hair: the hair drawn above it in
        // the rig (the guard) covers 80 %, and the picture shows the rest.
        let mut source = fill(60, 60, [40, 30, 30]);
        rect(&mut source, 20, 44, 30, 52, [240, 200, 60, 255]);
        let mut ring = RgbaImage::new(60, 60);
        rect(&mut ring, 20, 12, 30, 52, [240, 200, 60, 255]);
        let mut guard = vec![0u8; 60 * 60];
        for y in 0..44 {
            for x in 0..60 {
                guard[y * 60 + x] = 255;
            }
        }
        let notes = clean_accessory(&mut ring, &source, &guard);
        assert!(notes.iter().all(|n| !n.dropped && n.erased == 0), "{notes:?}");
        assert_eq!((ring.get_pixel(25, 20)[3], ring.get_pixel(25, 48)[3]), (255, 255));
    }

    #[test]
    fn a_thin_accessory_a_few_pixels_off_the_picture_is_kept() {
        // A 2 px hairpin the layer has 3 px left of where the picture shows it.
        let mut source = fill(60, 60, [40, 30, 30]);
        rect(&mut source, 33, 10, 35, 50, [250, 220, 90, 255]);
        let mut pin = RgbaImage::new(60, 60);
        rect(&mut pin, 30, 10, 32, 50, [250, 220, 90, 255]);
        let notes = clean_accessory(&mut pin, &source, &[]);
        assert!(notes.iter().all(|n| !n.dropped && n.erased == 0), "{notes:?}");
        assert_eq!(pin.get_pixel(31, 30)[3], 255);
    }

    #[test]
    fn a_translucent_accessory_is_not_judged_by_its_straight_colour() {
        // A sheer ribbon (alpha 90) over dark hair: the picture shows the
        // blend, far from the ribbon's straight colour.
        let source = fill(60, 60, [40, 30, 30]);
        let mut veil = RgbaImage::new(60, 60);
        rect(&mut veil, 10, 10, 50, 30, [250, 250, 255, 90]);
        let before = veil.clone();
        let notes = clean_accessory(&mut veil, &source, &[]);
        assert!(notes.iter().all(|n| !n.dropped && n.erased == 0), "{notes:?}");
        assert_eq!(veil, before);
    }
}

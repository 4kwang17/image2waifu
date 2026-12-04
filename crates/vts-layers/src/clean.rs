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
//! - [`clean_accessory`] keeps the parts of an accessory layer (headwear,
//!   earwear, glasses) the picture shows and erases the rest.
//! - [`matte_lens`] re-derives the alpha of the translucent lenses of a
//!   glasses layer from the picture over the parts beneath them, as
//!   [`matte_feature`] does over the face.

use image::{Rgba, RgbaImage};

use crate::ops::{Rect, over_pixel};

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
            let a = (f32::from(n[3]) / 255.0).min(explained_opacity(rgb(&n), f, source, x + sx, y + sy));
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

/// The opacity `a` at which paint of colour `n` over colour `f` best
/// explains the picture at `(x, y)` (already aligned) or one pixel away,
/// `S ≈ a·n + (1 − a)·f`, scaled down where `n` and `f` are too alike for
/// the picture to tell (`UNSURE`, ramping in over `UNSURE_RAMP`). A
/// neighbour counts only with a colour near the line from `f` through `n`.
fn explained_opacity(n: [f32; 3], f: [f32; 3], source: &RgbaImage, x: i64, y: i64) -> f32 {
    let (explained, sure) = explained_and_sure(n, f, source, x, y);
    explained * sure
}

/// [`explained_opacity`]'s two factors: the opacity the picture explains,
/// and how sure it can be (0 where `n` and `f` are too alike to tell, 1
/// from `UNSURE + UNSURE_RAMP` apart).
fn explained_and_sure(n: [f32; 3], f: [f32; 3], source: &RgbaImage, x: i64, y: i64) -> (f32, f32) {
    let d = sub(n, f);
    let len = dot(d, d).sqrt();
    let sure = ((len - UNSURE) / UNSURE_RAMP).clamp(0.0, 1.0);
    if sure <= 0.0 {
        return (0.0, 0.0);
    }
    let mut explained = 0.0f32;
    for dy in -REACH..=REACH {
        for dx in -REACH..=REACH {
            if dx * dx + dy * dy > REACH * REACH {
                continue;
            }
            let Some(s) = at(source, x + dx, y + dy).filter(|s| s[3] >= SHOWN) else {
                continue;
            };
            let e = sub(rgb(s), f);
            let t = (dot(e, d) / (len * len)).clamp(0.0, 1.0);
            // A neighbour explains the pixel only with a colour like the
            // feature's: a dark stroke next to a skin disc must not keep the
            // disc's pixel beside it.
            let miss = sub(e, d.map(|c| c * t));
            let near = dx == 0 && dy == 0 || dot(miss, miss).sqrt() <= NEIGHBOUR_MISS * dot(e, e).sqrt() + 8.0;
            if near {
                explained = explained.max(t);
            }
        }
    }
    (explained, sure)
}

/// A nose mark lies in a band along the face's middle: from the height
/// between the eyes' centres down to the mouth's centre, within this share
/// of the distance between the eyes' centres of the line joining the two
/// (so a tilted or turned head moves the band with it) ...
const NOSE_BAND: f32 = 0.3;
/// ... or, with no mouth, down to this many eye distances below the eyes.
const NOSE_DEPTH: f32 = 0.9;
/// A nose layer with more than this share of its alpha mass outside the
/// band holds more than its mark: See-through drew the kemonomimi sample's
/// nose as a copy of the whole face's skin, outline and forehead included,
/// 99 % of it outside the band (the silver and sample sets' noses lie wholly
/// inside it). Slid by the nose's turn, that copy drew a second chin line
/// beside the face's own.
const NOSE_SPILL: f32 = 0.25;
/// Nose paint within this RGB distance of the opaque face beneath it is the
/// face's skin, not the mark.
const FACE_ALIKE: f32 = 16.0;
/// Of the pieces of mark left in the band, those with under this share of
/// the largest one's alpha mass are specks, not the mark.
const MARK_SPECK: f32 = 0.25;

/// What [`confine_nose`] did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Confined {
    /// The band's box `(x0, y0, x1, y1)`, ends exclusive.
    pub band: (i64, i64, i64, i64),
    /// The share of the nose's alpha mass that lay outside the band.
    pub outside: f32,
    /// The share of the nose's alpha mass merged into the face.
    pub merged: f32,
    /// Pixels of mark left in the nose at alpha `KEPT_ALPHA` or more.
    pub kept_px: usize,
}

/// Confines a nose layer that holds more than its mark to the mark, when
/// most of its paint lies outside the band where a nose can be (see
/// `NOSE_BAND`): everything but the pieces of mark inside the band (paint
/// unlike the face beneath it, not hidden under `guard`, the alpha of the
/// parts drawn above, and not reaching the band's edge) is composited onto
/// `face`, the layer drawn right beneath the nose, so the layers look the
/// same at rest and that paint turns with the face instead of sliding over
/// it with the nose. `eyes` and `mouth` are the boxes of those layers;
/// `None` when the nose is left as it was. All images share one size.
pub(crate) fn confine_nose(
    nose: &mut RgbaImage,
    face: &mut RgbaImage,
    eyes: [Rect; 2],
    mouth: Option<Rect>,
    guard: &[u8],
) -> Option<Confined> {
    let (cl, cr) = ((eyes[0].center_x(), eyes[0].center_y()), (eyes[1].center_x(), eyes[1].center_y()));
    let span = ((cl.0 - cr.0).powi(2) + (cl.1 - cr.1).powi(2)).sqrt();
    let top = ((cl.0 + cr.0) / 2.0, (cl.1 + cr.1) / 2.0);
    let bottom = mouth.map_or((top.0, top.1 + NOSE_DEPTH * span), |m| (m.center_x(), m.center_y()));
    if span < 1.0 || bottom.1 <= top.1 {
        return None;
    }
    let half = NOSE_BAND * span;
    let in_band = |x: i64, y: i64| {
        let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
        if py < top.1 || py >= bottom.1 {
            return false;
        }
        let t = (py - top.1) / (bottom.1 - top.1);
        (px - (top.0 + t * (bottom.0 - top.0))).abs() <= half
    };

    let (w, h) = (i64::from(nose.width()), i64::from(nose.height()));
    let (mut total, mut outside) = (0.0f64, 0.0f64);
    for (x, y, p) in nose.enumerate_pixels() {
        let a = f64::from(p[3]);
        total += a;
        if !in_band(x.into(), y.into()) {
            outside += a;
        }
    }
    if total <= 0.0 || outside / total <= f64::from(NOSE_SPILL) {
        return None;
    }

    // The mark: band paint unlike the face beneath and not hidden at rest.
    let idx = |x: i64, y: i64| (y * w + x) as usize;
    let mark = |x: i64, y: i64| -> bool {
        let Some(n) = at(nose, x, y).filter(|n| n[3] > 0) else { return false };
        if !in_band(x, y) || guard.get(idx(x, y)).is_some_and(|&g| g >= GUARD_ALPHA) {
            return false;
        }
        let f = at(face, x, y).expect("same size");
        let d = sub(rgb(n), rgb(f));
        !(f[3] >= FACE_OPAQUE && dot(d, d).sqrt() < FACE_ALIKE)
    };
    // Its pieces (8-connected); one reaching the band's edge is paint that
    // runs on past where a nose can be.
    let mut seen = vec![false; (w * h) as usize];
    let mut pieces: Vec<(f64, Vec<(i64, i64)>)> = Vec::new();
    for y in 0..h {
        for x in 0..w {
            if seen[idx(x, y)] || !mark(x, y) {
                continue;
            }
            seen[idx(x, y)] = true;
            let (mut stack, mut members, mut mass, mut edge) = (vec![(x, y)], Vec::new(), 0.0f64, false);
            while let Some((px, py)) = stack.pop() {
                members.push((px, py));
                mass += f64::from(nose.get_pixel(px as u32, py as u32)[3]);
                for (dx, dy) in [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)] {
                    let (nx, ny) = (px + dx, py + dy);
                    if !(0..w).contains(&nx) || !(0..h).contains(&ny) || !in_band(nx, ny) {
                        edge = true;
                        continue;
                    }
                    if !seen[idx(nx, ny)] && mark(nx, ny) {
                        seen[idx(nx, ny)] = true;
                        stack.push((nx, ny));
                    }
                }
            }
            if !edge {
                pieces.push((mass, members));
            }
        }
    }
    let largest = pieces.iter().map(|(m, _)| *m).fold(0.0, f64::max);
    let mut keep = vec![false; (w * h) as usize];
    for (mass, members) in &pieces {
        if *mass >= f64::from(MARK_SPECK) * largest {
            for &(x, y) in members {
                keep[idx(x, y)] = true;
            }
        }
    }

    // Everything else goes onto the face, composited as it was drawn.
    let mut merged = 0.0f64;
    for y in 0..h {
        for x in 0..w {
            let n = *nose.get_pixel(x as u32, y as u32);
            if n[3] == 0 || keep[idx(x, y)] {
                continue;
            }
            merged += f64::from(n[3]);
            over_pixel(face.get_pixel_mut(x as u32, y as u32), &n);
            nose.get_pixel_mut(x as u32, y as u32)[3] = 0;
        }
    }
    let band = (
        (top.0.min(bottom.0) - half).floor() as i64,
        top.1.floor() as i64,
        (top.0.max(bottom.0) + half).ceil() as i64,
        bottom.1.ceil() as i64,
    );
    Some(Confined {
        band,
        outside: (outside / total) as f32,
        merged: (merged / total) as f32,
        kept_px: nose.pixels().filter(|p| p[3] >= KEPT_ALPHA).count(),
    })
}

/// A decomposition can lose part of an accessory: See-through drew the
/// kemonomimi sample's bow up to a straight cut, its outer third in no
/// layer at all. An island grows into picture pixels no layer covers whose
/// colour is within this RGB distance of a colour the picture shows of the
/// island, ...
const GROW_DISTANCE: f32 = 24.0;
/// ... when the picture shows at least this many of its opaque pixels (the
/// colours to grow by) and at least this share of them (an island the
/// picture mostly lacks is not in it: the sample's hallucinated grey strip
/// would have grown by the 87 px of the picture that happen to match it), ...
const GROW_MIN_PX: usize = 64;
const GROW_MIN_SEEN: f32 = 0.5;
/// ... and gains at least this many pixels and at most as many as its own
/// opaque ones: more is a leak into something else of its colour, and none
/// of it is taken.
const GROW_MIN_GAIN: usize = 16;
/// When one colour (16 levels a channel) makes up at least this share of
/// the picture where no layer covers it, it is a flat background, and
/// nothing grows into pixels within `SEEN_DISTANCE` of it.
const FLAT_BACKGROUND: f32 = 0.3;
/// The grown part's edge: a pixel beside it that the picture shows as at
/// least this much of its colour over what lies beyond joins it at that
/// opacity, where the two colours are at least `GROW_EDGE_CONTRAST` apart.
const GROW_EDGE_ALPHA: f32 = 0.15;
const GROW_EDGE_CONTRAST: f32 = 30.0;

/// What [`grow_accessory`] added to one island.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Grown {
    /// The grown island's box in source pixels `(x0, y0, x1, y1)`, ends
    /// exclusive.
    pub bbox: (i64, i64, i64, i64),
    /// Its opaque pixels before.
    pub pixels: usize,
    /// The pixels it gained from the picture.
    pub gained: usize,
}

const NEIGHBOURS: [(i64, i64); 8] = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)];

/// The picture's flat background colour where no layer covers it
/// (`claimed` under `SHOWN`), if it has one (`FLAT_BACKGROUND`).
fn flat_background(source: &RgbaImage, claimed: &[u8]) -> Option<[f32; 3]> {
    let mut bins: std::collections::HashMap<[u8; 3], (usize, [f64; 3])> = std::collections::HashMap::new();
    let mut total = 0usize;
    for (s, &c) in source.pixels().zip(claimed) {
        if c >= SHOWN || s[3] < SHOWN {
            continue;
        }
        total += 1;
        let bin = bins.entry([s[0] >> 4, s[1] >> 4, s[2] >> 4]).or_insert((0, [0.0; 3]));
        bin.0 += 1;
        for i in 0..3 {
            bin.1[i] += f64::from(s[i]);
        }
    }
    let (count, sum) = bins.into_values().max_by_key(|(count, _)| *count)?;
    (count as f32 >= FLAT_BACKGROUND * total as f32).then(|| sum.map(|v| (v / count as f64) as f32))
}

/// Grows each island of an accessory layer into the part of it the picture
/// shows but no layer holds: picture pixels 8-connected to the island that
/// no layer covers (`claimed`, the highest alpha of every layer, this one
/// included, row by row) and that have one of the island's colours
/// (`GROW_DISTANCE`), painted as the picture shows them, with a soft edge.
/// Returns a note per island that grew. All images share one size.
pub(crate) fn grow_accessory(layer: &mut RgbaImage, source: &RgbaImage, claimed: &[u8]) -> Vec<Grown> {
    let (w, h) = (i64::from(layer.width()), i64::from(layer.height()));
    let index = |x: i64, y: i64| (y * w + x) as usize;
    let free = |x: i64, y: i64| {
        (0..w).contains(&x) && (0..h).contains(&y) && claimed.get(index(x, y)).is_some_and(|&c| c < SHOWN)
    };
    let picture = |x: i64, y: i64| at(source, x, y).filter(|s| s[3] >= SHOWN).map(rgb);
    let apart = |a: [f32; 3], b: [f32; 3]| {
        let d = sub(a, b);
        dot(d, d).sqrt()
    };
    let background = flat_background(source, claimed);

    let mut labelled = vec![false; (w * h) as usize];
    let mut notes = Vec::new();
    for sy in 0..h {
        for sx in 0..w {
            if labelled[index(sx, sy)] || layer.get_pixel(sx as u32, sy as u32)[3] == 0 {
                continue;
            }
            let members = flood(layer, &mut labelled, (sx, sy), |p| p[3] > 0);
            // The island's colours, as far as the picture shows them.
            let (mut opaque, mut shown) = (0usize, 0usize);
            let mut bins = std::collections::HashSet::new();
            let mut palette: Vec<[f32; 3]> = Vec::new();
            for &(x, y) in &members {
                let p = layer.get_pixel(x as u32, y as u32);
                if p[3] < SHOWN {
                    continue;
                }
                opaque += 1;
                if shows(source, rgb(p), x, y, (0, 0)) {
                    shown += 1;
                    if bins.insert([p[0] >> 3, p[1] >> 3, p[2] >> 3]) {
                        palette.push(rgb(p));
                    }
                }
            }
            if shown < GROW_MIN_PX || (shown as f32) < GROW_MIN_SEEN * opaque as f32 {
                continue;
            }
            let like = |c: [f32; 3]| {
                background.is_none_or(|b| apart(c, b) > SEEN_DISTANCE)
                    && palette.iter().any(|&p| apart(c, p) <= GROW_DISTANCE)
            };
            // Ordered maps: the same picture gives the same layer every run.
            let mut taken = std::collections::BTreeMap::new();
            let mut stack = members.clone();
            'grow: while let Some((x, y)) = stack.pop() {
                for (dx, dy) in NEIGHBOURS {
                    let n = (x + dx, y + dy);
                    if !free(n.0, n.1) || taken.contains_key(&n) {
                        continue;
                    }
                    let Some(c) = picture(n.0, n.1).filter(|&c| like(c)) else { continue };
                    taken.insert(n, c);
                    stack.push(n);
                    if taken.len() > opaque {
                        break 'grow;
                    }
                }
            }
            if taken.len() < GROW_MIN_GAIN || taken.len() > opaque {
                continue;
            }
            // The soft edge, before the gain is painted: each free pixel
            // beside a gained one, as much of that one's colour as the
            // picture shows there over what lies one pixel further out.
            let mut edge: std::collections::BTreeMap<(i64, i64), (f32, [f32; 3])> = std::collections::BTreeMap::new();
            for (&(x, y), &n) in &taken {
                for (dx, dy) in NEIGHBOURS {
                    let (p, beyond) = ((x + dx, y + dy), (x + 2 * dx, y + 2 * dy));
                    if !free(p.0, p.1) || taken.contains_key(&p) || !free(beyond.0, beyond.1) {
                        continue;
                    }
                    if taken.contains_key(&beyond) {
                        continue;
                    }
                    let (Some(s), Some(b)) = (picture(p.0, p.1), picture(beyond.0, beyond.1)) else { continue };
                    let d = sub(n, b);
                    let len = dot(d, d).sqrt();
                    if len < GROW_EDGE_CONTRAST {
                        continue;
                    }
                    let t = (dot(sub(s, b), d) / (len * len)).clamp(0.0, 1.0);
                    if t >= GROW_EDGE_ALPHA && edge.get(&p).is_none_or(|(best, _)| t > *best) {
                        edge.insert(p, (t, n));
                    }
                }
            }
            let paint = |layer: &mut RgbaImage, (x, y): (i64, i64), c: [f32; 3], a: f32| {
                let alpha = ((a * 255.0).round() as u8).max(layer.get_pixel(x as u32, y as u32)[3]);
                layer.put_pixel(x as u32, y as u32, Rgba([c[0] as u8, c[1] as u8, c[2] as u8, alpha]));
            };
            // The seam: the island's own soft edge, where the gain now
            // continues it, is no edge any more (left translucent, it drew
            // a pale line down the bow where See-through had cut it). Its
            // pixels within two of a gained one take the picture's colour,
            // opaque, where the picture shows the island there.
            let mut seam = std::collections::BTreeMap::new();
            for &(x, y) in taken.keys() {
                for dy in -2..=2 {
                    for dx in -2..=2 {
                        let q = (x + dx, y + dy);
                        if taken.contains_key(&q) || at(layer, q.0, q.1).is_none_or(|p| p[3] == 0 || p[3] == 255) {
                            continue;
                        }
                        if let Some(c) = picture(q.0, q.1).filter(|&c| like(c)) {
                            seam.insert(q, c);
                        }
                    }
                }
            }
            for (&p, &c) in taken.iter().chain(&seam) {
                paint(layer, p, c, 1.0);
                labelled[index(p.0, p.1)] = true;
            }
            for (&p, &(t, c)) in &edge {
                paint(layer, p, c, t);
                labelled[index(p.0, p.1)] = true;
            }
            let bbox = members
                .iter()
                .chain(taken.keys())
                .chain(edge.keys())
                .fold((i64::MAX, i64::MAX, i64::MIN, i64::MIN), |b, &(x, y)| {
                    (b.0.min(x), b.1.min(y), b.2.max(x + 1), b.3.max(y + 1))
                });
            notes.push(Grown { bbox, pixels: opaque, gained: taken.len() });
        }
    }
    notes
}

/// An island of an accessory that the picture shows partly hidden lies
/// behind what hides it when at least this share of the opaque pixels its
/// cleanup erased are under the back hair or the parts drawn over it, ...
const BEHIND_MIN: f32 = 0.6;
/// ... and at most this share of the opaque pixels it kept are under the
/// parts drawn over the back hair (behind them, those would be hidden
/// though the picture shows them).
const BEHIND_SHOWN_MAX: f32 = 0.02;

/// The islands [`split_behind`] took out of an accessory layer.
#[derive(Debug, Clone)]
pub(crate) struct Behind {
    /// The islands with all the paint the decomposition gave them.
    pub paint: RgbaImage,
    /// Per pixel, row by row: the picture shows the island there.
    pub shown: Vec<bool>,
    pub islands: Vec<BehindIsland>,
}

/// One island [`split_behind`] moved.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct BehindIsland {
    /// Source pixels `(x0, y0, x1, y1)`, ends exclusive.
    pub bbox: (i64, i64, i64, i64),
    /// How many opaque pixels of it the picture does not show.
    pub hidden: usize,
    /// The share of those under the back hair or the parts drawn over it.
    pub covered: f32,
}

/// Takes out of `cleaned`, an accessory layer after [`clean_accessory`],
/// the islands the picture shows partly hidden behind the head: `raw` is
/// the layer before its cleanup, `above` the alpha of the parts drawn over
/// the back hair (the face, the ears, the bangs, the body) and `back` the
/// back hair's, row by row. Such an island was left with a hole where the
/// hair or an ear covers it in the picture, which opened beside that part
/// on a head turn (the kemonomimi sample's bow, behind a tuft of hair);
/// drawn behind them with all its paint it has none. `None` when no island
/// lies behind. All images share one size.
pub(crate) fn split_behind(raw: &RgbaImage, cleaned: &mut RgbaImage, above: &[u8], back: &[u8]) -> Option<Behind> {
    let (w, h) = (i64::from(raw.width()), i64::from(raw.height()));
    let index = |x: i64, y: i64| (y * w + x) as usize;
    let under = |cover: &[u8], x: i64, y: i64| cover.get(index(x, y)).is_some_and(|&a| a >= SHOWN);
    let mut labelled = vec![false; (w * h) as usize];
    let mut out = Behind { paint: RgbaImage::new(raw.width(), raw.height()), shown: Vec::new(), islands: Vec::new() };
    for sy in 0..h {
        for sx in 0..w {
            if labelled[index(sx, sy)] || raw.get_pixel(sx as u32, sy as u32)[3] == 0 {
                continue;
            }
            let members = flood(raw, &mut labelled, (sx, sy), |p| p[3] > 0);
            let opaque = |&&(x, y): &&(i64, i64)| raw.get_pixel(x as u32, y as u32)[3] >= SHOWN;
            let kept_at = |x: i64, y: i64| cleaned.get_pixel(x as u32, y as u32)[3] > 0;
            let (kept, hidden): (Vec<_>, Vec<_>) = members.iter().filter(opaque).partition(|&&(x, y)| kept_at(x, y));
            if hidden.len() < HIDDEN_MIN_PX || kept.is_empty() {
                continue;
            }
            let covered = hidden.iter().filter(|&&&(x, y)| under(above, x, y) || under(back, x, y)).count() as f32
                / hidden.len() as f32;
            let kept_under = kept.iter().filter(|&&&(x, y)| under(above, x, y)).count() as f32 / kept.len() as f32;
            if covered < BEHIND_MIN || kept_under > BEHIND_SHOWN_MAX {
                continue;
            }
            if out.shown.is_empty() {
                out.shown = vec![false; (w * h) as usize];
            }
            let bbox = members.iter().fold((i64::MAX, i64::MAX, i64::MIN, i64::MIN), |b, &(x, y)| {
                (b.0.min(x), b.1.min(y), b.2.max(x + 1), b.3.max(y + 1))
            });
            out.islands.push(BehindIsland { bbox, hidden: hidden.len(), covered });
            for &(x, y) in &members {
                let (ux, uy) = (x as u32, y as u32);
                out.paint.put_pixel(ux, uy, *raw.get_pixel(ux, uy));
                out.shown[index(x, y)] = cleaned.get_pixel(ux, uy)[3] > 0;
                cleaned.get_pixel_mut(ux, uy)[3] = 0;
            }
        }
    }
    (!out.islands.is_empty()).then_some(out)
}

/// The back hair with the islands of `behind` in it: in front of the hair
/// where the picture shows them and under it where the picture shows the
/// hair, so the layer looks as the picture does at rest and the islands
/// move with the hair.
pub(crate) fn lay_behind(behind: &Behind, back: Option<&RgbaImage>) -> RgbaImage {
    let mut out = back.cloned().unwrap_or_else(|| RgbaImage::new(behind.paint.width(), behind.paint.height()));
    for ((o, p), &shown) in out.pixels_mut().zip(behind.paint.pixels()).zip(&behind.shown) {
        if p[3] == 0 {
            continue;
        }
        if shown {
            over_pixel(o, p);
        } else {
            let mut under = *p;
            over_pixel(&mut under, o);
            *o = under;
        }
    }
    out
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
/// alignment), ...
const SEEN_DISTANCE: f32 = 40.0;
/// ... or, where the parts beneath the accessory are known (glasses over
/// the face and the eyes), when the picture shows it over them at least
/// this share of its own opacity: a thin, dark frame the picture draws as a
/// soft line, lighter than the layer's opaque paint, is still there (a
/// 1 px frame drawn at 35 % stays; at half, 1 and 2 px frames drawn at 35 to
/// 47 % went whole).
const SEEN_OPACITY: f32 = 0.35;
/// ... but not where the picture lies past the pixel's own colour on the
/// line from the part beneath through it by more than this share of the
/// line (no opacity of it gives that colour), unless within
/// `SEEN_DISTANCE` of it.
const SEEN_BEYOND: f32 = 1.25;
/// Over known parts, a pixel is judged only where the part beneath it
/// differs from its colour by at least this (RGB distance): over a dark
/// lash a dark frame looks the same worn or not (26 apart), while white,
/// silver, gold or pastel frames over pale skin are 54 to 76 apart (at 80
/// they were never judged there, and painted on a face that wears none
/// they stayed whole).
const DISTINCT: f32 = 50.0;
/// The parts beneath are aligned to the picture over the accessory's box
/// grown by this many pixels, ...
const ALIGN_MARGIN: i64 = 8;
/// ... leaving out pixels this near its frames, which the parts beneath
/// cannot show (a lens's tint they show through).
const ALIGN_CLEAR: i64 = 3;
/// A lens (a connected run of a glasses layer's lens pixels) stays only
/// when the parts beneath with it over them come nearer the picture than
/// without it, their summed colour error under this share of the error
/// without; otherwise it is a haze the picture lacks and goes whole (its
/// pixels re-derived one by one would keep the noise between the layers and
/// the picture that happens to lie toward its colour).
const LENS_FIT: f32 = 0.85;
/// A lens is judged only with at least this many judged pixels; with fewer
/// (most of it under the bangs, say) it is left as it is.
const LENS_MIN_PX: usize = 16;
/// A lens's fit is measured where neither the parts beneath nor the picture
/// step by more than this (RGB distance) to a neighbour, when at least
/// `LENS_MIN_PX` of its judged pixels are that smooth.
const LENS_STEP: f32 = 32.0;
/// The lens's fit is measured at its own opacity and at these shares of it,
/// the best counting: a decomposition can paint a real tint up to twice as
/// opaque as the picture shows it (at its own opacity alone, a tint painted
/// 1.9 times too opaque fitted worse than none and went whole).
const LENS_SCALES: [f32; 3] = [1.0, 0.75, 0.5];
/// A glasses pixel at least half opaque but under this alpha, inside such
/// paint at least `2·FRINGE + 1` px across, is a lens's tint, not frame (a
/// frame is a line, thinner or more opaque than that).
const LENS_OPAQUE: u8 = 240;
/// A translucent pixel within `FRINGE` of the frame and within this RGB
/// distance of its colour is the frame's antialiased edge; of another
/// colour, it is the lens beside the frame.
const FRAME_EDGE_COLOUR: f32 = 60.0;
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

/// Cleans an accessory layer (headwear, earwear, glasses) against
/// `source`: keeps the parts of each island the picture shows and erases
/// the rest. See-through paints accessories whole, hidden parts included,
/// but the rig draws headwear over the bangs, earwear in the face and
/// glasses over the eyes, so a part the picture does not show was either
/// hallucinated or lies behind something it would now be drawn in front of
/// (glasses painted on a face that wears none, over the eyes the picture
/// shows). Only opaque pixels (alpha >= 128) not
/// under `guard` (an alpha per pixel of what the rig draws above the
/// accessory; empty for none) are judged: a translucent pixel's straight
/// colour is not what the picture shows, and a guarded one may be hidden
/// there rightly. A judged pixel is shown where the picture holds its colour
/// (within `SEEN_DISTANCE`) here or one pixel away. Given `under` (the parts
/// the rig draws beneath the accessory, composited: for glasses, the face,
/// the eyes and the brows), the layer is glasses: only their frames are
/// judged (a lens's tint, however opaque, is [`matte_lens`]'s), the picture
/// is aligned by the parts beneath ([`align_under`]), a pixel is judged
/// only where the part beneath it differs from it by `DISTINCT` (over a
/// dark lash a dark frame would look shown either way), and it is shown
/// where, here or one pixel away over such a part, the picture holds its
/// colour or explains it over that part at `SEEN_OPACITY` of its own
/// opacity at least (the soft, lighter line a picture draws a thin frame
/// with). Without `under`, each island is first aligned to the picture by the shift
/// within ±`MAX_SHIFT` that shows most of it (the layers sit a few pixels
/// off the picture, which a thin accessory would not survive). An island
/// with no judged pixel is left as it is. One the picture shows under
/// `MIN_SEEN` of, with no solid shown block, is dropped whole; otherwise
/// each connected run of at least `HIDDEN_MIN_PX` unshown judged pixels is
/// erased, with the translucent fringe nearer to it than to what stays.
/// Returns a note per island that lost any pixel.
pub(crate) fn clean_accessory(
    layer: &mut RgbaImage,
    source: &RgbaImage,
    guard: &[u8],
    under: Option<&RgbaImage>,
) -> Vec<IslandNote> {
    let (w, h) = layer.dimensions();
    let index = |x: i64, y: i64| (y as usize) * (w as usize) + x as usize;
    let inside = |x: i64, y: i64| x >= 0 && y >= 0 && x < i64::from(w) && y < i64::from(h);
    let guarded = |x: i64, y: i64| guard.get(index(x, y)).is_some_and(|&g| g >= GUARD_ALPHA);
    let aligned = under.map(|u| align_under(layer, u, source, guard));
    // Glasses: only the frames are judged here.
    let kinds = under.map(|_| glass_kinds(layer));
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
                .filter(|&(x, y)| {
                    let p = layer.get_pixel(x as u32, y as u32);
                    let opaque = match &kinds {
                        Some(k) => k[index(x, y)] == Glass::Frame,
                        None => p[3] >= 128,
                    };
                    opaque && !guarded(x, y) && under.is_none_or(|u| informative(rgb(p), u, x, y))
                })
                .collect();
            if judged.is_empty() {
                continue;
            }
            let shown_at = |x: i64, y: i64, shift: (i64, i64)| {
                let p = layer.get_pixel(x as u32, y as u32);
                match under {
                    Some(u) => shown_over(rgb(p), p[3], u, source, x, y, shift),
                    None => shows(source, rgb(p), x, y, shift),
                }
            };
            // Align: by the parts beneath when known, else the shift that
            // shows the most of the island, the smallest on a tie.
            let best = match aligned {
                Some(shift) => (judged.iter().filter(|&&(x, y)| shown_at(x, y, shift)).count(), shift),
                None => best_shift(&judged, shown_at),
            };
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

/// Whether the picture, shifted by `(ox, oy)`, shows colour `c` at
/// `(x, y)`: a colour within `SEEN_DISTANCE` of it there or next to it.
fn shows(source: &RgbaImage, c: [f32; 3], x: i64, y: i64, (ox, oy): (i64, i64)) -> bool {
    (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (dx, dy))).any(|(dx, dy)| {
        at(source, x + ox + dx, y + oy + dy)
            .filter(|s| s[3] >= SHOWN)
            .is_some_and(|s| dot(sub(rgb(s), c), sub(rgb(s), c)) < SEEN_DISTANCE * SEEN_DISTANCE)
    })
}

/// The pixel and its four neighbours: where a picture a pixel off may show
/// what the layer has here.
const NEAR: [(i64, i64); 5] = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)];

/// Whether colour `c` at `(x, y)` can be told from the part beneath it
/// (`under`): the part beneath this very pixel differs from it by
/// `DISTINCT`, or nothing lies beneath (the picture's background shows
/// there, judged by colour alone). Only the pixel's own part: a frame over a
/// dark lash, beside skin, looks the same over the lash worn or not, and
/// the picture holds no frame on the skin beside it.
fn informative(c: [f32; 3], under: &RgbaImage, x: i64, y: i64) -> bool {
    match at(under, x, y) {
        Some(u) if u[3] >= FACE_OPAQUE => dot(sub(c, rgb(u)), sub(c, rgb(u))) >= DISTINCT * DISTINCT,
        Some(_) => true,
        None => false,
    }
}

/// Whether the picture, shifted by `(ox, oy)`, shows colour `c` (painted at
/// alpha `alpha`) at `(x, y)` over the parts beneath (`under`): at the pixel
/// or a neighbour where the part beneath differs from `c` by `DISTINCT`,
/// the picture holds a colour within `SEEN_DISTANCE` of `c` or explains `c`
/// over that part at `SEEN_OPACITY` of `alpha` at least (`S ≈ a·c + (1 −
/// a)·U`, the picture's colour near the line from the part's colour through
/// `c`, and not past `c` by more than `SEEN_BEYOND` of the line). Where
/// nothing lies beneath, by colour alone.
fn shown_over(
    c: [f32; 3],
    alpha: u8,
    under: &RgbaImage,
    source: &RgbaImage,
    x: i64,
    y: i64,
    (ox, oy): (i64, i64),
) -> bool {
    let needed = SEEN_OPACITY * f32::from(alpha) / 255.0;
    NEAR.iter().any(|&(dx, dy)| {
        let (qx, qy) = (x + dx, y + dy);
        let Some(s) = at(source, qx + ox, qy + oy).filter(|s| s[3] >= SHOWN).map(rgb) else {
            return false;
        };
        let near = dot(sub(s, c), sub(s, c)) < SEEN_DISTANCE * SEEN_DISTANCE;
        match at(under, qx, qy) {
            Some(u) if u[3] >= FACE_OPAQUE => {
                let d = sub(c, rgb(u));
                let len2 = dot(d, d);
                if len2 < DISTINCT * DISTINCT {
                    return false;
                }
                let e = sub(s, rgb(u));
                let along = dot(e, d) / len2;
                let t = along.clamp(0.0, 1.0);
                let miss = sub(e, d.map(|v| v * t));
                near || (t >= needed
                    && along <= SEEN_BEYOND
                    && dot(miss, miss).sqrt() <= NEIGHBOUR_MISS * dot(e, e).sqrt() + 8.0)
            }
            _ => near,
        }
    })
}

/// The shift within ±`MAX_SHIFT` that best aligns the picture with the
/// parts beneath glasses (`under`): the least mean difference of colour
/// steps (each pixel to its right and lower neighbour, as [`matte_feature`]
/// aligns) over the glasses' box grown by `ALIGN_MARGIN`, where something
/// opaque lies beneath, nothing is drawn above (`guard`) and the frames are
/// more than `ALIGN_CLEAR` away (the picture shows the frames there, the
/// parts beneath do not; a lens's tint they show through, so the eyes
/// behind it count). Steps, not colours: a face the decomposition painted a
/// little lighter than the picture, and shaded, matched the darker face a
/// few pixels over better than the eyes matched themselves, and a tint
/// shifts the colours under it but keeps their steps' direction. The layers
/// of one decomposition sit alike off the picture, so this places the
/// glasses too, without letting a shift slide a frame the picture lacks
/// onto a lash it shows. `(0, 0)` without such pixels; the smaller shift on
/// a tie.
fn align_under(layer: &RgbaImage, under: &RgbaImage, source: &RgbaImage, guard: &[u8]) -> (i64, i64) {
    let Some((x0, y0, x1, y1)) = bbox(layer, 16) else {
        return (0, 0);
    };
    let (w, h) = (i64::from(layer.width()), i64::from(layer.height()));
    let kinds = glass_kinds(layer);
    let framed =
        |x: i64, y: i64| (0..w).contains(&x) && (0..h).contains(&y) && kinds[(y * w + x) as usize] == Glass::Frame;
    let usable = |x: i64, y: i64| -> Option<[f32; 3]> {
        let covered = guard.get((y * w + x) as usize).is_some_and(|&g| g >= GUARD_ALPHA);
        let clear =
            !(-ALIGN_CLEAR..=ALIGN_CLEAR).any(|dy| (-ALIGN_CLEAR..=ALIGN_CLEAR).any(|dx| framed(x + dx, y + dy)));
        at(under, x, y).filter(|u| u[3] >= FACE_OPAQUE && !covered && clear).map(rgb)
    };
    let (fx0, fy0) = ((x0 - ALIGN_MARGIN).max(0), (y0 - ALIGN_MARGIN).max(0));
    let (fx1, fy1) = ((x1 + ALIGN_MARGIN).min(w), (y1 + ALIGN_MARGIN).min(h));
    let fit: Vec<Option<[f32; 3]>> =
        (fy0..fy1).flat_map(|y| (fx0..fx1).map(move |x| (x, y))).map(|(x, y)| usable(x, y)).collect();
    let fw = fx1 - fx0;
    let in_fit = |x: i64, y: i64| -> Option<[f32; 3]> {
        ((fx0..fx1).contains(&x) && (fy0..fy1).contains(&y)).then(|| fit[((y - fy0) * fw + x - fx0) as usize])?
    };
    // Each step between two usable pixels: where, and how the parts beneath
    // change across it.
    let mut steps = Vec::new();
    for y in fy0..fy1 {
        for x in fx0..fx1 {
            let Some(u0) = in_fit(x, y) else { continue };
            for (dx, dy) in [(1, 0), (0, 1)] {
                if let Some(u1) = in_fit(x + dx, y + dy) {
                    steps.push((x, y, dx, dy, sub(u1, u0)));
                }
            }
        }
    }
    let mut best = (f32::INFINITY, (0i64, 0i64));
    if steps.is_empty() {
        return best.1;
    }
    let shown = |x: i64, y: i64| at(source, x, y).filter(|s| s[3] >= SHOWN).map(rgb);
    for oy in -MAX_SHIFT..=MAX_SHIFT {
        for ox in -MAX_SHIFT..=MAX_SHIFT {
            let err: f32 = steps
                .iter()
                .map(|&(x, y, dx, dy, du)| match (shown(x + ox, y + oy), shown(x + ox + dx, y + oy + dy)) {
                    (Some(s0), Some(s1)) => (0..3).map(|i| ((s1[i] - s0[i]) - du[i]).abs()).sum::<f32>(),
                    // A step the picture cannot show costs the most a step can.
                    _ => 3.0 * 510.0,
                })
                .sum::<f32>()
                / steps.len() as f32;
            let closer = ox * ox + oy * oy < best.1.0 * best.1.0 + best.1.1 * best.1.1;
            if err < best.0 || (err == best.0 && closer) {
                best = (err, (ox, oy));
            }
        }
    }
    best.1
}

/// What a pixel of a glasses layer is, for the checks against the picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Glass {
    /// Transparent.
    Clear,
    /// The frames: opaque paint (alpha >= 128) not a lens's; kept or erased
    /// by [`clean_accessory`].
    Frame,
    /// The frames' antialiased edge: translucent, within `FRINGE` of the
    /// frames and within `FRAME_EDGE_COLOUR` of their colour there; it goes
    /// with the frame near it.
    Edge,
    /// A lens: any other translucent pixel, and the tint of a lens painted
    /// at least half opaque (alpha under `LENS_OPAQUE`, within `FRINGE` of
    /// a pixel whose whole `2·FRINGE + 1` square is at least half opaque
    /// and under `LENS_OPAQUE` too: paint that thick and that translucent is
    /// a lens's fill, not a frame's line); its alpha is re-derived by
    /// [`matte_lens`].
    Lens,
}

/// What each pixel of the glasses layer `layer` is, row by row.
fn glass_kinds(layer: &RgbaImage) -> Vec<Glass> {
    let (w, h) = (i64::from(layer.width()), i64::from(layer.height()));
    let index = |x: i64, y: i64| (y * w + x) as usize;
    let inside = |x: i64, y: i64| (0..w).contains(&x) && (0..h).contains(&y);
    let alpha = |x: i64, y: i64| at(layer, x, y).map_or(0, |p| p[3]);
    let tint = |a: u8| (128..LENS_OPAQUE).contains(&a);
    let square =
        |x: i64, y: i64| (-FRINGE..=FRINGE).flat_map(move |dy| (-FRINGE..=FRINGE).map(move |dx| (x + dx, y + dy)));
    // A lens's fill: tint-opaque pixels whose whole square is tint-opaque ...
    let core: Vec<bool> = (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .map(|(x, y)| square(x, y).all(|(qx, qy)| tint(alpha(qx, qy))))
        .collect();
    let mut kinds = vec![Glass::Clear; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let a = alpha(x, y);
            if a >= 128 {
                // ... and the tint-opaque pixels near them.
                let fill = tint(a) && square(x, y).any(|(qx, qy)| inside(qx, qy) && core[index(qx, qy)]);
                kinds[index(x, y)] = if fill { Glass::Lens } else { Glass::Frame };
            }
        }
    }
    for y in 0..h {
        for x in 0..w {
            let p = layer.get_pixel(x as u32, y as u32);
            if p[3] == 0 || p[3] >= 128 {
                continue;
            }
            let c = rgb(p);
            let edge = square(x, y).any(|(qx, qy)| {
                inside(qx, qy) && kinds[index(qx, qy)] == Glass::Frame && {
                    let f = sub(rgb(layer.get_pixel(qx as u32, qy as u32)), c);
                    dot(f, f) < FRAME_EDGE_COLOUR * FRAME_EDGE_COLOUR
                }
            });
            kinds[index(x, y)] = if edge { Glass::Edge } else { Glass::Lens };
        }
    }
    kinds
}

/// The shift within ±`MAX_SHIFT` at which `shown` holds for the most of
/// `pixels`, the smallest on a tie, and for how many it holds there.
fn best_shift(pixels: &[(i64, i64)], shown: impl Fn(i64, i64, (i64, i64)) -> bool) -> (usize, (i64, i64)) {
    let mut best = (0usize, (0i64, 0i64));
    for oy in -MAX_SHIFT..=MAX_SHIFT {
        for ox in -MAX_SHIFT..=MAX_SHIFT {
            let n = pixels.iter().filter(|&&(x, y)| shown(x, y, (ox, oy))).count();
            let closer = ox * ox + oy * oy < best.1.0 * best.1.0 + best.1.1 * best.1.1;
            if n > best.0 || (n == best.0 && closer) {
                best = (n, (ox, oy));
            }
        }
    }
    best
}

/// What [`matte_lens`] did to an eyewear layer's lenses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LensNote {
    /// How many lens pixels were judged.
    pub judged: usize,
    /// How many lenses (connected runs of lens pixels with at least
    /// `LENS_MIN_PX` judged) there were, and how many of them went whole as
    /// a haze the picture lacks.
    pub lenses: usize,
    pub cleared: usize,
    /// The share of those lenses' alpha that stayed (1 when there were
    /// none).
    pub kept: f32,
    /// The glasses' alignment to the picture ([`align_under`]).
    pub shift: (i64, i64),
}

/// Re-derives the alpha of the lenses of `eyewear` (glasses) from `source`
/// over `under`, the parts drawn beneath them composited. A lens is a
/// connected run of lens pixels ([`Glass::Lens`]: translucent paint off the
/// frames' antialiased edge, and the tint of a lens painted at least half
/// opaque). Its pixels are judged unless within `FRINGE` of the frames
/// (where a picture a pixel off shows the frame), under `guard` (what the
/// rig draws above the glasses) or over no opaque part. The picture is
/// aligned by the parts beneath ([`align_under`]). Each lens with at least
/// `LENS_MIN_PX` judged pixels is first judged whole: it stays only when the
/// parts beneath with it over them come nearer the picture than without it
/// (`LENS_FIT`), else it goes whole, every pixel of it, as a haze the
/// picture lacks. In a lens that stays, each judged pixel keeps the opacity
/// that best explains the picture, `S ≈ a·N + (1 − a)·U` for its colour `N`
/// over the colour `U` beneath, at most its own, as the nose's alpha is
/// re-derived over the face ([`matte_feature`]): the tint and highlights the
/// picture shows. Where `N` and `U` are too alike for the picture to tell
/// (a white glare over an eye white), and at the pixels not judged, the
/// lens keeps the share of its alpha its sure pixels keep (their median).
pub(crate) fn matte_lens(eyewear: &mut RgbaImage, under: &RgbaImage, source: &RgbaImage, guard: &[u8]) -> LensNote {
    let (w, h) = (i64::from(eyewear.width()), i64::from(eyewear.height()));
    let index = |x: i64, y: i64| (y * w + x) as usize;
    let inside = |x: i64, y: i64| (0..w).contains(&x) && (0..h).contains(&y);
    let kinds = glass_kinds(eyewear);
    let guarded = |x: i64, y: i64| guard.get(index(x, y)).is_some_and(|&g| g >= GUARD_ALPHA);
    let near_frame = |x: i64, y: i64| {
        (-FRINGE..=FRINGE).any(|dy| {
            (-FRINGE..=FRINGE).any(|dx| inside(x + dx, y + dy) && kinds[index(x + dx, y + dy)] == Glass::Frame)
        })
    };
    let (ox, oy) = align_under(eyewear, under, source, guard);
    let judged: Vec<bool> = (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .map(|(x, y)| {
            kinds[index(x, y)] == Glass::Lens
                && !guarded(x, y)
                && !near_frame(x, y)
                && at(under, x, y).is_some_and(|u| u[3] >= FACE_OPAQUE)
        })
        .collect();
    let mut note =
        LensNote { judged: judged.iter().filter(|&&j| j).count(), lenses: 0, cleared: 0, kept: 1.0, shift: (ox, oy) };
    let (mut before, mut after) = (0.0f64, 0.0f64);
    let mut labelled = vec![false; judged.len()];
    for sy in 0..h {
        for sx in 0..w {
            if kinds[index(sx, sy)] != Glass::Lens || labelled[index(sx, sy)] {
                continue;
            }
            // One lens: the lens pixels 8-connected to this one.
            let mut lens = Vec::new();
            let mut stack = vec![(sx, sy)];
            labelled[index(sx, sy)] = true;
            while let Some((x, y)) = stack.pop() {
                lens.push((x, y));
                for (dx, dy) in (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (dx, dy))) {
                    let (nx, ny) = (x + dx, y + dy);
                    if inside(nx, ny) && kinds[index(nx, ny)] == Glass::Lens && !labelled[index(nx, ny)] {
                        labelled[index(nx, ny)] = true;
                        stack.push((nx, ny));
                    }
                }
            }
            let seen: Vec<(i64, i64)> = lens.iter().copied().filter(|&(x, y)| judged[index(x, y)]).collect();
            if seen.len() < LENS_MIN_PX {
                continue;
            }
            // Its colour error against the picture with it over the parts
            // beneath, and without it, where both are smooth (at an edge of
            // the eyes a pixel the picture draws a little differently costs
            // as much with the lens as without it, and swamped a faint tint).
            let smooth = |img: &RgbaImage, x: i64, y: i64, opaque: u8| {
                at(img, x, y).filter(|p| p[3] >= opaque).is_some_and(|p| {
                    NEAR[1..].iter().all(|&(dx, dy)| {
                        at(img, x + dx, y + dy).filter(|q| q[3] >= opaque).is_some_and(|q| {
                            let d = sub(rgb(q), rgb(p));
                            dot(d, d) <= LENS_STEP * LENS_STEP
                        })
                    })
                })
            };
            let level: Vec<bool> = seen
                .iter()
                .map(|&(x, y)| smooth(under, x, y, FACE_OPAQUE) && smooth(source, x + ox, y + oy, SHOWN))
                .collect();
            let flat: Vec<(i64, i64)> = seen.iter().zip(&level).filter(|(_, l)| **l).map(|(p, _)| *p).collect();
            let gated = flat.len() >= LENS_MIN_PX;
            let fit = if gated { &flat } else { &seen };
            let colours = |&(x, y): &(i64, i64)| {
                let n = eyewear.get_pixel(x as u32, y as u32);
                let u = rgb(at(under, x, y).expect("judged over an opaque part"));
                let s = at(source, x + ox, y + oy).filter(|s| s[3] >= SHOWN).map(rgb);
                (rgb(n), f32::from(n[3]) / 255.0, u, s)
            };
            let (mut with, mut without) = ([0.0f32; LENS_SCALES.len()], 0.0f32);
            for p in fit {
                let (n, a, u, s) = colours(p);
                let Some(s) = s else { continue };
                for (sum, k) in with.iter_mut().zip(LENS_SCALES) {
                    let over = [0, 1, 2].map(|i| k * a * n[i] + (1.0 - k * a) * u[i]);
                    *sum += dot(sub(s, over), sub(s, over)).sqrt();
                }
                without += dot(sub(s, u), sub(s, u)).sqrt();
            }
            let stays = with.iter().any(|&with| with < LENS_FIT * without);
            note.lenses += 1;
            note.cleared += usize::from(!stays);
            let alphas: Vec<u8> = if stays {
                // Judged pixels: the opacity the picture explains, and how
                // sure that is (not at all at an edge of the parts beneath
                // or the picture, where a darker neighbour explained more of
                // a lens painted too opaque, outlining the eyes).
                let matted: Vec<(f32, f32, f32)> = seen
                    .iter()
                    .zip(&level)
                    .map(|(p, &level)| {
                        let (n, a, u, _) = colours(p);
                        let (t, sure) = explained_and_sure(n, u, source, p.0 + ox, p.1 + oy);
                        (a, a.min(t), if level || !gated { sure } else { 0.0 })
                    })
                    .collect();
                let mut shares: Vec<f32> =
                    matted.iter().filter(|m| m.2 >= 1.0 && m.0 > 0.0).map(|&(a, m, _)| m / a).collect();
                shares.sort_by(f32::total_cmp);
                let share = shares.get(shares.len() / 2).copied().unwrap_or(1.0);
                let mut by_pixel = matted.into_iter();
                lens.iter()
                    .map(|&(x, y)| {
                        let a = f32::from(eyewear.get_pixel(x as u32, y as u32)[3]) / 255.0;
                        let kept = if judged[index(x, y)] {
                            let (_, m, sure) = by_pixel.next().expect("one per judged pixel");
                            sure * m + (1.0 - sure) * share * a
                        } else {
                            share * a
                        };
                        (kept * 255.0).round() as u8
                    })
                    .collect()
            } else {
                vec![0; lens.len()]
            };
            for (p, a8) in lens.iter().zip(alphas) {
                let px = eyewear.get_pixel_mut(p.0 as u32, p.1 as u32);
                before += f64::from(px[3]);
                after += f64::from(a8);
                px[3] = a8;
            }
        }
    }
    if before > 0.0 {
        note.kept = (after / before) as f32;
    }
    note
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

    /// Eyes centred at (24, 22) and (40, 22) and a mouth at (32, 43): the
    /// nose band runs from y 22 to 43 within 4.8 px of x 32.
    const EYES: [Rect; 2] = [Rect { x0: 36, y0: 20, x1: 44, y1: 24 }, Rect { x0: 20, y0: 20, x1: 28, y1: 24 }];
    const MOUTH: Rect = Rect { x0: 28, y0: 42, x1: 36, y1: 44 };

    /// See-through's kemonomimi nose: a copy of the face's skin with its
    /// outline, the mark in it, and a stroke running across the band.
    fn face_copy_nose() -> (RgbaImage, RgbaImage) {
        let face = fill(64, 64, SKIN);
        let mut nose = fill(64, 64, [252, 226, 212]);
        disc(&mut nose, 32.0, 56.0, 3.0, [90, 60, 60, 255]); // the chin line, below the mouth
        rect(&mut nose, 10, 36, 54, 37, [120, 90, 90, 255]); // a stroke across the band
        rect(&mut nose, 31, 30, 34, 33, [MARK[0], MARK[1], MARK[2], 255]); // the mark
        (face, nose)
    }

    #[test]
    fn a_nose_holding_the_face_keeps_only_its_mark_and_the_face_takes_the_rest() {
        let (mut face, mut nose) = face_copy_nose();
        let at_rest = composite(&face, &nose);
        let c = confine_nose(&mut nose, &mut face, EYES, Some(MOUTH), &[]).expect("confined");
        assert!(c.outside > 0.9, "{c:?}");
        assert_eq!(c.kept_px, 9, "the 3 x 3 mark alone stays");
        assert_eq!(nose.get_pixel(32, 31)[3], 255, "the mark stays");
        assert_eq!(nose.get_pixel(32, 56)[3], 0, "the chin line goes to the face");
        assert_eq!(nose.get_pixel(32, 36)[3], 0, "a stroke running past the band goes to the face");
        assert_eq!(nose.get_pixel(32, 26)[3], 0, "skin like the face's goes to the face");
        let after = composite(&face, &nose);
        for (a, b) in at_rest.pixels().zip(after.pixels()) {
            assert!((0..4).all(|i| a[i].abs_diff(b[i]) <= 1), "{a:?} became {b:?}");
        }
    }

    #[test]
    fn a_mark_hidden_under_the_parts_above_goes_to_the_face_too() {
        let (mut face, mut nose) = face_copy_nose();
        let mut guard = vec![0u8; 64 * 64];
        for y in 30..33 {
            for x in 31..34 {
                guard[y * 64 + x] = 255;
            }
        }
        let c = confine_nose(&mut nose, &mut face, EYES, Some(MOUTH), &guard).expect("confined");
        assert_eq!(c.kept_px, 0, "{c:?}");
        assert!(nose.pixels().all(|p| p[3] == 0));
    }

    #[test]
    fn a_nose_inside_the_band_is_left_alone() {
        let mut face = fill(64, 64, SKIN);
        let mut nose = RgbaImage::new(64, 64);
        disc(&mut nose, 32.0, 32.0, 4.0, [235, 205, 190, 255]);
        rect(&mut nose, 31, 30, 34, 33, [MARK[0], MARK[1], MARK[2], 255]);
        let (face_before, nose_before) = (face.clone(), nose.clone());
        assert_eq!(confine_nose(&mut nose, &mut face, EYES, Some(MOUTH), &[]), None);
        assert_eq!((face, nose), (face_before, nose_before));
    }

    const TEAL: [u8; 4] = [60, 160, 170, 255];
    const PINK: [u8; 3] = [250, 225, 220];
    const HAIR: [u8; 4] = [150, 100, 70, 255];

    /// A picture of a 20 x 20 bow on a flat background, and a layer that
    /// holds only its left half (See-through's straight cut).
    fn half_bow() -> (RgbaImage, RgbaImage) {
        let mut source = fill(64, 64, PINK);
        rect(&mut source, 20, 20, 40, 40, TEAL);
        let mut layer = RgbaImage::new(64, 64);
        rect(&mut layer, 20, 20, 30, 40, TEAL);
        (layer, source)
    }

    fn alphas(img: &RgbaImage) -> Vec<u8> {
        img.pixels().map(|p| p[3]).collect()
    }

    #[test]
    fn an_accessory_cut_short_grows_into_what_the_picture_shows_of_it() {
        let (mut layer, source) = half_bow();
        let claimed = alphas(&layer);
        let notes = grow_accessory(&mut layer, &source, &claimed);
        assert_eq!(notes, [Grown { bbox: (20, 20, 40, 40), pixels: 200, gained: 200 }]);
        assert_eq!(*layer.get_pixel(39, 39), Rgba(TEAL), "the lost half is back");
        assert_eq!(layer.get_pixel(40, 30)[3], 0, "and it ends where the picture's bow does");
        assert_eq!(layer.pixels().filter(|p| p[3] > 0).count(), 400);
    }

    #[test]
    fn an_accessory_does_not_grow_into_another_layer_or_a_background_of_its_colour() {
        // The picture's other half is claimed by another layer.
        let (mut layer, source) = half_bow();
        let before = layer.clone();
        let mut claimed = alphas(&layer);
        for y in 20..40 {
            for x in 30..40 {
                claimed[y * 64 + x] = 255;
            }
        }
        assert_eq!(grow_accessory(&mut layer, &source, &claimed), []);
        assert_eq!(layer, before);
        // A background of the bow's own colour is not the bow.
        let source = fill(64, 64, [TEAL[0], TEAL[1], TEAL[2]]);
        let claimed = alphas(&layer);
        assert_eq!(grow_accessory(&mut layer, &source, &claimed), []);
        assert_eq!(layer, before);
    }

    #[test]
    fn an_island_the_picture_mostly_lacks_does_not_grow() {
        // A grey strip of which the picture shows a quarter, with more grey
        // beside it that no layer holds.
        let grey = [128, 128, 128, 255];
        let mut source = fill(64, 64, PINK);
        rect(&mut source, 15, 20, 25, 40, grey);
        let mut layer = RgbaImage::new(64, 64);
        rect(&mut layer, 20, 20, 40, 40, grey);
        let before = layer.clone();
        let claimed = alphas(&layer);
        assert_eq!(grow_accessory(&mut layer, &source, &claimed), []);
        assert_eq!(layer, before);
    }

    /// A bow whose left 8 columns the picture shows under the back hair:
    /// the bow as drawn, as cleaned (those columns erased), and the back
    /// hair's alpha.
    fn bow_behind_hair() -> (RgbaImage, RgbaImage, Vec<u8>) {
        let mut raw = RgbaImage::new(64, 64);
        rect(&mut raw, 20, 20, 40, 30, TEAL);
        let mut cleaned = raw.clone();
        rect(&mut cleaned, 20, 20, 28, 30, [0, 0, 0, 0]);
        let mut back = RgbaImage::new(64, 64);
        rect(&mut back, 0, 0, 28, 64, HAIR);
        (raw, cleaned, alphas(&back))
    }

    #[test]
    fn an_island_hidden_behind_the_hair_keeps_its_paint_and_goes_behind_it() {
        let (raw, mut cleaned, back) = bow_behind_hair();
        let behind = split_behind(&raw, &mut cleaned, &[], &back).expect("behind");
        assert_eq!(behind.islands, [BehindIsland { bbox: (20, 20, 40, 30), hidden: 80, covered: 1.0 }]);
        assert!(cleaned.pixels().all(|p| p[3] == 0), "it left the layer drawn in front");
        assert_eq!(*behind.paint.get_pixel(22, 25), Rgba(TEAL), "with the paint the picture hides");
        let mut hair = RgbaImage::new(64, 64);
        rect(&mut hair, 0, 0, 34, 64, HAIR);
        let laid = lay_behind(&behind, Some(&hair));
        assert_eq!(*laid.get_pixel(22, 25), Rgba(HAIR), "the hair covers it where the picture shows hair");
        assert_eq!(*laid.get_pixel(30, 25), Rgba(TEAL), "and it covers hair painted where the picture shows it");
        assert_eq!(*laid.get_pixel(38, 25), Rgba(TEAL));
        assert_eq!(*lay_behind(&behind, None).get_pixel(22, 25), Rgba(TEAL), "without back hair it is the layer");
    }

    #[test]
    fn an_island_cut_over_the_background_or_shown_over_the_face_stays_in_front() {
        // Nothing covers what was erased: paint the picture never had.
        let (raw, mut cleaned, _) = bow_behind_hair();
        let before = cleaned.clone();
        assert!(split_behind(&raw, &mut cleaned, &[], &[]).is_none());
        assert_eq!(cleaned, before);
        // The picture shows the rest of it over the face: behind the face
        // it would be hidden.
        let (raw, mut cleaned, back) = bow_behind_hair();
        let mut face = RgbaImage::new(64, 64);
        rect(&mut face, 28, 0, 64, 64, [250, 225, 210, 255]);
        assert!(split_behind(&raw, &mut cleaned, &alphas(&face), &back).is_none());
        assert_eq!(cleaned, before);
    }

    #[test]
    fn without_a_mouth_the_band_reaches_below_the_eyes() {
        let (mut face, mut nose) = face_copy_nose();
        let c = confine_nose(&mut nose, &mut face, EYES, None, &[]).expect("confined");
        // 0.9 of the 16 px between the eyes below them: y 22 to 36.4.
        assert_eq!(c.band.1, 22);
        assert_eq!(c.band.3, 37);
        assert_eq!(nose.get_pixel(32, 31)[3], 255);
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
        let notes = clean_accessory(&mut wear, &source, &[], None);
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
        let notes = clean_accessory(&mut band, &source, &[], None);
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
        clean_accessory(&mut band, &source, &[], None);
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
        let notes = clean_accessory(&mut ring, &source, &guard, None);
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
        let notes = clean_accessory(&mut pin, &source, &[], None);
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
        let notes = clean_accessory(&mut veil, &source, &[], None);
        assert!(notes.iter().all(|n| !n.dropped && n.erased == 0), "{notes:?}");
        assert_eq!(veil, before);
    }

    /// A ring of `width` px at radius `r` (outer edge) about `(cx, cy)`.
    fn ring(img: &mut RgbaImage, cx: f32, cy: f32, r: f32, width: f32, c: [u8; 4]) {
        let (w, h) = img.dimensions();
        for y in 0..h {
            for x in 0..w {
                let d = ((x as f32 + 0.5 - cx).powi(2) + (y as f32 + 0.5 - cy).powi(2)).sqrt();
                if d <= r && d > r - width {
                    img.put_pixel(x, y, Rgba(c));
                }
            }
        }
    }

    /// An eye on skin (what lies under a lens) with dark strands of hair
    /// around it (which the alignment reads), and glasses over it: a dark
    /// frame, 2 px wide at radius 26 about (50, 50), with a pale blue tint
    /// (alpha 60) inside and a white highlight streak (alpha 110) on the
    /// skin below the eye.
    fn lens_scene() -> (RgbaImage, RgbaImage) {
        let mut under = fill(100, 100, SKIN);
        rect(&mut under, 34, 44, 66, 56, [255, 255, 255, 255]);
        disc(&mut under, 50.0, 50.0, 7.0, [60, 90, 200, 255]);
        for x0 in [16, 22, 79] {
            rect(&mut under, x0, 10, x0 + 2, 90, [50, 40, 45, 255]);
        }
        rect(&mut under, 20, 82, 80, 84, [50, 40, 45, 255]);
        let mut glasses = RgbaImage::new(100, 100);
        disc(&mut glasses, 50.0, 50.0, 24.5, [200, 225, 255, 60]);
        rect(&mut glasses, 56, 60, 60, 66, [255, 255, 255, 110]);
        ring(&mut glasses, 50.0, 50.0, 26.0, 2.0, [40, 30, 30, 255]);
        (under, glasses)
    }

    fn composite(under: &RgbaImage, top: &RgbaImage) -> RgbaImage {
        let mut out = under.clone();
        crate::ops::over(&mut out, top);
        out
    }

    /// `img` as a picture would hold it with the layers `(dx, dy)` px left
    /// of and above it.
    fn offset(img: &RgbaImage, dx: u32, dy: u32) -> RgbaImage {
        RgbaImage::from_fn(img.width(), img.height(), |x, y| {
            if x >= dx && y >= dy { *img.get_pixel(x - dx, y - dy) } else { Rgba([SKIN[0], SKIN[1], SKIN[2], 255]) }
        })
    }

    #[test]
    fn a_lens_tint_the_picture_shows_stays_and_a_haze_it_lacks_goes() {
        let (under, glasses) = lens_scene();
        // The picture shows the glasses as they are: the tint and the
        // highlight keep their alpha.
        let mut kept = glasses.clone();
        let note = matte_lens(&mut kept, &under, &composite(&under, &glasses), &[]);
        assert!(note.judged > 1000 && note.kept > 0.95 && note.cleared == 0, "{note:?}");
        for (x, y, want) in [(50, 50, 60), (40, 52, 60), (38, 62, 60), (58, 63, 110)] {
            let a = i32::from(kept.get_pixel(x, y)[3]);
            assert!((a - want).abs() <= 4, "({x}, {y}): alpha {a}, want {want}");
        }
        // The picture shows the frame only: the tint and the highlight are a
        // haze See-through painted, and the lens goes whole, beside the
        // frame too; the frame stays.
        let mut frame = RgbaImage::new(100, 100);
        ring(&mut frame, 50.0, 50.0, 26.0, 2.0, [40, 30, 30, 255]);
        let mut hazy = glasses.clone();
        let note = matte_lens(&mut hazy, &under, &composite(&under, &frame), &[]);
        assert!(note.kept == 0.0 && note.lenses == 1 && note.cleared == 1, "{note:?}");
        assert_eq!(hazy.get_pixel(50, 25)[3], 255, "the frame stays");
        assert_eq!(hazy.get_pixel(50, 26)[3], 0, "the haze beside the frame");
    }

    #[test]
    fn a_haze_over_layers_a_little_off_the_picture_still_goes() {
        // The noise between the layers and the picture (here a picture a
        // little cooler and darker than the layers) lies partly toward the
        // haze's colour; pixel by pixel the matte kept some of it, the lens
        // whole does not fit the picture.
        let (under, glasses) = lens_scene();
        let mut frame = RgbaImage::new(100, 100);
        ring(&mut frame, 50.0, 50.0, 26.0, 2.0, [40, 30, 30, 255]);
        let mut picture = composite(&under, &frame);
        for (x, y, p) in picture.enumerate_pixels_mut() {
            let n = ((x * 7 + y * 13) % 11) as u8;
            p.0 = [p[0].saturating_sub(n), p[1].saturating_sub(n / 2), p[2].saturating_add(n / 3), 255];
        }
        let mut hazy = glasses.clone();
        let note = matte_lens(&mut hazy, &under, &picture, &[]);
        assert!(note.kept == 0.0 && note.cleared == 1, "{note:?}");
    }

    #[test]
    fn a_lens_a_few_pixels_off_the_picture_keeps_its_tint() {
        let (under, glasses) = lens_scene();
        let picture = offset(&composite(&under, &glasses), 2, 1);
        let mut kept = glasses.clone();
        let note = matte_lens(&mut kept, &under, &picture, &[]);
        assert!(note.kept > 0.9, "{note:?}");
        assert!((i32::from(kept.get_pixel(40, 52)[3]) - 60).abs() <= 4);
    }

    #[test]
    fn lens_pixels_under_the_bangs_or_over_nothing_go_or_stay_with_their_lens() {
        let (mut under, glasses) = lens_scene();
        // Nothing opaque under the lens's right half; the bangs over its top.
        rect(&mut under, 51, 0, 100, 100, [0, 0, 0, 0]);
        let mut guard = vec![0u8; 100 * 100];
        guard[..40 * 100].fill(255);
        // The picture shows the tint where it can: the lens stays, and the
        // pixels it cannot judge keep their alpha.
        let mut out = glasses.clone();
        let note = matte_lens(&mut out, &under, &composite(&under, &glasses), &guard);
        assert!(note.judged > 0 && note.cleared == 0 && note.kept > 0.95, "{note:?}");
        assert_eq!((alpha_at(&out, 40, 35), alpha_at(&out, 58, 52)), (60, 60));
        // It shows no tint: the lens is a haze and goes whole, under the
        // bangs and over nothing too (they left it a ring to slide out
        // when the bangs sway).
        let mut out = glasses.clone();
        let note = matte_lens(&mut out, &under, &under, &guard);
        assert!(note.judged > 0 && note.cleared == 1 && note.kept == 0.0, "{note:?}");
        assert_eq!((alpha_at(&out, 40, 35), alpha_at(&out, 58, 52), alpha_at(&out, 35, 60)), (0, 0, 0));
        // Under the bangs but for a sliver, too little of it is judged to
        // tell: it is left as it is.
        guard[..70 * 100].fill(255);
        let mut out = glasses.clone();
        let note = matte_lens(&mut out, &under, &under, &guard);
        assert!(note.lenses == 0 && note.kept == 1.0, "{note:?}");
        assert_eq!(out, glasses);
    }

    /// An eye on skin with a thick dark lash over it, strands around, and
    /// round frames whose top runs along the lash (`(under, frames)`).
    fn glasses_over_a_lash() -> (RgbaImage, RgbaImage) {
        let (mut under, _) = lens_scene();
        rect(&mut under, 30, 40, 70, 44, [25, 15, 15, 255]);
        let mut frames = RgbaImage::new(100, 100);
        ring(&mut frames, 50.0, 60.0, 21.0, 2.5, [40, 30, 30, 255]);
        (under, frames)
    }

    #[test]
    fn glasses_the_picture_lacks_are_dropped_though_a_lash_lies_under_them() {
        // See-through painted glasses on a face that wears none. Their top
        // runs along the lash, as dark as they are: judged by colour, with
        // a shift free to slide them onto the lash, about a quarter of the
        // frame looked shown (a third on silver's picture, which kept it).
        // Over the parts beneath, the frame over the lash cannot tell, and
        // the rest is plainly not in the picture.
        let (under, frames) = glasses_over_a_lash();
        for picture in [under.clone(), offset(&under, 1, 2)] {
            let mut wear = frames.clone();
            let notes = clean_accessory(&mut wear, &picture, &[], Some(&under));
            assert!(notes.len() == 1 && notes[0].dropped && notes[0].seen < 0.05, "{notes:?}");
            assert!(wear.pixels().all(|p| p[3] == 0));
            // By colour alone (headwear's check) the lash shows much of it.
            let mut wear = frames.clone();
            let notes = clean_accessory(&mut wear, &picture, &[], None);
            assert!(notes.len() == 1 && notes[0].seen > 0.15, "{notes:?}");
        }
    }

    #[test]
    fn a_thin_frame_the_picture_draws_soft_and_light_is_kept() {
        // The picture draws the frame as a soft line a pixel lower, at 55 %
        // over the skin and the eye: lighter than the layer's opaque frame by
        // far more than a colour match allows.
        let (under, _) = lens_scene();
        let mut frames = RgbaImage::new(100, 100);
        ring(&mut frames, 50.0, 60.0, 21.0, 2.5, [40, 30, 30, 255]);
        let mut soft = RgbaImage::new(100, 100);
        ring(&mut soft, 50.0, 61.0, 21.0, 2.5, [40, 30, 30, 140]);
        for picture in [composite(&under, &soft), offset(&composite(&under, &soft), 2, 1)] {
            let mut wear = frames.clone();
            let notes = clean_accessory(&mut wear, &picture, &[], Some(&under));
            assert!(notes.is_empty(), "{notes:?}");
            assert_eq!(wear, frames);
            // By colour alone, the frame's lower arc went.
            let mut wear = frames.clone();
            let notes = clean_accessory(&mut wear, &picture, &[], None);
            assert!(notes.iter().any(|n| n.erased > 0 || n.dropped), "{notes:?}");
        }
    }

    /// An eye on plain skin (`under`): a white, an iris and an upper lash
    /// line, with nothing else around it for an alignment to read.
    fn bare_eye() -> RgbaImage {
        let mut under = fill(100, 100, SKIN);
        rect(&mut under, 34, 44, 66, 56, [255, 255, 255, 255]);
        disc(&mut under, 50.0, 50.0, 7.0, [60, 90, 200, 255]);
        rect(&mut under, 32, 41, 68, 44, [25, 15, 15, 255]);
        under
    }

    /// Round glasses over [`bare_eye`]: a frame `width` px wide at radius 22
    /// about (50, 50) and a lens of colour `lens` inside it.
    fn round_glasses(width: f32, frame: [u8; 3], lens: [u8; 4]) -> RgbaImage {
        let mut glasses = RgbaImage::new(100, 100);
        disc(&mut glasses, 50.0, 50.0, 22.0 - width + 0.5, lens);
        ring(&mut glasses, 50.0, 50.0, 22.0, width, [frame[0], frame[1], frame[2], 255]);
        glasses
    }

    /// Runs both checks of the glasses, as the mapper does.
    fn check_glasses(glasses: &mut RgbaImage, under: &RgbaImage, picture: &RgbaImage) -> (Vec<IslandNote>, LensNote) {
        let notes = clean_accessory(glasses, picture, &[], Some(under));
        let lens = matte_lens(glasses, under, picture, &[]);
        (notes, lens)
    }

    fn alpha_at(img: &RgbaImage, x: u32, y: u32) -> i32 {
        i32::from(img.get_pixel(x, y)[3])
    }

    #[test]
    fn a_rim_lying_on_a_lash_line_keeps_its_whole_thickness() {
        // Square frames whose 3 px top bar lies exactly on the lash line, as
        // the picture shows them. A bar pixel was judged when a neighbour's
        // part beneath (the skin above the lash, the white below) differed
        // from it, and then found unshown, since the picture holds no frame
        // there: the bar's top and bottom rows were erased.
        let under = bare_eye();
        let mut frames = RgbaImage::new(100, 100);
        let c = [40, 30, 30, 255];
        rect(&mut frames, 30, 41, 70, 44, c);
        rect(&mut frames, 30, 41, 32, 62, c);
        rect(&mut frames, 68, 41, 70, 62, c);
        rect(&mut frames, 30, 60, 70, 62, c);
        let picture = composite(&under, &frames);
        let mut wear = frames.clone();
        let notes = clean_accessory(&mut wear, &picture, &[], Some(&under));
        assert!(notes.is_empty(), "{notes:?}");
        assert_eq!(wear, frames);
    }

    #[test]
    fn tinted_glasses_a_few_pixels_off_the_picture_are_aligned_by_the_eye_behind_the_lens() {
        // Any tint hid the eye from the alignment, as paint the parts
        // beneath cannot show: what was left was the flat skin around the
        // glasses, every shift scored alike, and the tie went to (0, 0).
        let under = bare_eye();
        let glasses = round_glasses(2.0, [40, 30, 30], [200, 225, 255, 60]);
        for (dx, dy) in [(2u32, 1u32), (3, 2)] {
            let picture = offset(&composite(&under, &glasses), dx, dy);
            assert_eq!(align_under(&glasses, &under, &picture, &[]), (i64::from(dx), i64::from(dy)));
            let mut wear = glasses.clone();
            let (notes, lens) = check_glasses(&mut wear, &under, &picture);
            assert!(notes.is_empty(), "({dx}, {dy}): {notes:?}");
            assert!(lens.cleared == 0 && lens.kept > 0.9, "({dx}, {dy}): {lens:?}");
            assert_eq!(alpha_at(&wear, 50, 28), 255, "the frame's top");
            assert!((alpha_at(&wear, 40, 62) - 60).abs() <= 4, "the tint: {}", alpha_at(&wear, 40, 62));
        }
    }

    #[test]
    fn the_alignment_reads_colour_steps_not_colours() {
        // The layers' face a little lighter than the picture's, and shaded
        // darker to the right: compared colour for colour, the face 3 px to
        // the right matched better than the lash line matched itself.
        let shade = |img: &mut RgbaImage, bias: u8| {
            for (x, _, p) in img.enumerate_pixels_mut() {
                let d = x as u8 + bias;
                p.0 = [p[0].saturating_sub(d), p[1].saturating_sub(d), p[2].saturating_sub(d), p[3]];
            }
        };
        let mut base = fill(100, 100, SKIN);
        rect(&mut base, 35, 47, 65, 50, [25, 15, 15, 255]);
        let glasses = round_glasses(2.0, [40, 30, 30], [0, 0, 0, 0]);
        let mut picture = composite(&base, &glasses);
        shade(&mut base, 0);
        shade(&mut picture, 8);
        assert_eq!(align_under(&glasses, &base, &picture, &[]), (0, 0));
    }

    #[test]
    fn a_semi_opaque_lens_the_picture_shows_lighter_is_matted_not_erased() {
        // A sunglass tint painted at alpha 170 was judged as frame: shown
        // lighter, it was erased whole; shown at 140 it kept 170; and with
        // 1 px frames the whole pair went, the tint being most of it.
        let under = bare_eye();
        let tint = [70, 50, 40];
        for (width, shown) in [(2.0, 110u8), (2.0, 140), (1.0, 100)] {
            let painted = round_glasses(width, [90, 50, 40], [tint[0], tint[1], tint[2], 170]);
            let picture = composite(&under, &round_glasses(width, [90, 50, 40], [tint[0], tint[1], tint[2], shown]));
            let mut wear = painted.clone();
            let (notes, lens) = check_glasses(&mut wear, &under, &picture);
            assert!(notes.is_empty(), "{width} px, shown at {shown}: {notes:?}");
            assert!(lens.cleared == 0, "{width} px, shown at {shown}: {lens:?}");
            assert_eq!(alpha_at(&wear, 50, 28), 255, "the frame's top");
            for (x, y) in [(50, 50), (40, 62), (62, 38)] {
                let a = alpha_at(&wear, x, y);
                assert!((a - i32::from(shown)).abs() <= 6, "{width} px, shown at {shown}: ({x}, {y}) alpha {a}");
            }
            // No darker outline along the eye's edges inside the lens (where
            // a darker neighbour, the iris or the lash, explained more of it).
            for (x, y, p) in wear.enumerate_pixels() {
                let d = ((x as f32 + 0.5 - 50.0).powi(2) + (y as f32 + 0.5 - 50.0).powi(2)).sqrt();
                if d < 22.0 - width - 0.5 {
                    let a = i32::from(p[3]);
                    assert!((a - i32::from(shown)).abs() <= 8, "{width} px, shown at {shown}: ({x}, {y}) alpha {a}");
                }
            }
        }
    }

    #[test]
    fn a_haze_cleared_whole_takes_its_ring_by_the_frame_and_its_part_under_the_bangs() {
        // Only the judged pixels of a haze the picture lacks were cleared:
        // its 2 px ring inside the frames and what the bangs cover stayed.
        // The frames' own antialiased edge, of their colour, is theirs.
        let (under, mut glasses) = lens_scene();
        ring(&mut glasses, 50.0, 50.0, 27.0, 1.0, [40, 30, 30, 100]);
        let mut frame = RgbaImage::new(100, 100);
        ring(&mut frame, 50.0, 50.0, 26.0, 2.0, [40, 30, 30, 255]);
        let mut guard = vec![0u8; 100 * 100];
        guard[..40 * 100].fill(255);
        let note = matte_lens(&mut glasses, &under, &composite(&under, &frame), &guard);
        assert!(note.cleared == 1 && note.kept == 0.0, "{note:?}");
        assert_eq!(alpha_at(&glasses, 50, 26), 0, "the haze by the frame");
        assert_eq!(alpha_at(&glasses, 45, 35), 0, "the haze under the bangs");
        assert_eq!(alpha_at(&glasses, 50, 25), 255, "the frame");
        assert_eq!(alpha_at(&glasses, 50, 23), 100, "the frame's edge");
    }

    #[test]
    fn a_kept_lens_keeps_its_highlight_where_the_picture_cannot_tell() {
        // A white glare streak runs from the skin up over the eye white.
        // Over the white the picture cannot show it, and the matte faded it
        // to nothing there: a notch the iris would show through on a gaze.
        let (under, mut glasses) = lens_scene();
        rect(&mut glasses, 60, 46, 63, 66, [255, 255, 255, 110]);
        let picture = composite(&under, &glasses);
        let note = matte_lens(&mut glasses, &under, &picture, &[]);
        assert!(note.cleared == 0, "{note:?}");
        for (x, y) in [(61, 62), (61, 50)] {
            assert!((alpha_at(&glasses, x, y) - 110).abs() <= 6, "({x}, {y}): {}", alpha_at(&glasses, x, y));
        }
    }

    #[test]
    fn a_faint_tint_survives_an_eye_the_picture_draws_a_little_differently() {
        // The picture's iris is 2 px wider than the layer's and its eye white
        // 1 px taller: their edges add the same large error with the lens
        // and without it, which swamped a faint tint the picture shows, and
        // the lens went whole.
        let under = bare_eye();
        let mut drawn = under.clone();
        disc(&mut drawn, 50.0, 50.0, 9.0, [60, 90, 200, 255]);
        rect(&mut drawn, 34, 43, 66, 44, [255, 255, 255, 255]);
        let small = |a: u8| {
            let mut g = RgbaImage::new(100, 100);
            disc(&mut g, 50.0, 50.0, 11.5, [200, 225, 255, a]);
            ring(&mut g, 50.0, 50.0, 13.0, 1.5, [40, 30, 30, 255]);
            g
        };
        for a in [12, 24] {
            let mut glasses = small(a);
            let note = matte_lens(&mut glasses, &under, &composite(&drawn, &small(a)), &[]);
            assert!(note.cleared == 0 && note.kept > 0.8, "alpha {a}: {note:?}");
            // And it still goes where the picture lacks it.
            let mut glasses = small(a);
            let note = matte_lens(&mut glasses, &under, &drawn, &[]);
            assert!(note.cleared == 1, "alpha {a}: {note:?}");
        }
    }

    #[test]
    fn a_frame_the_picture_shows_darker_than_any_opacity_of_it_is_not_shown() {
        // A medium grey frame painted on a face that wears none, over a
        // shadow the picture draws darker than the frame: the picture's
        // colour lies on the line from the skin through the frame's, but
        // past the frame's own colour, which no opacity of it gives.
        let mut under = fill(100, 100, SKIN);
        rect(&mut under, 34, 44, 66, 56, [255, 255, 255, 255]);
        let frames = round_glasses(2.0, [140, 130, 125], [0, 0, 0, 0]);
        let mut picture = under.clone();
        ring(&mut picture, 50.0, 50.0, 23.0, 4.0, [90, 80, 75, 255]);
        let mut wear = frames.clone();
        let notes = clean_accessory(&mut wear, &picture, &[], Some(&under));
        assert!(notes.len() == 1 && notes[0].dropped, "{notes:?}");
    }

    /// `img` with a fixed pattern of colour noise (up to `amp` levels a
    /// channel either way), as between a decomposition's layers and its
    /// picture.
    fn noisy(img: &RgbaImage, amp: i32) -> RgbaImage {
        let mut out = img.clone();
        for (x, y, p) in out.enumerate_pixels_mut() {
            for c in 0..3u32 {
                let hash = (x * 73 + y * 151 + c * 37).wrapping_mul(2_654_435_761) >> 24;
                let n = hash as i32 % (2 * amp + 1) - amp;
                p[c as usize] = (i32::from(p[c as usize]) + n).clamp(0, 255) as u8;
            }
        }
        out
    }

    #[test]
    fn light_frames_painted_on_a_face_that_wears_none_are_dropped() {
        // White, silver, gold and pastel frames lie under 80 (RGB distance)
        // from pale skin, which left them unjudged everywhere but where they
        // crossed an eye: with no judged pixel they stayed whole.
        let under = bare_eye();
        for c in [[255, 255, 255], [200, 200, 205], [225, 195, 145], [245, 175, 185]] {
            let frames = round_glasses(2.0, c, [0, 0, 0, 0]);
            let mut fake = frames.clone();
            let notes = clean_accessory(&mut fake, &noisy(&under, 8), &[], Some(&under));
            assert!(notes.len() == 1 && notes[0].dropped, "{c:?}: {notes:?}");
            // Worn, they stay whole.
            let mut real = frames.clone();
            let notes = clean_accessory(&mut real, &noisy(&composite(&under, &frames), 8), &[], Some(&under));
            assert!(notes.is_empty(), "{c:?}: {notes:?}");
        }
    }

    #[test]
    fn thin_frames_the_picture_draws_at_a_third_of_their_strength_are_kept() {
        // A 1 or 2 px frame a small picture draws as a faint line, at 35 to
        // 47 % over the skin: under the half opacity once required, the
        // whole pair went.
        let under = bare_eye();
        for (width, a) in [(1.0, 90u8), (2.0, 120)] {
            let frames = round_glasses(width, [40, 30, 30], [0, 0, 0, 0]);
            let soft = round_glasses(width, [40, 30, 30], [0, 0, 0, 0]);
            let soft = RgbaImage::from_fn(100, 100, |x, y| {
                let p = *soft.get_pixel(x, y);
                if p[3] > 0 { Rgba([p[0], p[1], p[2], a]) } else { p }
            });
            let mut wear = frames.clone();
            let notes = clean_accessory(&mut wear, &noisy(&composite(&under, &soft), 6), &[], Some(&under));
            assert!(notes.is_empty(), "{width} px drawn at {a}: {notes:?}");
            assert_eq!(wear, frames);
        }
    }

    #[test]
    fn a_tint_painted_up_to_twice_as_opaque_as_the_picture_shows_is_matted_not_cleared() {
        // Judged at its own opacity alone, a tint painted 1.9 times too
        // opaque fitted the picture worse than no tint, and went whole.
        let under = bare_eye();
        for (lens, painted, shown) in [([70, 50, 40], 170u8, 90u8), ([200, 225, 255], 60, 30)] {
            let tinted = |a: u8| round_glasses(2.0, [90, 50, 40], [lens[0], lens[1], lens[2], a]);
            let mut wear = tinted(painted);
            let (notes, note) = check_glasses(&mut wear, &under, &composite(&under, &tinted(shown)));
            assert!(notes.is_empty() && note.cleared == 0, "{painted} shown at {shown}: {notes:?} {note:?}");
            let a = alpha_at(&wear, 50, 50);
            assert!((a - i32::from(shown)).abs() <= 4, "{painted} shown at {shown}: alpha {a}");
        }
    }
}

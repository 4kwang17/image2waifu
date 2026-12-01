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
    let d = sub(n, f);
    let len = dot(d, d).sqrt();
    let sure = ((len - UNSURE) / UNSURE_RAMP).clamp(0.0, 1.0);
    if sure <= 0.0 {
        return 0.0;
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
    explained * sure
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
/// this opaque: a thin, dark frame the picture draws as a soft line, lighter
/// than the layer's opaque paint, is still there.
const SEEN_OPACITY: f32 = 0.5;
/// Over known parts, a pixel is judged only where some part beneath it, here
/// or one pixel away, differs from its colour by at least this (RGB
/// distance): over a dark lash a dark frame looks the same worn or not.
const DISTINCT: f32 = 80.0;
/// The parts beneath are aligned to the picture over the accessory's box
/// grown by this many pixels, ...
const ALIGN_MARGIN: i64 = 8;
/// ... leaving out pixels this near its paint (alpha >= 16), which the
/// parts beneath cannot show.
const ALIGN_CLEAR: i64 = 3;
/// A lens (a connected run of judged translucent pixels) stays only when
/// the parts beneath with it over them come nearer the picture than without
/// it, their summed colour error under this share of the error without;
/// otherwise it is a haze the picture lacks and goes whole (its pixels
/// re-derived one by one would keep the noise between the layers and the
/// picture that happens to lie toward its colour).
const LENS_FIT: f32 = 0.85;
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
/// the eyes and the brows), the picture is aligned by those parts instead
/// ([`align_under`]), a pixel is judged only where a part beneath it, here
/// or one pixel away, differs from it by `DISTINCT` (over a dark lash a dark
/// frame would look shown either way), and it is shown there where the
/// picture holds its colour or explains it over that part at `SEEN_OPACITY`
/// at least (the soft, lighter line a picture draws a thin frame with).
/// Without `under`, each island is first aligned to the picture by the shift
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
                    let c = rgb(layer.get_pixel(x as u32, y as u32));
                    layer.get_pixel(x as u32, y as u32)[3] >= 128
                        && !guarded(x, y)
                        && under.is_none_or(|u| informative(c, u, x, y))
                })
                .collect();
            if judged.is_empty() {
                continue;
            }
            let shown_at = |x: i64, y: i64, shift: (i64, i64)| {
                let c = rgb(layer.get_pixel(x as u32, y as u32));
                match under {
                    Some(u) => shown_over(c, u, source, x, y, shift),
                    None => shows(source, c, x, y, shift),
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

/// Whether colour `c` at `(x, y)` can be told from the parts beneath it
/// (`under`): some part beneath, here or one pixel away, differs from it by
/// `DISTINCT`, or lies over nothing (the picture's background shows there,
/// judged by colour alone).
fn informative(c: [f32; 3], under: &RgbaImage, x: i64, y: i64) -> bool {
    NEAR.iter().any(|&(dx, dy)| match at(under, x + dx, y + dy) {
        Some(u) if u[3] >= FACE_OPAQUE => dot(sub(c, rgb(u)), sub(c, rgb(u))) >= DISTINCT * DISTINCT,
        Some(_) => true,
        None => false,
    })
}

/// Whether the picture, shifted by `(ox, oy)`, shows colour `c` at `(x, y)`
/// over the parts beneath (`under`): at the pixel or a neighbour where the
/// part beneath differs from `c` by `DISTINCT`, the picture holds a colour
/// within `SEEN_DISTANCE` of `c` or explains `c` over that part at
/// `SEEN_OPACITY` at least (`S ≈ a·c + (1 − a)·U`, the picture's colour
/// near the line from the part's colour through `c`). Where nothing lies
/// beneath, by colour alone.
fn shown_over(c: [f32; 3], under: &RgbaImage, source: &RgbaImage, x: i64, y: i64, (ox, oy): (i64, i64)) -> bool {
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
                let t = (dot(e, d) / len2).clamp(0.0, 1.0);
                let miss = sub(e, d.map(|v| v * t));
                near || (t >= SEEN_OPACITY && dot(miss, miss).sqrt() <= NEIGHBOUR_MISS * dot(e, e).sqrt() + 8.0)
            }
            _ => near,
        }
    })
}

/// The shift within ±`MAX_SHIFT` that best aligns the picture with the
/// parts beneath an accessory (`under`): the least mean colour difference
/// over the accessory's box grown by `ALIGN_MARGIN`, where something opaque
/// lies beneath, nothing is drawn above (`guard`) and the accessory's paint
/// is more than `ALIGN_CLEAR` away (the picture shows the accessory there,
/// the parts beneath do not). The layers of one decomposition sit alike off
/// the picture, so this places the accessory too, without letting a shift
/// slide a frame the picture lacks onto a lash it shows. `(0, 0)` without
/// such pixels; the smaller shift on a tie.
fn align_under(layer: &RgbaImage, under: &RgbaImage, source: &RgbaImage, guard: &[u8]) -> (i64, i64) {
    let Some((x0, y0, x1, y1)) = bbox(layer, 16) else {
        return (0, 0);
    };
    let (w, h) = (i64::from(layer.width()), i64::from(layer.height()));
    let painted = |x: i64, y: i64| at(layer, x, y).is_some_and(|p| p[3] >= 16);
    let mut fit = Vec::new();
    for y in (y0 - ALIGN_MARGIN).max(0)..(y1 + ALIGN_MARGIN).min(h) {
        for x in (x0 - ALIGN_MARGIN).max(0)..(x1 + ALIGN_MARGIN).min(w) {
            let covered = guard.get((y * w + x) as usize).is_some_and(|&g| g >= GUARD_ALPHA);
            let clear =
                !(-ALIGN_CLEAR..=ALIGN_CLEAR).any(|dy| (-ALIGN_CLEAR..=ALIGN_CLEAR).any(|dx| painted(x + dx, y + dy)));
            if let Some(u) = at(under, x, y).filter(|u| u[3] >= FACE_OPAQUE && !covered && clear) {
                fit.push((x, y, rgb(u)));
            }
        }
    }
    let mut best = (f32::INFINITY, (0i64, 0i64));
    if fit.is_empty() {
        return best.1;
    }
    for oy in -MAX_SHIFT..=MAX_SHIFT {
        for ox in -MAX_SHIFT..=MAX_SHIFT {
            let err: f32 = fit
                .iter()
                .map(|&(x, y, u)| match at(source, x + ox, y + oy).filter(|s| s[3] >= SHOWN) {
                    Some(s) => dot(sub(rgb(s), u), sub(rgb(s), u)).sqrt(),
                    None => 3.0f32.sqrt() * 255.0,
                })
                .sum::<f32>()
                / fit.len() as f32;
            let closer = ox * ox + oy * oy < best.1.0 * best.1.0 + best.1.1 * best.1.1;
            if err < best.0 || (err == best.0 && closer) {
                best = (err, (ox, oy));
            }
        }
    }
    best.1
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

/// What [`matte_lens`] did to an eyewear layer's translucent pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LensNote {
    /// How many translucent pixels were judged.
    pub judged: usize,
    /// How many lenses (connected runs of judged pixels) there were, and
    /// how many of them went whole as a haze the picture lacks.
    pub lenses: usize,
    pub cleared: usize,
    /// The share of the judged pixels' alpha that stayed (1 when none was
    /// judged).
    pub kept: f32,
}

/// Re-derives the alpha of the lenses of `eyewear` (glasses) from `source`
/// over `under`, the parts drawn beneath them composited. A translucent
/// pixel (alpha under 128) is judged unless it is the frames' own
/// antialiased edge (within `FRINGE` of an opaque pixel, its straight
/// colour the frame's, judged with the frame by [`clean_accessory`]), under
/// `guard` (what the rig draws above the glasses) or over no opaque part.
/// The picture is aligned by the parts beneath ([`align_under`]). Each lens
/// (a connected run of judged pixels) is first judged whole: it stays only
/// when the parts beneath with it over them come nearer the picture than
/// without it (`LENS_FIT`), else it goes as a haze the picture lacks. A lens
/// that stays keeps, pixel by pixel, the opacity that best explains the
/// picture, `S ≈ a·N + (1 − a)·U` for its colour `N` over the colour `U`
/// beneath, at most its own, as the nose's alpha is re-derived over the
/// face ([`matte_feature`]): the tint and highlights the picture shows.
pub(crate) fn matte_lens(eyewear: &mut RgbaImage, under: &RgbaImage, source: &RgbaImage, guard: &[u8]) -> LensNote {
    let (w, h) = eyewear.dimensions();
    let index = |x: i64, y: i64| (y as usize) * (w as usize) + x as usize;
    let guarded = |x: i64, y: i64| guard.get(index(x, y)).is_some_and(|&g| g >= GUARD_ALPHA);
    let opaque = |x: i64, y: i64| at(eyewear, x, y).is_some_and(|p| p[3] >= 128);
    let near_frame = |x: i64, y: i64| (-FRINGE..=FRINGE).any(|dy| (-FRINGE..=FRINGE).any(|dx| opaque(x + dx, y + dy)));
    let (ox, oy) = align_under(eyewear, under, source, guard);
    let mut judged = vec![false; (w as usize) * (h as usize)];
    for y in 0..i64::from(h) {
        for x in 0..i64::from(w) {
            let a = eyewear.get_pixel(x as u32, y as u32)[3];
            judged[index(x, y)] = a > 0
                && a < 128
                && !guarded(x, y)
                && !near_frame(x, y)
                && at(under, x, y).is_some_and(|u| u[3] >= FACE_OPAQUE);
        }
    }
    let mut note = LensNote { judged: judged.iter().filter(|&&j| j).count(), lenses: 0, cleared: 0, kept: 1.0 };
    let (mut before, mut after) = (0.0f64, 0.0f64);
    let mut labelled = vec![false; judged.len()];
    for sy in 0..i64::from(h) {
        for sx in 0..i64::from(w) {
            if !judged[index(sx, sy)] || labelled[index(sx, sy)] {
                continue;
            }
            // One lens: the judged pixels 8-connected to this one.
            let mut lens = Vec::new();
            let mut stack = vec![(sx, sy)];
            labelled[index(sx, sy)] = true;
            while let Some((x, y)) = stack.pop() {
                lens.push((x, y));
                for (dx, dy) in (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (dx, dy))) {
                    let (nx, ny) = (x + dx, y + dy);
                    let inside = nx >= 0 && ny >= 0 && nx < i64::from(w) && ny < i64::from(h);
                    if inside && judged[index(nx, ny)] && !labelled[index(nx, ny)] {
                        labelled[index(nx, ny)] = true;
                        stack.push((nx, ny));
                    }
                }
            }
            // Its colour error against the picture with it over the parts
            // beneath, and without it.
            let colours = |&(x, y): &(i64, i64)| {
                let n = eyewear.get_pixel(x as u32, y as u32);
                let u = rgb(at(under, x, y).expect("judged over an opaque part"));
                let s = at(source, x + ox, y + oy).filter(|s| s[3] >= SHOWN).map(rgb);
                (rgb(n), f32::from(n[3]) / 255.0, u, s)
            };
            let (mut with, mut without) = (0.0f32, 0.0f32);
            for p in &lens {
                let (n, a, u, s) = colours(p);
                let Some(s) = s else { continue };
                let over = [0, 1, 2].map(|i| a * n[i] + (1.0 - a) * u[i]);
                with += dot(sub(s, over), sub(s, over)).sqrt();
                without += dot(sub(s, u), sub(s, u)).sqrt();
            }
            let stays = with < LENS_FIT * without;
            note.lenses += 1;
            note.cleared += usize::from(!stays);
            let alphas: Vec<u8> = lens
                .iter()
                .map(|p| {
                    let (n, a, u, _) = colours(p);
                    let kept = if stays { a.min(explained_opacity(n, u, source, p.0 + ox, p.1 + oy)) } else { 0.0 };
                    (kept * 255.0).round() as u8
                })
                .collect();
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
        // haze See-through painted, and the lens goes whole; the frame and
        // its edge stay.
        let mut frame = RgbaImage::new(100, 100);
        ring(&mut frame, 50.0, 50.0, 26.0, 2.0, [40, 30, 30, 255]);
        let mut hazy = glasses.clone();
        let note = matte_lens(&mut hazy, &under, &composite(&under, &frame), &[]);
        assert!(note.kept == 0.0 && note.lenses == 1 && note.cleared == 1, "{note:?}");
        assert_eq!(hazy.get_pixel(50, 25)[3], 255, "the frame stays");
        assert_eq!(hazy.get_pixel(50, 26)[3], 60, "the frame's edge is the frame's to judge");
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
    fn lens_pixels_under_the_bangs_or_over_nothing_are_left_alone() {
        let (mut under, glasses) = lens_scene();
        // Nothing opaque under the lens's right half; the bangs over its top.
        rect(&mut under, 51, 0, 100, 100, [0, 0, 0, 0]);
        let mut guard = vec![0u8; 100 * 100];
        guard[..40 * 100].fill(255);
        let mut out = glasses.clone();
        let note = matte_lens(&mut out, &under, &under, &guard);
        assert_eq!(out.get_pixel(40, 35)[3], 60, "under the bangs");
        assert_eq!(out.get_pixel(58, 52)[3], 60, "over nothing");
        assert_eq!(out.get_pixel(35, 60)[3], 0, "judged: the picture shows no tint");
        assert!(note.judged > 0 && note.kept == 0.0, "{note:?}");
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
}

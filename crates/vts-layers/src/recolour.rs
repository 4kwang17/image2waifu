//! Recolouring the paint a decomposition invented for a hair layer's
//! unseen parts.
//!
//! See-through paints every layer whole, hidden parts included, and where
//! it could not see the hair it often painted it grey: the sample's back
//! hair is black where the picture shows it and grey below the face and
//! behind the neck, where the picture shows the face, the body, or black
//! hair the layer got wrong. On a turn or a sway that grey comes into view.
//!
//! [`recolour_unseen`] learns the layer's colours from the pixels the
//! source picture confirms (nothing drawn in front covers them, their
//! colour appears in the picture at or next to them, and the picture is
//! smooth there, not line art), trimmed to the bulk of their brightness,
//! and moves every solid pixel the picture does not confirm whose
//! brightness lies above that range (or far below it), or whose hue differs
//! from theirs at its brightness, toward them, with the translucent fringe
//! beside such pixels. The movers are matched by brightness rank (the
//! darkest takes the darkest confirmed colour, and so on), so the painted
//! strands keep their shading. A pixel is moved by how far it lies, so no
//! edge appears where recolouring starts, and line art and the layer's
//! antialiased outline stay.
//!
//! This design's own; `docs/design/rig.md` 3.1 describes it.

use image::{Rgba, RgbaImage};

/// A layer pixel counts when at least this opaque, ...
const SOLID: u8 = 200;
/// ... and the picture can show it only where what is drawn in front of it
/// is less opaque than this, within `REACH` pixels (it shows that part
/// there: line art and shading of the face or the bangs, and their
/// outlines, would confirm a grey).
const COVERED: u8 = 128;
/// The picture confirms a pixel when it holds a colour within this RGB
/// distance of the pixel's at or within `REACH` pixels of it (the layers sit
/// a pixel or two off the picture), and is itself opaque there.
const CONFIRM: f32 = 36.0;
const REACH: i64 = 2;
const SHOWN: u8 = 128;
/// Fewer confirmed pixels than this teach nothing: the layer is left alone.
const MIN_CONFIRMED: usize = 200;
/// The layer's colours are learnt only where the picture is smooth (the
/// luma's standard deviation over 5 x 5 pixels under `SMOOTH`): antialiased
/// line art confirms a little of every grey. They are trimmed to their
/// brightness percentiles `TRIM_LO..TRIM_HI` and binned by luma into
/// `BINS` bins for their hue.
const SMOOTH: f32 = 16.0;
const TRIM_LO: f32 = 0.03;
const TRIM_HI: f32 = 0.97;
const BINS: usize = 32;
/// An unconfirmed pixel moves as far as its luma lies above the trimmed
/// range (all the way from `LUMA_OVER` levels over), below it (from
/// `LUMA_UNDER` under: dark line art in hidden strands stays), or its hue
/// (colour less luma) from the confirmed hue at its luma (all the way from
/// `HUE_TO` on, none below `HUE_FROM`) while it is greyer than that hue: a
/// more colourful pixel is an ornament (silver's hair flowers under the
/// bangs), not the grey a decomposition fills hidden hair with.
const LUMA_OVER: f32 = 16.0;
const LUMA_UNDER: f32 = 40.0;
const HUE_FROM: f32 = 12.0;
const HUE_TO: f32 = 24.0;
/// A translucent pixel (whose straight colour the picture cannot judge)
/// moves only beside a moved solid pixel, within this many pixels.
const FRINGE: i64 = 2;

/// What [`recolour_unseen`] did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Recolour {
    /// Too few pixels are confirmed by the picture to learn the colours.
    TooFewConfirmed { confirmed: usize },
    /// `moved` pixels (at least partly) were moved toward the `confirmed`
    /// pixels' colours.
    Done { confirmed: usize, moved: usize },
}

fn luma(c: [f32; 3]) -> f32 {
    0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
}

fn rgb(p: &Rgba<u8>) -> [f32; 3] {
    [f32::from(p[0]), f32::from(p[1]), f32::from(p[2])]
}

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn smoothstep(e0: f32, e1: f32, v: f32) -> f32 {
    let s = ((v - e0) / (e1 - e0)).clamp(0.0, 1.0);
    s * s * (3.0 - 2.0 * s)
}

/// Recolours what of `layer` the picture `source` (same size) does not
/// confirm and whose colour lies far from what it does confirm (see the
/// module); `cover` is the alpha of what is drawn in front of the layer,
/// row by row (empty: nothing). Alpha is never changed.
pub(crate) fn recolour_unseen(layer: &mut RgbaImage, source: &RgbaImage, cover: &[u8]) -> Recolour {
    let (w, h) = layer.dimensions();
    // Covered: what is drawn in front shows there, or close enough for the
    // picture's colour a pixel is compared with to be its outline (the
    // sample's jaw line confirmed a dotted grey trail beside it).
    let covered = {
        let mut out = vec![false; (w as usize) * (h as usize)];
        for y in 0..i64::from(h) {
            for x in 0..i64::from(w) {
                if !cover.get((y * i64::from(w) + x) as usize).is_some_and(|&a| a >= COVERED) {
                    continue;
                }
                for sy in (y - REACH).max(0)..=(y + REACH).min(i64::from(h) - 1) {
                    for sx in (x - REACH).max(0)..=(x + REACH).min(i64::from(w) - 1) {
                        out[(sy * i64::from(w) + sx) as usize] = true;
                    }
                }
            }
        }
        out
    };
    let confirmed_at = |x: u32, y: u32| -> bool {
        if covered[(y as usize) * (w as usize) + x as usize] {
            return false;
        }
        let c = rgb(layer.get_pixel(x, y));
        for dy in -REACH..=REACH {
            for dx in -REACH..=REACH {
                let (sx, sy) = (i64::from(x) + dx, i64::from(y) + dy);
                if sx < 0 || sy < 0 || sx >= i64::from(w) || sy >= i64::from(h) {
                    continue;
                }
                let s = source.get_pixel(sx as u32, sy as u32);
                if s[3] >= SHOWN && dist(rgb(s), c) <= CONFIRM {
                    return true;
                }
            }
        }
        false
    };
    // The picture's local luma spread, over 5 x 5 pixels.
    let spread = |x: u32, y: u32| -> f32 {
        let (mut n, mut sum, mut sq) = (0.0f32, 0.0f32, 0.0f32);
        for sy in y.saturating_sub(2)..(y + 3).min(h) {
            for sx in x.saturating_sub(2)..(x + 3).min(w) {
                let l = luma(rgb(source.get_pixel(sx, sy)));
                n += 1.0;
                sum += l;
                sq += l * l;
            }
        }
        (sq / n - (sum / n).powi(2)).max(0.0).sqrt()
    };
    // The colours of the solid pixels the picture confirms in its smooth
    // parts.
    let mut confirmed: Vec<[f32; 3]> = Vec::new();
    for y in 0..h {
        for x in 0..w {
            if layer.get_pixel(x, y)[3] >= SOLID && confirmed_at(x, y) && spread(x, y) < SMOOTH {
                confirmed.push(rgb(layer.get_pixel(x, y)));
            }
        }
    }
    if confirmed.len() < MIN_CONFIRMED {
        return Recolour::TooFewConfirmed { confirmed: confirmed.len() };
    }
    let count = confirmed.len();
    confirmed.sort_by(|a, b| luma(*a).total_cmp(&luma(*b)));
    let trimmed = &confirmed[((count as f32 * TRIM_LO) as usize)..((count as f32 * TRIM_HI) as usize).max(1)];
    let (lo, hi) = (luma(trimmed[0]), luma(trimmed[trimmed.len() - 1]));
    // The confirmed hue (colour less luma) by luma bin.
    let hue = |c: [f32; 3]| {
        let l = luma(c);
        [c[0] - l, c[1] - l, c[2] - l]
    };
    let bin = |l: f32| ((l / 256.0 * BINS as f32) as usize).min(BINS - 1);
    let mut sums = vec![([0.0f32; 3], 0usize); BINS];
    for c in trimmed {
        let (b, h) = (bin(luma(*c)), hue(*c));
        for (sum, v) in sums[b].0.iter_mut().zip(h) {
            *sum += v;
        }
        sums[b].1 += 1;
    }
    let filled: Vec<(usize, [f32; 3])> =
        sums.iter().enumerate().filter(|(_, (_, n))| *n > 0).map(|(b, (s, n))| (b, s.map(|v| v / *n as f32))).collect();
    let hue_at = |l: f32| {
        let b = bin(l.clamp(lo, hi));
        filled.iter().min_by_key(|(fb, _)| fb.abs_diff(b)).map_or([0.0; 3], |f| f.1)
    };
    let weight = |c: [f32; 3]| {
        let l = luma(c);
        let over = smoothstep(0.0, LUMA_OVER, l - hi);
        let under = smoothstep(0.0, LUMA_UNDER, lo - l);
        let (own, theirs) = (hue(c), hue_at(l));
        let norm = |h: [f32; 3]| (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt();
        let greyer = smoothstep(norm(theirs) + 8.0, norm(theirs) - 4.0, norm(own));
        let off = smoothstep(HUE_FROM, HUE_TO, dist(own, theirs)) * greyer;
        over.max(under).max(off)
    };
    // Every solid pixel the picture does not confirm, by how far it lies;
    // then the translucent fringe beside them.
    let index = |x: u32, y: u32| (y as usize) * (w as usize) + x as usize;
    let mut solid = vec![0.0f32; (w as usize) * (h as usize)];
    let mut movers: Vec<(u32, u32, f32, f32)> = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let p = layer.get_pixel(x, y);
            if p[3] < SOLID {
                continue;
            }
            let c = rgb(p);
            let wgt = weight(c);
            if wgt > 0.0 && !confirmed_at(x, y) {
                solid[index(x, y)] = wgt;
                movers.push((x, y, luma(c), wgt));
            }
        }
    }
    for y in 0..h {
        for x in 0..w {
            let p = layer.get_pixel(x, y);
            if p[3] == 0 || p[3] >= SOLID {
                continue;
            }
            let mut near = 0.0f32;
            for sy in (i64::from(y) - FRINGE).max(0)..(i64::from(y) + FRINGE + 1).min(i64::from(h)) {
                for sx in (i64::from(x) - FRINGE).max(0)..(i64::from(x) + FRINGE + 1).min(i64::from(w)) {
                    near = near.max(solid[index(sx as u32, sy as u32)]);
                }
            }
            let c = rgb(p);
            let wgt = weight(c).min(near);
            if wgt > 0.0 {
                movers.push((x, y, luma(c), wgt));
            }
        }
    }
    // Brightness rank among the movers -> the trimmed confirmed colour of
    // the same rank.
    let mut order: Vec<usize> = (0..movers.len()).collect();
    order.sort_by(|&a, &b| movers[a].2.total_cmp(&movers[b].2));
    let last = (trimmed.len() - 1) as f32;
    let span = (movers.len().max(2) - 1) as f32;
    for (rank, &i) in order.iter().enumerate() {
        let (x, y, _, wgt) = movers[i];
        let target = trimmed[((rank as f32 / span) * last).round() as usize];
        let p = layer.get_pixel_mut(x, y);
        for k in 0..3 {
            let v = f32::from(p[k]) * (1.0 - wgt) + target[k] * wgt;
            p[k] = v.round().clamp(0.0, 255.0) as u8;
        }
    }
    Recolour::Done { confirmed: count, moved: movers.len() }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DARK: [u8; 4] = [40, 36, 44, 255];
    const GREY: [u8; 4] = [150, 150, 150, 255];
    const SKIN: [u8; 4] = [250, 220, 200, 255];

    /// A 60 x 60 back hair: dark at the top (y < 30), painted grey below. The
    /// picture shows the dark top and, below, skin on the left (the face in
    /// front: the cover) and dark hair on the right (the layer got it wrong).
    fn scene() -> (RgbaImage, RgbaImage, Vec<u8>) {
        let layer = RgbaImage::from_fn(60, 60, |x, y| {
            let shade = (x % 7) as u8 * 3;
            let base = if y < 30 { DARK } else { GREY };
            Rgba([base[0] + shade, base[1] + shade, base[2] + shade, 255])
        });
        let source = RgbaImage::from_fn(60, 60, |x, y| if y < 30 || x >= 30 { Rgba(DARK) } else { Rgba(SKIN) });
        let cover = (0..60 * 60).map(|i| if i / 60 >= 30 && i % 60 < 30 { 255 } else { 0 }).collect();
        (layer, source, cover)
    }

    #[test]
    fn grey_paint_the_picture_does_not_show_takes_the_hairs_colours() {
        let (mut layer, source, cover) = scene();
        let before = layer.clone();
        let done = recolour_unseen(&mut layer, &source, &cover);
        assert!(matches!(done, Recolour::Done { moved, .. } if moved > 1000), "{done:?}");
        // The grey below (hidden behind skin, or wrongly painted where the
        // picture shows dark hair) is dark now, with its shading kept in
        // order; the confirmed top is untouched; alpha never changes.
        for y in 34..60 {
            for x in 0..60 {
                let p = layer.get_pixel(x, y);
                assert!(luma(rgb(p)) < 70.0, "({x}, {y}) {p:?}");
            }
        }
        let l = |x, y| luma(rgb(layer.get_pixel(x, y)));
        assert!(l(0, 50) <= l(6, 50), "brightness order kept");
        for y in 0..28 {
            for x in 0..60 {
                assert_eq!(layer.get_pixel(x, y), before.get_pixel(x, y));
            }
        }
        assert!(layer.pixels().zip(before.pixels()).all(|(a, b)| a[3] == b[3]));
    }

    #[test]
    fn hidden_paint_in_the_hairs_own_colours_stays() {
        // The bottom is hidden behind skin but painted like the top: nothing
        // to recolour.
        let (_, source, cover) = scene();
        let mut layer = RgbaImage::from_fn(60, 60, |x, _| {
            let shade = (x % 7) as u8 * 3;
            Rgba([DARK[0] + shade, DARK[1] + shade, DARK[2] + shade, 255])
        });
        let before = layer.clone();
        assert!(matches!(recolour_unseen(&mut layer, &source, &cover), Recolour::Done { moved: 0, .. }));
        assert_eq!(layer, before);
    }

    #[test]
    fn a_hidden_ornament_keeps_its_colours() {
        // Lavender hair whose hidden part (covered) holds a grey patch and a
        // pink flower: the grey takes the hair's hue, the flower stays.
        const HAIR: [u8; 4] = [200, 188, 222, 255];
        const PINK: [u8; 4] = [250, 175, 200, 255];
        const NEUTRAL: [u8; 4] = [196, 196, 196, 255];
        let shaded = |x: u32| {
            let s = (x % 7) as u8 * 3;
            Rgba([HAIR[0] + s, HAIR[1] + s, HAIR[2] + s, 255])
        };
        let mut layer = RgbaImage::from_fn(60, 60, |x, y| match (x, y) {
            (_, 0..30) => shaded(x),
            (0..30, _) => Rgba(NEUTRAL),
            _ => Rgba(PINK),
        });
        let source = RgbaImage::from_fn(60, 60, |x, y| if y < 30 { shaded(x) } else { Rgba(SKIN) });
        let cover: Vec<u8> = (0..60 * 60).map(|i| if i / 60 >= 30 { 255 } else { 0 }).collect();
        recolour_unseen(&mut layer, &source, &cover);
        let p = layer.get_pixel(10, 50);
        assert!(p[2] > p[1] + 15, "the grey took the hair's hue: {p:?}");
        assert_eq!(layer.get_pixel(50, 50), &Rgba(PINK));
    }

    #[test]
    fn a_layer_the_picture_barely_confirms_is_left_alone() {
        let mut layer = RgbaImage::from_pixel(20, 20, Rgba(GREY));
        let source = RgbaImage::from_pixel(20, 20, Rgba(SKIN));
        let before = layer.clone();
        assert_eq!(recolour_unseen(&mut layer, &source, &[]), Recolour::TooFewConfirmed { confirmed: 0 });
        assert_eq!(layer, before);
    }

    #[test]
    fn what_is_drawn_in_front_confirms_nothing() {
        // Regression: line art and shading of the face and the bangs drawn
        // over the sample's back hair confirmed its grey. A grey layer whose
        // grey the picture shows only where something covers it keeps
        // nothing confirmed there.
        let mut layer = RgbaImage::from_fn(60, 60, |_, y| if y < 30 { Rgba(DARK) } else { Rgba(GREY) });
        let source = RgbaImage::from_fn(60, 60, |_, y| if y < 30 { Rgba(DARK) } else { Rgba(GREY) });
        let cover: Vec<u8> = (0..60 * 60).map(|i| if i / 60 >= 30 { 255 } else { 0 }).collect();
        let done = recolour_unseen(&mut layer, &source, &cover);
        assert!(matches!(done, Recolour::Done { moved, .. } if moved >= 30 * 60), "{done:?}");
        assert!(luma(rgb(layer.get_pixel(10, 50))) < 70.0);
    }
}

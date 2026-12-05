//! A lower lid line painted by the rigger for an eye whose layer set has
//! none to speak of (`docs/design/rig.md` 3.8).
//!
//! A smiling open eye lifts its lower lid (`EyeSmile`): the white's lower
//! half rises into an arc and the iris, clipped to it, loses its bottom.
//! With a drawn lower lash that edge is a lid. A decomposition often gives
//! none (the picture's lower lid is a faint edge of the white, or a speck),
//! and then the eye is simply cut off along the arc. The rigger paints the
//! lid's line along the white's lower edge instead, in the upper lash's
//! colour, shown only while the eye smiles open, so the model at rest
//! still looks as the picture does.

use image::{Rgba, RgbaImage};
use vts_layers::{LayerSet, Role, Side};

use crate::profile::{CROP_ALPHA, LID_ALPHA, LID_DRAWN, LID_INK, LID_THICK, LID_THICK_MIN, OPAQUE_ALPHA};
use crate::raster::alpha_box;

/// Paints `lash_lower_L` and `lash_lower_R` for the eyes of `set` whose
/// lower lash is absent or spans less than `LID_DRAWN` of the eye's width:
/// a line along the white's lower edge, thickest in the middle and fading
/// to the corners. `None` when no eye needs one.
pub(crate) fn paint(set: &LayerSet) -> Option<Vec<(Side, RgbaImage)>> {
    let mut out = Vec::new();
    for side in Side::BOTH {
        let Some(white) = set.get(Role::Eye(side)) else { continue };
        let Some(eye) = alpha_box(white, OPAQUE_ALPHA).or_else(|| alpha_box(white, CROP_ALPHA)) else { continue };
        let drawn = set.get(Role::LashLower(side)).and_then(|lash| alpha_box(lash, OPAQUE_ALPHA));
        if drawn.is_some_and(|lash| lash.w() >= LID_DRAWN * eye.w()) {
            continue;
        }
        let (x0, x1) = (eye.x0 as u32, (eye.x1 as u32).min(white.width()));
        // The white's lower edge in each column, smoothed: a soft edge
        // steps from column to column.
        let edge: Vec<Option<f32>> = (x0..x1)
            .map(|x| {
                (0..white.height()).rev().find(|&y| white.get_pixel(x, y)[3] >= OPAQUE_ALPHA).map(|y| y as f32 + 1.0)
            })
            .collect();
        let smooth = |i: usize| -> Option<f32> {
            edge[i]?;
            let near: Vec<f32> = edge[i.saturating_sub(2)..(i + 3).min(edge.len())].iter().flatten().copied().collect();
            Some(near.iter().sum::<f32>() / near.len() as f32)
        };
        let ink = ink(set.get(Role::Lash(side)));
        let thick = (LID_THICK * eye.h()).max(LID_THICK_MIN);
        let half = (eye.w() / 2.0).max(1e-3);
        let mut img = RgbaImage::new(white.width(), white.height());
        let mut painted = false;
        for (i, x) in (x0..x1).enumerate() {
            let Some(bottom) = smooth(i) else { continue };
            let u = ((x as f32 + 0.5 - eye.cx()) / half).clamp(-1.0, 1.0);
            // Full in the middle, gone at the corners, where the upper
            // lash's ends already close the eye.
            let strength = (1.0 - u * u).max(0.0).sqrt();
            let (top, t) = (bottom - thick * strength, thick * strength);
            if t < 0.25 {
                continue;
            }
            for y in (top.floor().max(0.0) as u32)..(bottom.ceil() as u32).min(white.height()) {
                // How much of this pixel the line covers.
                let cover = ((y as f32 + 1.0).min(bottom) - (y as f32).max(top)).clamp(0.0, 1.0);
                let alpha = (LID_ALPHA * strength.sqrt() * cover * 255.0).round() as u8;
                if alpha > 0 {
                    img.put_pixel(x, y, Rgba([ink[0], ink[1], ink[2], alpha]));
                    painted = true;
                }
            }
        }
        if painted {
            out.push((side, img));
        }
    }
    (!out.is_empty()).then_some(out)
}

/// The line's colour: the upper lash's own (the mean of its opaque
/// pixels), or `LID_INK` without one.
fn ink(lash: Option<&RgbaImage>) -> [u8; 3] {
    let (mut sum, mut count) = ([0u64; 3], 0u64);
    for p in lash.into_iter().flat_map(RgbaImage::pixels).filter(|p| p[3] >= OPAQUE_ALPHA) {
        count += 1;
        for i in 0..3 {
            sum[i] += u64::from(p[i]);
        }
    }
    if count == 0 { LID_INK } else { std::array::from_fn(|i| (sum[i] / count) as u8) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set_with(lower: Option<(u32, u32)>) -> LayerSet {
        let mut set = LayerSet::new(200, 100);
        let mut white = RgbaImage::new(200, 100);
        let mut lash = RgbaImage::new(200, 100);
        for x in 40..100 {
            for y in 30..60 {
                white.put_pixel(x, y, Rgba([255, 255, 255, 255]));
            }
            for y in 26..30 {
                lash.put_pixel(x, y, Rgba([80, 30, 40, 255]));
            }
        }
        set.insert(Role::Eye(Side::Left), white).unwrap();
        set.insert(Role::Lash(Side::Left), lash).unwrap();
        if let Some((from, to)) = lower {
            let mut lower = RgbaImage::new(200, 100);
            for x in from..to {
                lower.put_pixel(x, 59, Rgba([20, 20, 20, 255]));
            }
            set.insert(Role::LashLower(Side::Left), lower).unwrap();
        }
        set
    }

    #[test]
    fn an_eye_without_a_lower_lash_gets_a_lid_line_along_its_whites_lower_edge() {
        for lower in [None, Some((68, 71))] {
            let painted = paint(&set_with(lower)).expect("a lid for the eye that has none");
            assert_eq!(painted.len(), 1);
            let (side, img) = &painted[0];
            assert_eq!(*side, Side::Left);
            // In the lash's colour, on the white's last rows, strongest in
            // the middle and gone at the corners.
            let middle = img.get_pixel(70, 59);
            assert_eq!([middle[0], middle[1], middle[2]], [80, 30, 40]);
            assert!(middle[3] > 180, "{middle:?}");
            assert!(img.get_pixel(40, 59)[3] < 40, "faint at the corner");
            assert_eq!(img.get_pixel(70, 60)[3], 0, "nothing under the white");
            assert_eq!(img.get_pixel(70, 50)[3], 0, "a line, not a fill");
        }
    }

    #[test]
    fn a_drawn_lower_lash_is_left_alone() {
        assert!(paint(&set_with(Some((45, 95)))).is_none());
        assert!(paint(&LayerSet::new(10, 10)).is_none());
    }
}

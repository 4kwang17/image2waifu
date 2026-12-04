//! A blush painted by the rigger for a layer set that has none
//! (`docs/design/rig.md` 3.8).
//!
//! A decomposition gives no blush layer (See-through has no such tag; what
//! the picture shows of one is baked into the face), so `ParamCheek` had
//! nothing to fade, `smile` and `laugh` lost their flush, and `shy`, whose
//! look rests on it, was dropped from every such model. The rigger paints a
//! soft blush under each eye instead, hidden at rest so the model still
//! looks as the picture does.

use image::{Rgba, RgbaImage};
use vts_layers::{LayerSet, Role, Side};

use crate::profile::{
    BLUSH_ALPHA, BLUSH_BELOW, BLUSH_OUT, BLUSH_PINK, BLUSH_RX, BLUSH_RY, BLUSH_TINT, CROP_ALPHA, OPAQUE_ALPHA,
};
use crate::raster::alpha_box;

/// The face under a painted blush counts as skin when this opaque.
const SKIN_ALPHA: u8 = 250;

/// Paints `blush_L` and `blush_R` for `set`: under each eye, an ellipse
/// along the line through the eyes (a tilted head tilts them), in the
/// cheek's own skin colour tinted pink, fading to nothing at its rim and
/// only as opaque as the face is there. A side whose cheek is off the face
/// gets none; `None` when neither side has one or a layer needed is absent.
pub(crate) fn paint(set: &LayerSet) -> Option<Vec<(Side, RgbaImage)>> {
    let face = set.get(Role::Face)?;
    let eye = |side| {
        let img = set.get(Role::Eye(side))?;
        alpha_box(img, OPAQUE_ALPHA).or_else(|| alpha_box(img, CROP_ALPHA))
    };
    let (left, right) = (eye(Side::Left)?, eye(Side::Right)?);
    // Along the eyes (toward the character's left, the viewer's right) and
    // down the face.
    let (dx, dy) = (left.cx() - right.cx(), left.cy() - right.cy());
    let len = (dx * dx + dy * dy).sqrt();
    if len < 1.0 {
        return None;
    }
    let along = [dx / len, dy / len];
    let down = [-along[1], along[0]];

    let mut out = Vec::new();
    for (side, eye, outward) in [(Side::Left, left, 1.0), (Side::Right, right, -1.0)] {
        let (rx, ry) = (BLUSH_RX * eye.w(), BLUSH_RY * eye.w());
        let below = eye.h() / 2.0 + BLUSH_BELOW * eye.w();
        let c = [
            eye.cx() + down[0] * below + along[0] * outward * BLUSH_OUT * eye.w(),
            eye.cy() + down[1] * below + along[1] * outward * BLUSH_OUT * eye.w(),
        ];
        // Each pixel of the ellipse: its strength (1 at the centre, 0 at
        // the rim) and the face under it.
        let reach = rx.max(ry).ceil() as i64 + 1;
        let mut pixels = Vec::new();
        let (mut skin, mut skin_px) = ([0.0f64; 3], 0usize);
        for y in (c[1] as i64 - reach)..=(c[1] as i64 + reach) {
            for x in (c[0] as i64 - reach)..=(c[0] as i64 + reach) {
                if x < 0 || y < 0 || x >= i64::from(face.width()) || y >= i64::from(face.height()) {
                    continue;
                }
                let p = [x as f32 + 0.5 - c[0], y as f32 + 0.5 - c[1]];
                let (u, v) = ((p[0] * along[0] + p[1] * along[1]) / rx, (p[0] * down[0] + p[1] * down[1]) / ry);
                let r2 = u * u + v * v;
                if r2 >= 1.0 {
                    continue;
                }
                let f = face.get_pixel(x as u32, y as u32);
                if f[3] >= SKIN_ALPHA {
                    skin_px += 1;
                    for i in 0..3 {
                        skin[i] += f64::from(f[i]);
                    }
                }
                pixels.push((x as u32, y as u32, (1.0 - r2) * (1.0 - r2) * f32::from(f[3]) / 255.0));
            }
        }
        if skin_px == 0 {
            continue;
        }
        let colour: [u8; 3] = std::array::from_fn(|i| {
            let skin = (skin[i] / skin_px as f64) as f32;
            (skin + (f32::from(BLUSH_PINK[i]) - skin) * BLUSH_TINT).round() as u8
        });
        let mut img = RgbaImage::new(face.width(), face.height());
        for (x, y, strength) in pixels {
            let alpha = (BLUSH_ALPHA * strength * 255.0).round() as u8;
            if alpha > 0 {
                img.put_pixel(x, y, Rgba([colour[0], colour[1], colour[2], alpha]));
            }
        }
        if alpha_box(&img, CROP_ALPHA).is_some() {
            out.push((side, img));
        }
    }
    (!out.is_empty()).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SKIN: [u8; 4] = [250, 225, 210, 255];

    fn set_with_eyes(left: (u32, u32), right: (u32, u32)) -> LayerSet {
        let mut set = LayerSet::new(400, 400);
        set.insert(Role::Face, RgbaImage::from_fn(400, 400, |x, _| Rgba(if x < 300 { SKIN } else { [0; 4] }))).unwrap();
        for (side, (x0, y0)) in [(Side::Left, left), (Side::Right, right)] {
            let eye = RgbaImage::from_fn(400, 400, |x, y| {
                Rgba(if (x0..x0 + 40).contains(&x) && (y0..y0 + 20).contains(&y) { [255; 4] } else { [0; 4] })
            });
            set.insert(Role::Eye(side), eye).unwrap();
        }
        set
    }

    /// The alpha-weighted centre of a painted blush, and its peak alpha.
    fn centre(img: &RgbaImage) -> ([f32; 2], u8) {
        let (mut sum, mut mass, mut peak) = ([0.0f32; 2], 0.0f32, 0u8);
        for (x, y, p) in img.enumerate_pixels() {
            let a = f32::from(p[3]);
            sum = [sum[0] + a * (x as f32 + 0.5), sum[1] + a * (y as f32 + 0.5)];
            mass += a;
            peak = peak.max(p[3]);
        }
        ([sum[0] / mass, sum[1] / mass], peak)
    }

    #[test]
    fn a_blush_is_painted_under_each_eye_in_tinted_skin() {
        let painted = paint(&set_with_eyes((220, 180), (120, 180))).expect("painted");
        assert_eq!(painted.iter().map(|(side, _)| *side).collect::<Vec<_>>(), [Side::Left, Side::Right]);
        for ((_, img), eye_cx) in painted.iter().zip([240.0, 140.0]) {
            let (c, peak) = centre(img);
            // 0.3 eye widths (12 px) under the eye's lower edge (y 200),
            // 0.08 (3.2 px) toward the ear.
            assert!((c[1] - 212.0).abs() < 1.0, "centre y {}", c[1]);
            assert!((c[0] - eye_cx).abs() < 4.5 && (c[0] - eye_cx).abs() > 2.0, "centre x {} for {eye_cx}", c[0]);
            assert_eq!(peak, 152, "0.6 at the middle, rounded on the pixel grid");
            let p = img.get_pixel(c[0] as u32, c[1] as u32);
            assert!(p[0] > p[1] + 80 && p[0] > p[2] + 60, "pinker than the skin: {p:?}");
        }
    }

    #[test]
    fn a_tilted_head_tilts_its_blush_and_a_cheek_off_the_face_gets_none() {
        // The left eye 40 px lower: "down the face" leans toward the left.
        let painted = paint(&set_with_eyes((220, 220), (120, 180))).expect("painted");
        let (c, _) = centre(&painted[1].1);
        assert!(c[0] < 140.0 - 3.0, "the right blush moved with the tilt, to x {}", c[0]);
        // The face ends at x 300: an eye beyond it has no cheek to blush.
        let painted = paint(&set_with_eyes((330, 180), (120, 180))).expect("painted");
        assert_eq!(painted.iter().map(|(side, _)| *side).collect::<Vec<_>>(), [Side::Right]);
    }
}

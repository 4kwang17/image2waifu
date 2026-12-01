//! Measurements (`docs/design/rig.md` 3.2): what the rig reads off the
//! layers' alpha. Every length is canvas pixels, `y` down.
//!
//! The landmark rules (eye row, chin, head unit `hh`) follow Iki's
//! `packages/editor/src/auto-rig/head.ts` and `context.ts` in spirit; the
//! rejections follow its `checks.ts`.

use std::collections::BTreeMap;

use image::RgbaImage;
use vts_layers::{LayerSet, Role, Side};

use crate::RigError;
use crate::geom::Bounds;
use crate::profile::{
    CHIN_BAND, CROP_ALPHA, HEAD_DEPTH, HEAD_DEPTH_MAX, HEAD_EAR_CLEAR, HEAD_HEIGHT, HEAD_MIN_WIDTH, HEAD_WIDTH,
    IRIS_FALLBACK, MIN_FACE_PX, OPAQUE_ALPHA, SHOULDER_FALLBACK, SHOULDER_SPAN, SIDE_ROOT_FALLBACK,
};
use crate::raster::{alpha_box, luma};

/// Every optional role, in paint order: absent ones are listed in the report.
pub(crate) const OPTIONAL_ROLES: [Role; 19] = [
    Role::HairBack,
    Role::Body,
    Role::Arm(Side::Left),
    Role::Arm(Side::Right),
    Role::Blush(Side::Left),
    Role::Blush(Side::Right),
    Role::Nose,
    Role::Iris(Side::Left),
    Role::Iris(Side::Right),
    Role::LashLower(Side::Left),
    Role::LashLower(Side::Right),
    Role::Lash(Side::Left),
    Role::Lash(Side::Right),
    Role::Brow(Side::Left),
    Role::Brow(Side::Right),
    Role::Eyewear,
    Role::HairSide(Side::Left),
    Role::HairSide(Side::Right),
    Role::HairFront,
];

/// Index of a side in `[left, right]` arrays.
pub(crate) fn si(side: Side) -> usize {
    match side {
        Side::Left => 0,
        Side::Right => 1,
    }
}

/// One usable layer: its pixels, crop box (alpha >= 8) and landmark box
/// (alpha >= 128, else the crop box).
#[derive(Debug, Clone)]
pub(crate) struct Layer<'a> {
    pub img: &'a RgbaImage,
    pub crop: Bounds,
    pub lbox: Bounds,
    /// No pixel reaches alpha 128: the landmark box fell back to the crop.
    pub faint: bool,
}

/// The usable layers of a set, in paint order.
#[derive(Debug, Clone)]
pub(crate) struct Layers<'a> {
    pub width: u32,
    pub height: u32,
    map: BTreeMap<Role, Layer<'a>>,
}

impl<'a> Layers<'a> {
    /// Reads every layer's boxes. A required layer with no pixel of alpha of
    /// at least 8 is an error; an optional one is dropped (noted in
    /// `dropped`), as is every optional role the set lacks.
    pub fn collect(set: &'a LayerSet, dropped: &mut Vec<String>) -> Result<Self, RigError> {
        let mut map = BTreeMap::new();
        for (role, img) in set.iter() {
            let Some(crop) = alpha_box(img, CROP_ALPHA) else {
                if Role::REQUIRED.contains(&role) {
                    return Err(RigError::EmptyLayer(role));
                }
                dropped.push(format!("{role}: no pixel with alpha >= {CROP_ALPHA}"));
                continue;
            };
            let opaque = alpha_box(img, OPAQUE_ALPHA);
            map.insert(role, Layer { img, crop, lbox: opaque.unwrap_or(crop), faint: opaque.is_none() });
        }
        for role in OPTIONAL_ROLES {
            if set.get(role).is_none() {
                dropped.push(format!("{role}: absent"));
            }
        }
        Ok(Self { width: set.width(), height: set.height(), map })
    }

    pub fn get(&self, role: Role) -> Option<&Layer<'a>> {
        self.map.get(&role)
    }

    pub fn has(&self, role: Role) -> bool {
        self.map.contains_key(&role)
    }

    /// Drops a layer the rig cannot use after all.
    pub fn remove(&mut self, role: Role) {
        self.map.remove(&role);
    }

    pub fn iter(&self) -> impl Iterator<Item = (Role, &Layer<'a>)> {
        self.map.iter().map(|(r, l)| (*r, l))
    }

    /// The landmark box of a role the set must have.
    fn required(&self, role: Role) -> &Layer<'a> {
        self.map.get(&role).expect("required roles are checked before measuring")
    }
}

/// The head ellipsoid the turn projects onto (3.5): centre and semi-axes on
/// the canvas, and its depth at the centre, pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Head {
    pub c: [f32; 2],
    pub r: [f32; 2],
    pub depth: f32,
}

/// The measurements of 3.2.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Measure {
    pub width: f32,
    pub height: f32,
    /// The face's centre line: the mean x-centre of the eye whites.
    pub axis_x: f32,
    /// The face's opaque box and width.
    pub face: Bounds,
    pub face_w: f32,
    pub face_top: f32,
    /// The eye row: mean y-centre of the irises, else of the eye whites.
    pub eye_y: f32,
    pub chin_y: f32,
    /// The head unit, chin to eye row, at least 1.
    pub hh: f32,
    /// Landmark boxes of the eye whites, `[left, right]`.
    pub eye: [Bounds; 2],
    pub iris_w: [f32; 2],
    pub mouth: Bounds,
    /// Where the closed mouth parts (3.6).
    pub lip: LipLine,
    pub nose: Option<Bounds>,
    /// Crop boxes.
    pub hair_front: Option<Bounds>,
    pub hair_back: Option<Bounds>,
    pub hair_side: [Option<Bounds>; 2],
    pub body: Option<Bounds>,
    pub shoulder_y: f32,
    /// Where each side lock leaves the bangs.
    pub root_y: [Option<f32>; 2],
    /// Half the face's widest row above the ears.
    pub head_half_w: f32,
    /// Half the body's opaque span on the shoulders' row (half the face's
    /// width without a body).
    pub torso_half_w: f32,
    pub head: Head,
}

impl Measure {
    pub fn new(layers: &Layers<'_>) -> Result<Self, RigError> {
        let (width, height) = (layers.width as f32, layers.height as f32);
        let face_layer = layers.required(Role::Face);
        let face = face_layer.lbox;
        let face_w = face.w();
        if face_w < MIN_FACE_PX {
            return Err(RigError::FaceTooNarrow { width: face_w, min: MIN_FACE_PX });
        }
        if face.h() < MIN_FACE_PX {
            return Err(RigError::FaceTooShort { height: face.h(), min: MIN_FACE_PX });
        }
        let eye = [layers.required(Role::Eye(Side::Left)).lbox, layers.required(Role::Eye(Side::Right)).lbox];
        if eye[0].cx() <= eye[1].cx() {
            return Err(RigError::EyesSwapped { left_x: eye[0].cx(), right_x: eye[1].cx() });
        }
        let axis_x = (eye[0].cx() + eye[1].cx()) / 2.0;
        let iris = Side::BOTH.map(|s| layers.get(Role::Iris(s)).map(|l| l.lbox));
        let eye_y = match iris {
            [Some(l), Some(r)] => (l.cy() + r.cy()) / 2.0,
            _ => (eye[0].cy() + eye[1].cy()) / 2.0,
        };
        let mouth_layer = layers.required(Role::Mouth);
        let mouth = mouth_layer.lbox;
        if mouth.cy() <= eye_y {
            return Err(RigError::MouthAboveEyes { mouth_y: mouth.cy(), eye_y });
        }
        let iris_w = [0, 1].map(|i| iris[i].map_or(IRIS_FALLBACK * eye[i].w(), |b| b.w()));
        let chin_y = chin(face_layer.img, face, axis_x, CHIN_BAND * face_w).unwrap_or(face.y1);
        let hh = (chin_y - eye_y).max(1.0);
        let body = layers.get(Role::Body).map(|l| l.crop);
        // Without a row that wide (a close-up, a narrow torso) the shoulders
        // sit a little below the chin, but above the body's bottom, so its
        // weight still falls to 0 there and a cut bottom stays put (3.7).
        let fallback = match body {
            Some(b) if chin_y + SHOULDER_FALLBACK * hh >= b.y1 => b.cy(),
            _ => chin_y + SHOULDER_FALLBACK * hh,
        };
        let shoulder_y =
            layers.get(Role::Body).and_then(|l| shoulder(l.img, l.crop, SHOULDER_SPAN * face_w)).unwrap_or(fallback);
        let torso_half_w = layers
            .get(Role::Body)
            .and_then(|l| widest_row(l.img, l.crop, shoulder_y, shoulder_y + 1.0))
            .map_or(face_w / 2.0, |w| w / 2.0);
        // The head: the face's widest row above the ears (a face too short
        // for that band falls back to most of its box; a forehead showing
        // only a sliver, as on a face layer not painted under the bangs, to
        // at least half of it), centred between its top and the chin. Its
        // depth is at most `HEAD_DEPTH_MAX` of its half-height, so a face
        // much wider than tall does not fold on a nod.
        let band_bottom = eye_y - HEAD_EAR_CLEAR * hh;
        let widest = widest_row(face_layer.img, face, face.y0, band_bottom).unwrap_or(0.8 * face_w);
        let head_half_w = widest.max(HEAD_MIN_WIDTH * face_w) / 2.0;
        let span = (chin_y - face.y0).max(hh);
        let r = [HEAD_WIDTH * head_half_w, HEAD_HEIGHT * span / 2.0];
        let head =
            Head { c: [axis_x, chin_y - span / 2.0], r, depth: (HEAD_DEPTH * head_half_w).min(HEAD_DEPTH_MAX * r[1]) };
        let hair_front = layers.get(Role::HairFront);
        let root_y = Side::BOTH.map(|s| {
            layers.get(Role::HairSide(s)).map(|lock| {
                side_root(lock.img, lock.crop, hair_front.map(|h| h.img))
                    .unwrap_or(lock.crop.y0 + SIDE_ROOT_FALLBACK * lock.crop.h())
            })
        });
        Ok(Self {
            width,
            height,
            axis_x,
            face,
            face_w,
            face_top: face.y0,
            eye_y,
            chin_y,
            hh,
            eye,
            iris_w,
            mouth,
            lip: LipLine::fit(mouth_layer.img, mouth),
            nose: layers.get(Role::Nose).map(|l| l.lbox),
            hair_front: hair_front.map(|l| l.crop),
            hair_back: layers.get(Role::HairBack).map(|l| l.crop),
            hair_side: Side::BOTH.map(|s| layers.get(Role::HairSide(s)).map(|l| l.crop)),
            body,
            shoulder_y,
            root_y,
            head_half_w,
            torso_half_w,
            head,
        })
    }

    /// Where the lid folds shut on each eye: `BLINK` (0.72) of the way down its white.
    pub fn crease(&self, side: Side) -> f32 {
        let e = self.eye[si(side)];
        e.y0 + crate::profile::BLINK * e.h()
    }

    /// The measurements for the report, by name.
    pub fn entries(&self) -> Vec<(String, f32)> {
        let mut out = vec![
            ("axis_x", self.axis_x),
            ("face_w", self.face_w),
            ("face_top", self.face_top),
            ("eye_y", self.eye_y),
            ("chin_y", self.chin_y),
            ("hh", self.hh),
            ("mouth_x", self.mouth.cx()),
            ("mouth_y", self.mouth.cy()),
            ("mouth_w", self.mouth.w()),
            ("mouth_h", self.mouth.h()),
            ("lip_y_mid", self.lip.y(self.mouth.cx())),
            ("lip_y_corners", (self.lip.y(self.mouth.x0) + self.lip.y(self.mouth.x1)) / 2.0),
            ("eye_L_w", self.eye[0].w()),
            ("eye_L_h", self.eye[0].h()),
            ("eye_R_w", self.eye[1].w()),
            ("eye_R_h", self.eye[1].h()),
            ("iris_L_w", self.iris_w[0]),
            ("iris_R_w", self.iris_w[1]),
            ("head_half_w", self.head_half_w),
            ("head_cy", self.head.c[1]),
            ("head_rx", self.head.r[0]),
            ("head_ry", self.head.r[1]),
            ("head_depth", self.head.depth),
        ];
        if let Some(n) = self.nose {
            out.extend([("nose_x", n.cx()), ("nose_top", n.y0), ("nose_w", n.w()), ("nose_h", n.h())]);
        }
        if self.body.is_some() {
            out.push(("shoulder_y", self.shoulder_y));
            out.push(("torso_half_w", self.torso_half_w));
        }
        for (name, root) in [("root_y_L", self.root_y[0]), ("root_y_R", self.root_y[1])] {
            if let Some(y) = root {
                out.push((name, y));
            }
        }
        out.into_iter().map(|(k, v)| (k.to_owned(), v)).collect()
    }
}

/// A column's line is the mean height of its pixels at least this share as
/// dark as its darkest (darkness: alpha times `255 − luma`).
const LIP_CORE: f32 = 0.9;
/// The tilt term is kept only when it leaves at most this share of the
/// symmetric curve's weighted squared error.
const LIP_TILT_GAIN: f64 = 0.5;

/// The closed mouth's parting line, own (3.6): a parabola
/// `y = k₀ + k₁·u + k₂·u²`, `u = (x − mouth.cx)/(mouth.w/2)` clamped to
/// `±1`, fitted by weighted least squares to one height per column of the
/// mouth's landmark box: the mean height of the column's darkest pixels,
/// darkness being alpha times `255 − luma` over every pixel of alpha ≥ 8 (a
/// faint stroke counts, a light lip under it does not outweigh it by being
/// opaque). A column weighs its darkest darkness squared, so where a stroke
/// fades out (silver's, across its middle) the columns where it is clear set
/// the line, rather than the top of the lip below it. The tilt `k₁` is kept
/// only when it cuts the weighted squared error to under half the symmetric
/// curve's: a 3/4-view mouth parts along its slanted stroke, while a small
/// ring, whose noise a tilt would follow, parts level about its middle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LipLine {
    cx: f32,
    half: f32,
    k: [f32; 3],
    /// The landmark box's rows: the line stays inside them.
    y0: f32,
    y1: f32,
}

/// Solves the 3 x 3 system `a · k = b` (Gaussian elimination with partial
/// pivoting); `None` when it is singular.
fn solve3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for c in 0..3 {
        let p = (c..3).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if a[p][c].abs() < 1e-12 {
            return None;
        }
        a.swap(c, p);
        b.swap(c, p);
        for r in c + 1..3 {
            let f = a[r][c] / a[c][c];
            let pivot = a[c];
            for (v, p) in a[r].iter_mut().zip(pivot).skip(c) {
                *v -= f * p;
            }
            b[r] -= f * b[c];
        }
    }
    let mut k = [0.0; 3];
    for c in (0..3).rev() {
        k[c] = (b[c] - (c + 1..3).map(|j| a[c][j] * k[j]).sum::<f64>()) / a[c][c];
    }
    k.iter().all(|v| v.is_finite()).then_some(k)
}

impl LipLine {
    pub fn fit(img: &RgbaImage, mouth: Bounds) -> Self {
        let (cx, half) = (mouth.cx(), (mouth.w() / 2.0).max(0.5));
        let flat = Self { cx, half, k: [mouth.cy(), 0.0, 0.0], y0: mouth.y0, y1: mouth.y1 };
        // One (u, height, weight) per column that holds any paint.
        let mut samples: Vec<(f64, f64, f64)> = Vec::new();
        for x in mouth.x0 as u32..mouth.x1 as u32 {
            let column: Vec<(f32, f32)> = (mouth.y0 as u32..mouth.y1 as u32)
                .filter(|&y| x < img.width() && y < img.height() && img.get_pixel(x, y)[3] >= CROP_ALPHA)
                .map(|y| {
                    let p = img.get_pixel(x, y);
                    let dark =
                        f32::from(p[3]) / 255.0 * (255.0 - luma([f32::from(p[0]), f32::from(p[1]), f32::from(p[2])]));
                    (dark, y as f32 + 0.5)
                })
                .collect();
            let Some(top) = column.iter().map(|c| c.0).max_by(f32::total_cmp) else { continue };
            if top <= 0.0 {
                continue;
            }
            // The middle of the column's darkest pixels (a stroke, or both
            // sides of a ring, or all of a flat blob).
            let core: Vec<f32> = column.iter().filter(|c| c.0 >= LIP_CORE * top).map(|c| c.1).collect();
            let y = f64::from(core.iter().sum::<f32>() / core.len() as f32);
            let u = f64::from(((x as f32 + 0.5 - cx) / half).clamp(-1.0, 1.0));
            samples.push((u, y, f64::from(top).powi(2)));
        }
        if samples.len() < 3 {
            return flat;
        }
        // Weighted least squares on the basis (1, u, u²), with and without u.
        let fit = |tilt: bool| -> Option<([f64; 3], f64)> {
            let basis = |u: f64| [1.0, if tilt { u } else { 0.0 }, u * u];
            let (mut a, mut b) = ([[0.0f64; 3]; 3], [0.0f64; 3]);
            for &(u, y, w) in &samples {
                let e = basis(u);
                for i in 0..3 {
                    b[i] += w * e[i] * y;
                    for j in 0..3 {
                        a[i][j] += w * e[i] * e[j];
                    }
                }
            }
            if !tilt {
                // Without the tilt its row and column are empty; pin k₁ to 0.
                a[1][1] = 1.0;
            }
            let k = solve3(a, b)?;
            let sse = samples.iter().map(|&(u, y, w)| w * (k[0] + k[1] * u + k[2] * u * u - y).powi(2)).sum();
            Some((k, sse))
        };
        let Some((level, level_sse)) = fit(false) else { return flat };
        let k = match fit(true) {
            Some((tilted, sse)) if sse < LIP_TILT_GAIN * level_sse => tilted,
            _ => level,
        };
        Self { k: k.map(|v| v as f32), ..flat }
    }

    /// The line's height at canvas `x`.
    pub fn y(&self, x: f32) -> f32 {
        let u = ((x - self.cx) / self.half).clamp(-1.0, 1.0);
        (self.k[0] + self.k[1] * u + self.k[2] * u * u).clamp(self.y0, self.y1)
    }
}

fn opaque(img: &RgbaImage, x: u32, y: u32) -> bool {
    x < img.width() && y < img.height() && img.get_pixel(x, y)[3] >= OPAQUE_ALPHA
}

/// The bottom edge of the lowest opaque face row within `band` of the axis.
fn chin(img: &RgbaImage, face: Bounds, axis_x: f32, band: f32) -> Option<f32> {
    let x0 = (axis_x - band).floor().max(0.0) as u32;
    let x1 = ((axis_x + band).ceil().max(0.0) as u32).min(img.width().saturating_sub(1));
    let (y0, y1) = (face.y0 as u32, face.y1 as u32);
    (y0..y1).rev().find(|&y| (x0..=x1).any(|x| opaque(img, x, y))).map(|y| y as f32 + 1.0)
}

/// The widest span, leftmost to rightmost opaque pixel, of the rows of
/// `img` from `top` to `bottom` within `cols`' columns; `None` when no row
/// there has one.
fn widest_row(img: &RgbaImage, cols: Bounds, top: f32, bottom: f32) -> Option<f32> {
    let (x0, x1) = (cols.x0 as u32, (cols.x1 as u32).min(img.width()));
    let rows = top.max(0.0) as u32..(bottom.min(img.height() as f32).max(0.0) as u32);
    rows.filter_map(|y| {
        let left = (x0..x1).find(|&x| opaque(img, x, y))?;
        let right = (x0..x1).rev().find(|&x| opaque(img, x, y))?;
        Some((right + 1 - left) as f32)
    })
    .reduce(f32::max)
}

/// The top edge of the first body row whose opaque span exceeds `span`.
fn shoulder(img: &RgbaImage, crop: Bounds, span: f32) -> Option<f32> {
    let (x0, x1) = (crop.x0 as u32, crop.x1 as u32);
    (crop.y0 as u32..crop.y1 as u32)
        .find(|&y| {
            let left = (x0..x1).find(|&x| opaque(img, x, y));
            let right = (x0..x1).rev().find(|&x| opaque(img, x, y));
            matches!((left, right), (Some(l), Some(r)) if (r + 1 - l) as f32 > span)
        })
        .map(|y| y as f32)
}

/// The top edge of the first row of a side lock with an opaque pixel the
/// bangs do not cover opaquely.
fn side_root(lock: &RgbaImage, crop: Bounds, bangs: Option<&RgbaImage>) -> Option<f32> {
    let (x0, x1) = (crop.x0 as u32, crop.x1 as u32);
    (crop.y0 as u32..crop.y1 as u32)
        .find(|&y| (x0..x1).any(|x| opaque(lock, x, y) && !bangs.is_some_and(|b| opaque(b, x, y))))
        .map(|y| y as f32)
}

#[cfg(test)]
mod tests {
    use image::Rgba;

    use super::*;

    /// A mouth like silver's after the cleanup: a dark stroke, strong toward
    /// the corners and faint (alpha 18–90) across the middle, tilted a
    /// little (3/4 view), over an opaque pink lower lip whose top edge sits
    /// 2–3 px below the stroke.
    fn faint_middle_mouth() -> (RgbaImage, Bounds) {
        let mut img = RgbaImage::new(120, 60);
        for x in 20..100u32 {
            let u = (x as f32 + 0.5 - 60.0) / 40.0;
            // The stroke: a smile curve, its left end 4 px above its right.
            let stroke = 22.0 + 6.0 * (1.0 - u * u) - 2.0 * u;
            let faint = (u.abs() / 0.5).min(1.0);
            let a = (18.0 + faint * (230.0 - 18.0)) as u8;
            let y = stroke.round() as u32;
            img.put_pixel(x, y, Rgba([90, 60, 55, a]));
            img.put_pixel(x, y + 1, Rgba([180, 140, 130, a / 2 + 40]));
            // The lower lip, opaque pink, from 2 px under the stroke down.
            let lip_top = y + 2;
            let lip_bottom = (30.0 + 8.0 * (1.0 - u * u)) as u32;
            for yy in lip_top..lip_bottom.max(lip_top + 1) {
                img.put_pixel(x, yy, Rgba([250, 185, 170, 255]));
            }
        }
        let b = crate::raster::alpha_box(&img, OPAQUE_ALPHA).unwrap();
        (img, b)
    }

    #[test]
    fn a_faint_stroke_still_sets_the_lip_line() {
        let (img, b) = faint_middle_mouth();
        let lip = LipLine::fit(&img, b);
        for x in [24.0f32, 40.0, 60.0, 80.0, 96.0] {
            let u = (x - 60.0) / 40.0;
            let stroke = 22.0 + 6.0 * (1.0 - u * u) - 2.0 * u + 0.5;
            assert!((lip.y(x) - stroke).abs() < 1.5, "x {x}: line at {}, stroke at {stroke}", lip.y(x));
        }
    }
}

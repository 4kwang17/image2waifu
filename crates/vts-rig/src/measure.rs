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
    CHIN_BAND, CROP_ALPHA, IRIS_FALLBACK, MIN_FACE_PX, OPAQUE_ALPHA, SHOULDER_FALLBACK, SHOULDER_SPAN,
    SIDE_ROOT_FALLBACK,
};
use crate::raster::{alpha_box, luma};

/// Every optional role, in paint order: absent ones are listed in the report.
pub(crate) const OPTIONAL_ROLES: [Role; 18] = [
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
        ];
        if let Some(n) = self.nose {
            out.extend([("nose_x", n.cx()), ("nose_top", n.y0), ("nose_w", n.w()), ("nose_h", n.h())]);
        }
        if self.body.is_some() {
            out.push(("shoulder_y", self.shoulder_y));
        }
        for (name, root) in [("root_y_L", self.root_y[0]), ("root_y_R", self.root_y[1])] {
            if let Some(y) = root {
                out.push((name, y));
            }
        }
        out.into_iter().map(|(k, v)| (k.to_owned(), v)).collect()
    }
}

/// Pixels within this much luma of a column's darkest count as its line.
const LIP_DARK: f32 = 12.0;

/// The closed mouth's parting line, own (3.6): a symmetric parabola
/// `y = k₀ + k₂·u²`, `u = (x − mouth.cx)/(mouth.w/2)` clamped to `±1` (a
/// front-facing mouth curves alike on both sides; a tilt term made a small
/// ring part on a slant), fitted by least squares to each column of the
/// mouth's landmark box at the mean height of its darkest opaque pixels
/// (within `LIP_DARK` luma of the darkest), weighted by that darkness. A
/// drawn mouth line (a smile's curve) parts along itself; a ring or a blob
/// parts about its middle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LipLine {
    cx: f32,
    half: f32,
    k: [f32; 2],
    /// The landmark box's rows: the line stays inside them.
    y0: f32,
    y1: f32,
}

impl LipLine {
    pub fn fit(img: &RgbaImage, mouth: Bounds) -> Self {
        let (cx, half) = (mouth.cx(), (mouth.w() / 2.0).max(0.5));
        let flat = Self { cx, half, k: [mouth.cy(), 0.0], y0: mouth.y0, y1: mouth.y1 };
        // Weighted sums for the normal equations on the basis (1, u²).
        let (mut sw, mut sq, mut sqq, mut sy, mut sqy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut columns = 0;
        for x in mouth.x0 as u32..mouth.x1 as u32 {
            let column: Vec<(f32, u32)> = (mouth.y0 as u32..mouth.y1 as u32)
                .filter(|&y| opaque(img, x, y))
                .map(|y| {
                    let p = img.get_pixel(x, y);
                    (luma([f32::from(p[0]), f32::from(p[1]), f32::from(p[2])]), y)
                })
                .collect();
            let Some(l) = column.iter().map(|c| c.0).min_by(f32::total_cmp) else { continue };
            // The middle of the column's darkest pixels (a stroke, or both
            // sides of a ring, or all of a flat blob).
            let dark: Vec<f32> = column.iter().filter(|c| c.0 <= l + LIP_DARK).map(|c| c.1 as f32 + 0.5).collect();
            let y = f64::from(dark.iter().sum::<f32>() / dark.len() as f32);
            columns += 1;
            let u = f64::from(((x as f32 + 0.5 - cx) / half).clamp(-1.0, 1.0));
            let (w, q) = (f64::from((255.0 - l).max(1.0)), u * u);
            (sw, sq, sqq, sy, sqy) = (sw + w, sq + w * q, sqq + w * q * q, sy + w * y, sqy + w * q * y);
        }
        let det = sw * sqq - sq * sq;
        if columns < 3 || det.abs() < 1e-9 * sw * sw.max(1.0) {
            return flat;
        }
        let k2 = (sw * sqy - sq * sy) / det;
        let k0 = (sy - k2 * sq) / sw;
        if !(k0.is_finite() && k2.is_finite()) {
            return flat;
        }
        Self { k: [k0 as f32, k2 as f32], ..flat }
    }

    /// The line's height at canvas `x`.
    pub fn y(&self, x: f32) -> f32 {
        let u = ((x - self.cx) / self.half).clamp(-1.0, 1.0);
        (self.k[0] + self.k[1] * u * u).clamp(self.y0, self.y1)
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

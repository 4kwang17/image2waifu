//! Map See-through output onto a [`LayerSet`].
//!
//! See-through ("Single-image Layer Decomposition for Anime Characters",
//! SIGGRAPH 2026, <https://github.com/shitagaki-lab/see-through>) writes one
//! full-canvas RGBA PNG per semantic tag into a per-image directory:
//! `front hair.png`, `face.png`, `irides.png`, `eyewhite.png`, ...
//!
//! This module merges and splits those tags into roles, splits paired parts
//! into the character's left and right, and crops a front-facing bust, the
//! framing the auto-rigger is built for. Against the source picture
//! (`src_img.png`, which See-through writes beside the tags) it also drops
//! accessory paint the picture does not show (glasses included, so a face
//! that wears none gets none), re-derives the alpha of the nose, the mouth
//! and the glasses' lenses, and recolours hidden hair (see [`crate::clean`]
//! and [`crate::recolour`]); `mapping.json` lists what it did.

use std::collections::BTreeMap;
use std::path::Path;

use image::RgbaImage;
use serde::Serialize;

use crate::clean::{self, Matte};
use crate::ops::{self, Rect};
use crate::recolour::{Recolour, recolour_unseen};
use crate::{LayerSet, LayersError, Role, Side};

/// Width of the output canvas unless asked otherwise.
pub const DEFAULT_WIDTH: u32 = 1100;

/// See-through zeroes alpha below this as decomposition noise; so do we.
const NOISE_ALPHA: u8 = 15;

/// Accessory tags: merged on top of another part's tag (headwear on the
/// bangs, earwear in the face) or a role of their own (eyewear, the
/// glasses); what of them the source picture does not show is erased.
const ACCESSORY_TAGS: [&str; 3] = ["headwear", "earwear", "eyewear"];

/// Besides the bangs (with their headwear), the cleaned glasses and the
/// mouth over the nose, the tags that can lie in front of the nose and the
/// mouth in the picture: the eyes and brows drawn above them, and what the
/// body role holds that can be raised in front of a face (a hand, a held
/// object, a scarf or mask). Where they cover a feature, the picture shows
/// them, not the feature, so it is not cleaned there.
const FEATURE_GUARD_TAGS: [&str; 7] = ["eyebrow", "eyelash", "eyewhite", "irides", "handwear", "objects", "neckwear"];

/// Where the glasses and the bangs are both opaque, the picture shows one
/// of them when its colour is nearer the picture's than the other's by at
/// least this (RGB distance; the order check of the report).
const ORDER_MARGIN: f32 = 8.0;

/// Tags merged into the single `body` role, back to front.
const BODY_TAGS: [&str; 10] =
    ["wings", "tail", "legwear", "footwear", "bottomwear", "neck", "topwear", "neckwear", "handwear", "objects"];

#[derive(Debug, Clone, Copy)]
pub struct Options {
    /// Output canvas width in pixels; the height follows the bust crop.
    pub width: u32,
}

impl Default for Options {
    fn default() -> Self {
        Self { width: DEFAULT_WIDTH }
    }
}

/// What the mapping did, for the user's layer check.
#[derive(Debug, Clone, Serialize)]
pub struct Report {
    /// Face centre line in source pixels; paired parts were split here.
    pub centre_x: f32,
    /// Role name → the tags merged into it.
    pub merged: BTreeMap<String, Vec<String>>,
    /// Tags that were absent or could not be mapped yet.
    pub skipped: Vec<String>,
    /// Islands removed because the source picture does not show them
    /// (hallucinated accessories), with where they were on the canvas.
    pub dropped: Vec<String>,
    /// Features whose alpha was re-derived from the source picture, or why
    /// one was left as it was; hair recoloured where the picture does not
    /// show it; how the glasses lie against the bangs in the picture.
    pub cleaned: Vec<String>,
    /// Bust crop in source pixels: `[x0, y0, x1, y1]`.
    pub crop: [i64; 4],
    /// Output canvas `[width, height]`.
    pub canvas: [u32; 2],
    pub roles: Vec<String>,
}

/// Maps the See-through output in `dir` onto a bust-cropped layer set.
pub fn map_dir(dir: &Path, opts: Options) -> Result<(LayerSet, Report), LayersError> {
    let mut tags = Tags { dir, size: None };
    let face = tags.load("face")?.ok_or_else(|| unusable(dir, "has no face layer"))?;
    tags.size = Some(face.dimensions());
    let eyewhite = tags.load("eyewhite")?.ok_or_else(|| unusable(dir, "has no eyewhite layer"))?;

    let face_box =
        ops::alpha_bbox(&face, 128).ok_or_else(|| unusable(dir, "has a face layer with no opaque pixels"))?;
    let eye_box = ops::alpha_bbox(&eyewhite, 64);
    let centre_x = eye_box.map_or(face_box.center_x(), |b| b.center_x());

    let crop = bust_box(face_box, eye_box);
    let width = opts.width.max(1);
    let scale = f64::from(width) / crop.width() as f64;
    let height = ((crop.height() as f64 * scale).round() as u32).max(1);
    // Source pixels to canvas pixels, for the notes.
    let to_canvas =
        |x: i64, y: i64| (((x - crop.x0) as f64 * scale).round() as i64, ((y - crop.y0) as f64 * scale).round() as i64);

    let mut merged: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut skipped = Vec::new();
    let mut dropped = Vec::new();
    let mut cleaned = Vec::new();
    let mut roles: BTreeMap<Role, RgbaImage> = BTreeMap::new();
    let source = tags.source()?;
    if source.is_none() {
        cleaned.push("nothing checked: no usable src_img.png to compare the layers with".to_owned());
    }

    // `under`: for an accessory judged over the parts beneath it (the
    // glasses), those parts composited.
    let mut merge =
        |role: Role, names: &[&str], tags: &Tags, roles: &mut BTreeMap<Role, RgbaImage>, under: Option<&RgbaImage>| {
            let mut out: Option<RgbaImage> = None;
            let mut used = Vec::new();
            for name in names {
                if let Some(mut img) = tags.load(name)? {
                    if let Some(src) = source.as_ref().filter(|_| ACCESSORY_TAGS.contains(name)) {
                        // Earwear lies in the face and the glasses over the
                        // eyes, both under the bangs: where they cover it, the
                        // picture rightly does not show it.
                        let guard = match *name {
                            "earwear" | "eyewear" => roles.get(&Role::HairFront).map(alpha).unwrap_or_default(),
                            _ => Vec::new(),
                        };
                        for island in clean::clean_accessory(&mut img, src, &guard, under) {
                            let (x0, y0, x1, y1) = island.bbox;
                            let ((cx0, cy0), (cx1, cy1)) = (to_canvas(x0, y0), to_canvas(x1, y1));
                            dropped.push(if island.dropped {
                                format!(
                                    "{name}: an island at x {cx0}..{cx1}, y {cy0}..{cy1} (canvas px; {} source px), of \
                                 which only {:.0} % appears in the source picture",
                                    island.pixels,
                                    island.seen * 100.0
                                )
                            } else {
                                format!(
                                    "{name}: {} of the {} source px of an island at x {cx0}..{cx1}, y {cy0}..{cy1} \
                                 (canvas px), which the source picture does not show there (hidden, or never \
                                 drawn); the {:.0} % it shows stays",
                                    island.erased,
                                    island.pixels,
                                    island.seen * 100.0
                                )
                            });
                        }
                        if ops::is_empty(&img) {
                            continue;
                        }
                    }
                    match out.as_mut() {
                        Some(base) => ops::over(base, &img),
                        None => out = Some(img),
                    }
                    used.push((*name).to_owned());
                }
            }
            if let Some(img) = out {
                roles.insert(role, img);
                merged.entry(role.to_string()).or_default().extend(used);
            }
            Ok::<_, LayersError>(())
        };

    // The bangs first: earwear is judged under them. Their own paint is
    // recoloured where the picture does not show it before their headwear
    // goes on top: the picture shows a hat's or a flower's colours, which
    // would teach the bangs them, and a pin a few pixels off the picture
    // (which the accessory check allows) would be recoloured as hair. What
    // the picture can show in front of the bangs: the cleaned headwear, and
    // a hand or a held object.
    merge(Role::HairFront, &["front hair"], &tags, &mut roles, None)?;
    let bangs = roles.remove(&Role::HairFront);
    merge(Role::HairFront, &["headwear"], &tags, &mut roles, None)?;
    if let Some(mut bangs) = bangs {
        if let Some(src) = &source {
            let mut front = tags.coverage(["handwear", "objects"])?;
            if let Some(headwear) = roles.get(&Role::HairFront) {
                cover(&mut front, headwear);
            }
            note_recolour(Role::HairFront, recolour_unseen(&mut bangs, src, &front), &mut cleaned);
        }
        if let Some(headwear) = roles.get(&Role::HairFront) {
            ops::over(&mut bangs, headwear);
        }
        roles.insert(Role::HairFront, bangs);
    }
    merge(Role::Face, &["face", "ears", "earwear"], &tags, &mut roles, None)?;
    merge(Role::HairBack, &["back hair"], &tags, &mut roles, None)?;
    merge(Role::Body, &BODY_TAGS, &tags, &mut roles, None)?;

    type PairedRole = fn(Side) -> Role;
    let paired: [(&str, PairedRole); 3] = [("eyewhite", Role::Eye), ("irides", Role::Iris), ("eyebrow", Role::Brow)];
    for (tag, role) in paired {
        match tags.load(tag)? {
            Some(img) => {
                let [left, right] = split_lr(&img, centre_x);
                roles.insert(role(Side::Left), left);
                roles.insert(role(Side::Right), right);
            }
            None => skipped.push(tag.to_owned()),
        }
    }

    match tags.load("eyelash")? {
        Some(lash) => {
            let [left, right] = split_lr(&lash, centre_x);
            for (side, half) in [(Side::Left, left), (Side::Right, right)] {
                let (upper, lower) = split_lash(&half, roles.get(&Role::Eye(side)));
                roles.insert(Role::Lash(side), upper);
                if let Some(lower) = lower {
                    roles.insert(Role::LashLower(side), lower);
                }
            }
        }
        None => skipped.push("eyelash".to_owned()),
    }

    // The glasses: their own role, drawn over the eyes and the brows and
    // under the bangs. What the picture does not show of them goes (a face
    // that wears none keeps none), before they guard the features below.
    // They are judged over the parts beneath them: those mapped by now, and
    // the nose and the mouth as See-through drew them (cleaned only later,
    // with the glasses guarding them); a mark left out would pull the
    // alignment off.
    let mut under_glasses = None;
    if source.is_some() && tags.dir.join("eyewear.png").is_file() {
        let mut under: BTreeMap<Role, &RgbaImage> = roles.range(..Role::Eyewear).map(|(r, img)| (*r, img)).collect();
        let mut raw = Vec::new();
        for (tag, role) in [("nose", Role::Nose), ("mouth", Role::Mouth)] {
            if let Some(img) = tags.load(tag)? {
                raw.push((role, img));
            }
        }
        for (role, img) in &raw {
            under.insert(*role, img);
        }
        let mut composite = RgbaImage::new(face.width(), face.height());
        for img in under.values() {
            ops::over(&mut composite, img);
        }
        under_glasses = Some(composite);
    }
    merge(Role::Eyewear, &["eyewear"], &tags, &mut roles, under_glasses.as_ref())?;

    // What lies in front of the features: the cleaned bangs and glasses and
    // the guard tags; the mouth, drawn above the nose, guards the nose once
    // it is cleaned itself (and the nose, drawn under the mouth, never
    // guards it).
    let mut guard = tags.coverage(FEATURE_GUARD_TAGS)?;
    for role in [Role::HairFront, Role::Eyewear] {
        if let Some(img) = roles.get(&role) {
            cover(&mut guard, img);
        }
    }
    for (tag, role) in [("mouth", Role::Mouth), ("nose", Role::Nose)] {
        match tags.load(tag)? {
            Some(mut img) => {
                if let Some(src) = &source {
                    match clean::matte_feature(&mut img, &face, src, &guard) {
                        Matte::Cleaned { kept, shift } => {
                            let aligned = if shift == (0, 0) {
                                String::new()
                            } else {
                                format!(", aligned to it by ({}, {}) source px", shift.0, shift.1)
                            };
                            cleaned.push(format!(
                                "{tag}: alpha re-derived from the source picture, {:.0} % of it kept{aligned}",
                                kept * 100.0
                            ));
                        }
                        Matte::TooSmall { side } => cleaned.push(format!(
                            "{tag}: left as is: {side} source px across, too small to compare with the picture"
                        )),
                        Matte::Unseen { kept } => cleaned.push(format!(
                            "{tag}: left as is: the source picture explains only {:.0} % of it, too little to be \
                             it (covered there, or the layer is off)",
                            kept * 100.0
                        )),
                        Matte::Covered => cleaned.push(format!(
                            "{tag}: left as is: no part of it lies uncovered on the face, so the picture cannot \
                             show it"
                        )),
                        Matte::Empty => {}
                    }
                }
                if role == Role::Mouth {
                    cover(&mut guard, &img);
                }
                roles.insert(role, img);
            }
            None => skipped.push(tag.to_owned()),
        }
    }

    // The lenses keep the tint and highlights the picture shows over the
    // parts beneath them (now all mapped and cleaned), and the report says
    // how the glasses lie against the bangs in the picture.
    if let Some(src) = &source
        && let Some(mut eyewear) = roles.remove(&Role::Eyewear)
    {
        let under = beneath(&roles, Role::Eyewear, eyewear.dimensions());
        let bangs = roles.get(&Role::HairFront);
        let lens = clean::matte_lens(&mut eyewear, &under, src, &bangs.map(alpha).unwrap_or_default());
        if lens.judged > 0 {
            cleaned.push(format!(
                "eyewear: the lenses' alpha re-derived from the source picture over the parts under them, {:.0} % \
                 of it kept ({} translucent source px in {} lenses, {} of them gone whole as a haze the picture \
                 does not show)",
                lens.kept * 100.0,
                lens.judged,
                lens.lenses,
                lens.cleared
            ));
        }
        cleaned.extend(bangs.and_then(|b| order_note(&eyewear, b, src)));
        roles.insert(Role::Eyewear, eyewear);
    }

    // Hair painted in colours the picture shows of it nowhere, where the
    // picture does not show it (See-through's grey behind the face), takes
    // the hair's own colours (the bangs' were above). Everything else,
    // glasses included, is drawn in front of the back hair.
    if let Some(src) = &source {
        let mut front = Vec::new();
        for (_, img) in roles.iter().filter(|(r, _)| **r != Role::HairBack) {
            cover(&mut front, img);
        }
        if let Some(img) = roles.get_mut(&Role::HairBack) {
            note_recolour(Role::HairBack, recolour_unseen(img, src, &front), &mut cleaned);
        }
    }

    // A half can come out empty, e.g. a brow hidden under the bangs.
    roles.retain(|_, img| !ops::is_empty(img));

    let mut set = LayerSet::new(width, height);
    for (role, img) in &roles {
        // A layer the crop leaves nothing of is absent (a required one is
        // then reported missing below).
        let img = ops::resize(&ops::crop_pad(img, crop), width, height);
        if !ops::is_empty(&img) {
            set.insert(*role, img)?;
        }
    }
    let missing = set.missing_required();
    if !missing.is_empty() {
        let names: Vec<String> = missing.iter().map(Role::to_string).collect();
        return Err(unusable(dir, &format!("is missing required roles after mapping: {}", names.join(", "))));
    }

    let report = Report {
        centre_x,
        merged,
        skipped,
        dropped,
        cleaned,
        crop: [crop.x0, crop.y0, crop.x1, crop.y1],
        canvas: [width, height],
        roles: set.iter().map(|(r, _)| r.to_string()).collect(),
    };
    Ok((set, report))
}

/// Loads tag layers from one See-through output directory.
struct Tags<'a> {
    dir: &'a Path,
    /// Canvas size every tag must share, once known.
    size: Option<(u32, u32)>,
}

impl Tags<'_> {
    /// The tag's layer with faint noise cleared, or `None` when it is absent or empty.
    fn load(&self, tag: &str) -> Result<Option<RgbaImage>, LayersError> {
        let path = self.dir.join(format!("{tag}.png"));
        if !path.is_file() {
            return Ok(None);
        }
        let mut img = image::open(&path).map_err(|e| LayersError::image(&path, e))?.into_rgba8();
        if let Some(size) = self.size
            && img.dimensions() != size
        {
            return Err(LayersError::Unusable(format!(
                "{} is {:?} px, but the face layer is {size:?} px",
                path.display(),
                img.dimensions()
            )));
        }
        ops::clear_faint(&mut img, NOISE_ALPHA);
        Ok((!ops::is_empty(&img)).then_some(img))
    }

    /// The source picture, `src_img.png`, as See-through saved it; `None`
    /// when it is absent or not the tags' size.
    fn source(&self) -> Result<Option<RgbaImage>, LayersError> {
        let path = self.dir.join("src_img.png");
        if !path.is_file() {
            return Ok(None);
        }
        let img = image::open(&path).map_err(|e| LayersError::image(&path, e))?.into_rgba8();
        Ok(self.size.is_none_or(|size| img.dimensions() == size).then_some(img))
    }

    /// The highest alpha of `tags` at every pixel, row by row (empty when
    /// none of them exists). Read from disk as See-through wrote them: only
    /// for tags no step here cleans.
    fn coverage<'t>(&self, tags: impl IntoIterator<Item = &'t str>) -> Result<Vec<u8>, LayersError> {
        let mut out: Vec<u8> = Vec::new();
        for tag in tags {
            if let Some(img) = self.load(tag)? {
                if out.is_empty() {
                    out = vec![0; img.pixels().len()];
                }
                for (o, p) in out.iter_mut().zip(img.pixels()) {
                    *o = (*o).max(p[3]);
                }
            }
        }
        Ok(out)
    }
}

/// The roles drawn beneath `role`, composited on a canvas of `size`.
fn beneath(roles: &BTreeMap<Role, RgbaImage>, role: Role, (w, h): (u32, u32)) -> RgbaImage {
    let mut out = RgbaImage::new(w, h);
    for (_, img) in roles.range(..role) {
        ops::over(&mut out, img);
    }
    out
}

/// Every pixel's alpha, row by row.
fn alpha(img: &RgbaImage) -> Vec<u8> {
    img.pixels().map(|p| p[3]).collect()
}

/// Raises `guard` (row-by-row alphas, empty for none yet) to `img`'s alpha.
fn cover(guard: &mut Vec<u8>, img: &RgbaImage) {
    if guard.is_empty() {
        *guard = alpha(img);
        return;
    }
    for (g, p) in guard.iter_mut().zip(img.pixels()) {
        *g = (*g).max(p[3]);
    }
}

/// How the glasses lie against the bangs in the picture, for the user's
/// layer check: the rig draws the glasses under the bangs, so where both are
/// opaque the picture should show the bangs (strands crossing the frames).
/// Counts the source pixels where the picture's colour, here or one pixel
/// away, is nearer the bangs' or the glasses' by `ORDER_MARGIN`; `None` when
/// they do not overlap.
fn order_note(eyewear: &RgbaImage, bangs: &RgbaImage, source: &RgbaImage) -> Option<String> {
    let rgb = |p: &image::Rgba<u8>| [f32::from(p[0]), f32::from(p[1]), f32::from(p[2])];
    let nearest = |c: [f32; 3], x: u32, y: u32| -> f32 {
        let mut best = f32::INFINITY;
        for sy in y.saturating_sub(1)..=(y + 1).min(source.height() - 1) {
            for sx in x.saturating_sub(1)..=(x + 1).min(source.width() - 1) {
                let s = rgb(source.get_pixel(sx, sy));
                best = best.min(((s[0] - c[0]).powi(2) + (s[1] - c[1]).powi(2) + (s[2] - c[2]).powi(2)).sqrt());
            }
        }
        best
    };
    let (mut both, mut hair, mut glasses) = (0usize, 0usize, 0usize);
    for (x, y, e) in eyewear.enumerate_pixels() {
        let b = bangs.get_pixel(x, y);
        if e[3] < 128 || b[3] < 128 {
            continue;
        }
        both += 1;
        let (to_glasses, to_hair) = (nearest(rgb(e), x, y), nearest(rgb(b), x, y));
        if to_hair + ORDER_MARGIN < to_glasses {
            hair += 1;
        } else if to_glasses + ORDER_MARGIN < to_hair {
            glasses += 1;
        }
    }
    (both > 0).then(|| {
        format!(
            "eyewear: drawn under the bangs; of the {both} source px where both are opaque, the picture shows the \
             bangs at {hair}, the glasses at {glasses} (the bangs will cover them there) and either at the rest"
        )
    })
}

/// Notes in the report what [`recolour_unseen`] did to `role`.
fn note_recolour(role: Role, done: Recolour, cleaned: &mut Vec<String>) {
    match done {
        Recolour::Done { moved: 0, .. } => {}
        Recolour::Done { confirmed, moved } => cleaned.push(format!(
            "{role}: {moved} source px the picture does not show, painted far from the {confirmed} px it does \
             show, recoloured toward those"
        )),
        Recolour::TooFewConfirmed { confirmed } => {
            cleaned.push(format!("{role}: colours left as they are: the picture confirms only {confirmed} px of it"))
        }
    }
}

/// Splits a paired part at the face centre line: `[character's left, character's right]`.
/// The character's left is on the viewer's right.
fn split_lr(img: &RgbaImage, centre_x: f32) -> [RgbaImage; 2] {
    [ops::masked(img, |x, _| x as f32 >= centre_x), ops::masked(img, |x, _| (x as f32) < centre_x)]
}

/// Splits one eye's lash into the upper lash, which comes down on a blink, and
/// the lower lash line, which folds onto the crease with the eye white: at
/// the eye white's centre row.
fn split_lash(lash: &RgbaImage, eye: Option<&RgbaImage>) -> (RgbaImage, Option<RgbaImage>) {
    let Some(eye_box) = eye.and_then(|e| ops::alpha_bbox(e, 64)) else {
        return (lash.clone(), None);
    };
    let cy = eye_box.center_y();
    let upper = ops::masked(lash, |_, y| (y as f32) < cy);
    let lower = ops::masked(lash, |_, y| y as f32 >= cy);
    let lower = (!ops::is_empty(&lower)).then_some(lower);
    (upper, lower)
}

/// The bust framing the rigger expects: the face about a third of the width,
/// room above for hair, and more below the chin than from the eyes to the chin.
/// The eyes count as at least `0.2·fh` above the chin: a malformed
/// decomposition with its eyes at or below the chin made the box's height
/// negative, and every layer came out transparent on a 1 px canvas.
fn bust_box(face: Rect, eyes: Option<Rect>) -> Rect {
    let fw = face.width() as f32;
    let fh = face.height() as f32;
    let cx = face.center_x();
    let eye_y = eyes.map_or(face.y0 as f32 + 0.55 * fh, |e| e.center_y());
    let chin = face.y1 as f32;
    let side = 3.0 * fw;
    let x0 = cx - side / 2.0;
    let y0 = face.y0 as f32 - 0.9 * fw;
    let y1 = (chin + 2.2 * (chin - eye_y).max(0.2 * fh)).min(y0 + 1.4 * side);
    Rect { x0: x0.round() as i64, y0: y0.round() as i64, x1: (x0 + side).round() as i64, y1: y1.round() as i64 }
}

fn unusable(dir: &Path, what: &str) -> LayersError {
    LayersError::Unusable(format!("See-through output {} {what}", dir.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;
    use std::fs;

    const W: u32 = 400;
    const H: u32 = 500;

    fn blob(rects: &[(u32, u32, u32, u32)], rgb: [u8; 3]) -> RgbaImage {
        let mut img = RgbaImage::new(W, H);
        for &(x0, y0, x1, y1) in rects {
            for y in y0..y1 {
                for x in x0..x1 {
                    img.put_pixel(x, y, Rgba([rgb[0], rgb[1], rgb[2], 255]));
                }
            }
        }
        img
    }

    fn write_tags(dir: &Path) {
        fs::create_dir_all(dir).unwrap();
        let tags: [(&str, RgbaImage); 7] = [
            ("face", blob(&[(150, 100, 250, 220)], [250, 220, 200])),
            ("eyewhite", blob(&[(165, 150, 190, 165), (210, 150, 235, 165)], [255, 255, 255])),
            ("irides", blob(&[(172, 150, 184, 165), (216, 150, 228, 165)], [60, 60, 200])),
            ("eyelash", blob(&[(163, 146, 192, 150), (208, 146, 237, 150), (165, 165, 190, 167)], [20, 20, 20])),
            ("mouth", blob(&[(190, 195, 210, 200)], [200, 80, 80])),
            ("front hair", blob(&[(140, 80, 260, 130)], [200, 200, 220])),
            ("topwear", blob(&[(120, 230, 280, 400)], [180, 180, 255])),
        ];
        for (name, img) in tags {
            img.save(dir.join(format!("{name}.png"))).unwrap();
        }
    }

    #[test]
    fn maps_tags_to_split_cropped_roles() {
        let dir = std::env::temp_dir().join(format!("vts-seethrough-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        write_tags(&dir);

        let (set, report) = map_dir(&dir, Options { width: 300 }).unwrap();
        fs::remove_dir_all(&dir).unwrap();

        assert_eq!(set.width(), 300);
        assert!(set.missing_required().is_empty());
        for role in
            [Role::Iris(Side::Left), Role::Lash(Side::Right), Role::LashLower(Side::Right), Role::HairFront, Role::Body]
        {
            assert!(set.get(role).is_some(), "missing {role}");
        }
        assert!(report.skipped.contains(&"nose".to_owned()));

        // The character's left eye is on the viewer's right half of the canvas.
        let left = ops::alpha_bbox(set.get(Role::Eye(Side::Left)).unwrap(), 128).unwrap();
        let right = ops::alpha_bbox(set.get(Role::Eye(Side::Right)).unwrap(), 128).unwrap();
        assert!(left.center_x() > 150.0 && right.center_x() < 150.0, "{left:?} {right:?}");

        // The face takes about a third of the width.
        let face = ops::alpha_bbox(set.get(Role::Face).unwrap(), 128).unwrap();
        assert!((90..=110).contains(&face.width()), "face width {}", face.width());
    }

    /// Boxes `(x0, y0, x1, y1)` painted in one colour.
    type Paint<'a> = (&'a [(u32, u32, u32, u32)], [u8; 3]);

    /// The picture of `write_tags`' face: skin on white with `marks` on it.
    fn picture(dir: &Path, marks: &[Paint<'_>]) {
        let mut src = blob(&[(0, 0, W, H)], [255, 255, 255]);
        ops::over(&mut src, &blob(&[(150, 100, 250, 220)], [250, 220, 200]));
        for (rects, rgb) in marks {
            ops::over(&mut src, &blob(rects, *rgb));
        }
        src.save(dir.join("src_img.png")).unwrap();
    }

    fn temp(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("vts-seethrough-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        write_tags(&dir);
        dir
    }

    #[test]
    fn the_nose_does_not_shield_the_mouth_drawn_above_it() {
        // See-through's nose: a skin disc reaching over the mouth; its mouth:
        // the lips inside a disc of its own. The mouth is drawn above the
        // nose, so the nose's disc must not keep the mouth's from cleaning.
        let dir = temp("nose-over-mouth");
        picture(&dir, &[(&[(198, 176, 202, 184)], [140, 70, 60]), (&[(190, 195, 210, 200)], [200, 80, 80])]);
        let mut nose = blob(&[(185, 170, 215, 200)], [235, 200, 185]);
        ops::over(&mut nose, &blob(&[(198, 176, 202, 184)], [140, 70, 60]));
        nose.save(dir.join("nose.png")).unwrap();
        let mut mouth = blob(&[(180, 190, 220, 206)], [225, 180, 165]);
        ops::over(&mut mouth, &blob(&[(190, 195, 210, 200)], [200, 80, 80]));
        mouth.save(dir.join("mouth.png")).unwrap();
        let (set, report) = map_dir(&dir, Options { width: 300 }).unwrap();
        fs::remove_dir_all(&dir).unwrap();
        assert!(report.cleaned.iter().any(|c| c.starts_with("mouth: alpha re-derived")), "{:?}", report.cleaned);
        // Canvas px = source px - (50, 10). The mouth's disc under the nose's
        // goes; the lips stay.
        let mouth = set.get(Role::Mouth).unwrap();
        assert_eq!(mouth.get_pixel(138, 182)[3], 0, "the mouth's disc under the nose's stayed");
        assert_eq!(mouth.get_pixel(150, 187)[3], 255);
    }

    #[test]
    fn a_hand_over_the_mouth_keeps_the_mouth_under_it() {
        // In the picture a hand covers the mouth's left half; the mouth
        // layer is whole. Where the hand lies, the picture shows the hand,
        // not the mouth, so the mouth is not cleaned there.
        let dir = temp("hand");
        let hand = [(180, 188, 200, 215)];
        picture(&dir, &[(&[(190, 195, 210, 200)], [200, 80, 80]), (&hand, [235, 190, 170])]);
        blob(&hand, [235, 190, 170]).save(dir.join("handwear.png")).unwrap();
        let (set, report) = map_dir(&dir, Options { width: 300 }).unwrap();
        fs::remove_dir_all(&dir).unwrap();
        let mouth = set.get(Role::Mouth).unwrap();
        assert_eq!(mouth.get_pixel(143, 187)[3], 255, "the mouth under the hand was erased: {:?}", report.cleaned);
        assert_eq!(mouth.get_pixel(155, 187)[3], 255);
    }

    #[test]
    fn eyes_below_the_chin_are_refused_rather_than_cropped_to_nothing() {
        // A malformed decomposition: the eye whites lie far below the face.
        // The bust crop came out with a negative height, and every layer
        // went transparent on a 1 px canvas that the mapping accepted.
        let dir = temp("eyes-low");
        blob(&[(165, 330, 190, 345), (210, 330, 235, 345)], [255, 255, 255]).save(dir.join("eyewhite.png")).unwrap();
        let err = map_dir(&dir, Options { width: 300 }).map(|(set, _)| set.height());
        fs::remove_dir_all(&dir).unwrap();
        let err = err.unwrap_err();
        assert!(err.to_string().contains("missing required roles"), "{err}");
    }

    #[test]
    fn refuses_output_without_a_face() {
        let dir = std::env::temp_dir().join(format!("vts-seethrough-noface-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let err = map_dir(&dir, Options::default()).unwrap_err();
        fs::remove_dir_all(&dir).unwrap();
        assert!(err.to_string().contains("no face layer"), "{err}");
    }

    #[test]
    fn the_bangs_headwear_is_never_recoloured_as_hair() {
        // Regression: the headwear was merged into the bangs before they
        // were recoloured, so a pearl pin the accessory check keeps 3 px off
        // the picture (the recolour's reach is 2) was painted over as hair.
        let dir = temp("pearl");
        let bangs = [(140, 80, 260, 130)];
        let pearl = [(200, 90, 204, 94)];
        picture(&dir, &[(&bangs, [200, 200, 220]), (&[(203, 90, 207, 94)], [250, 250, 250])]);
        blob(&pearl, [250, 250, 250]).save(dir.join("headwear.png")).unwrap();
        let (set, report) = map_dir(&dir, Options { width: 300 }).unwrap();
        fs::remove_dir_all(&dir).unwrap();
        assert!(report.dropped.is_empty(), "{:?}", report.dropped);
        assert_eq!(report.merged["hair_front"], ["front hair", "headwear"]);
        // Canvas px = source px - (50, 10).
        assert_eq!(set.get(Role::HairFront).unwrap().get_pixel(150, 80), &Rgba([250, 250, 250, 255]));
    }

    #[test]
    fn cleans_the_layers_against_the_source_picture() {
        let dir = std::env::temp_dir().join(format!("vts-seethrough-clean-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        write_tags(&dir);
        // The picture: skin on white, a small nose mark and a red ribbon.
        let mut src = blob(&[(0, 0, W, H)], [255, 255, 255]);
        ops::over(&mut src, &blob(&[(150, 100, 250, 220)], [250, 220, 200]));
        ops::over(&mut src, &blob(&[(199, 176, 201, 184)], [140, 70, 60]));
        ops::over(&mut src, &blob(&[(190, 195, 210, 200)], [200, 80, 80]));
        ops::over(&mut src, &blob(&[(160, 84, 180, 94)], [200, 40, 40]));
        src.save(dir.join("src_img.png")).unwrap();
        // See-through's nose: the mark inside an opaque, darker skin disc.
        let mut nose = blob(&[(192, 172, 208, 188)], [232, 196, 180]);
        ops::over(&mut nose, &blob(&[(199, 176, 201, 184)], [140, 70, 60]));
        nose.save(dir.join("nose.png")).unwrap();
        // Headwear: the real ribbon and a grey strip the picture lacks.
        let mut wear = blob(&[(160, 84, 180, 94)], [205, 45, 40]);
        ops::over(&mut wear, &blob(&[(300, 40, 312, 90)], [150, 150, 150]));
        wear.save(dir.join("headwear.png")).unwrap();

        let (set, report) = map_dir(&dir, Options { width: 300 }).unwrap();
        fs::remove_dir_all(&dir).unwrap();

        assert_eq!(report.dropped.len(), 1, "{:?}", report.dropped);
        assert!(report.dropped[0].starts_with("headwear: an island"), "{:?}", report.dropped);
        assert!(report.cleaned.iter().any(|c| c.starts_with("nose: alpha re-derived")), "{:?}", report.cleaned);
        // The strip is gone from the bangs, the ribbon stays.
        // (The crop is 300 source px wide, so canvas px = source px - (50, 10).)
        let bangs = set.get(Role::HairFront).unwrap();
        let box_ = ops::alpha_bbox(bangs, 128).unwrap();
        assert!(box_.x1 <= 210, "the strip stayed: {box_:?}");
        let ribbon = bangs.get_pixel(120, 79);
        assert!(ribbon[0] > 150 && ribbon[1] < 100, "the ribbon went: {ribbon:?}");
        // Only the mark is left of the nose: much narrower than the 16 px disc.
        let nose = ops::alpha_bbox(set.get(Role::Nose).unwrap(), 128).unwrap();
        assert!(nose.width() < 8, "{nose:?}");
    }

    /// Round glasses over `write_tags`' eyes: 2 px frames of colour `frame`
    /// at radius 17 about each eye (y 157.5), a bridge between them, and a
    /// pale tint (alpha 60) inside.
    fn glasses(frame: [u8; 3]) -> RgbaImage {
        let mut img = RgbaImage::new(W, H);
        let rim = Rgba([frame[0], frame[1], frame[2], 255]);
        for cx in [177.5f32, 222.5] {
            for y in 0..H {
                for x in 0..W {
                    let d = ((x as f32 + 0.5 - cx).powi(2) + (y as f32 + 0.5 - 157.5).powi(2)).sqrt();
                    if d <= 15.0 {
                        img.put_pixel(x, y, Rgba([200, 225, 255, 60]));
                    } else if d <= 17.0 {
                        img.put_pixel(x, y, rim);
                    }
                }
            }
        }
        for y in 155..158 {
            for x in 193..207 {
                img.put_pixel(x, y, rim);
            }
        }
        img
    }

    /// The picture of the tags in `dir` composited back to front, with the
    /// tags `top` drawn last, in that order, over white.
    fn picture_of(dir: &Path, top: &[&str]) {
        let mut src = blob(&[(0, 0, W, H)], [255, 255, 255]);
        for name in ["topwear", "face", "eyewhite", "irides", "eyelash", "mouth"].iter().chain(top) {
            let path = dir.join(format!("{name}.png"));
            if path.is_file() {
                ops::over(&mut src, &image::open(&path).unwrap().into_rgba8());
            }
        }
        src.save(dir.join("src_img.png")).unwrap();
    }

    #[test]
    fn glasses_the_picture_shows_are_kept_and_glasses_it_lacks_are_dropped() {
        for worn in [true, false] {
            let dir = temp(if worn { "glasses" } else { "no-glasses" });
            glasses([90, 50, 40]).save(dir.join("eyewear.png")).unwrap();
            // A strand of the bangs crosses the left frame's top.
            let mut bangs = blob(&[(140, 80, 260, 130)], [200, 200, 220]);
            ops::over(&mut bangs, &blob(&[(170, 80, 175, 150)], [200, 200, 220]));
            bangs.save(dir.join("front hair.png")).unwrap();
            picture_of(&dir, if worn { &["eyewear", "front hair"] } else { &["front hair"] });
            let (set, report) = map_dir(&dir, Options { width: 300 }).unwrap();
            fs::remove_dir_all(&dir).unwrap();
            assert!(!report.skipped.iter().any(|s| s.contains("eyewear")), "{:?}", report.skipped);
            if !worn {
                // Painted on a face that wears none, over the eyes and the
                // skin the picture shows: dropped whole, so no glasses.
                assert!(set.get(Role::Eyewear).is_none());
                assert!(!report.merged.contains_key("eyewear"));
                assert_eq!(report.dropped.len(), 1, "{:?}", report.dropped);
                assert!(report.dropped[0].starts_with("eyewear: an island"), "{:?}", report.dropped);
                continue;
            }
            assert!(report.dropped.is_empty(), "{:?}", report.dropped);
            assert_eq!(report.merged["eyewear"], ["eyewear"]);
            assert!(report.roles.contains(&"eyewear".to_owned()));
            // Canvas px = source px - (50, 10): the frames stay, and the
            // tint the picture shows over the eye keeps its alpha.
            let eyewear = set.get(Role::Eyewear).unwrap();
            assert_eq!(eyewear.get_pixel(127, 163)[3], 255, "the frame's bottom");
            assert_eq!(eyewear.get_pixel(150, 146)[3], 255, "the bridge");
            let tint = i32::from(eyewear.get_pixel(127, 147)[3]);
            assert!((tint - 60).abs() <= 4, "the lens tint went to alpha {tint}");
            assert!(report.cleaned.iter().any(|c| c.starts_with("eyewear: the lenses' alpha")), "{:?}", report.cleaned);
            // Where the strand crosses the frame, the picture shows the
            // bangs, which the rig draws over the glasses.
            let order = report.cleaned.iter().find(|c| c.starts_with("eyewear: drawn under the bangs")).unwrap();
            assert!(order.contains("the glasses at 0 "), "{order}");
            assert!(!order.contains("the bangs at 0,"), "{order}");
        }
    }

    #[test]
    fn glasses_the_picture_lacks_shield_no_feature_from_its_cleanup() {
        // See-through painted the nose pad of glasses the face does not wear
        // over the nose's skin disc. Read raw from disk, the pad guarded the
        // disc from the nose's cleanup; dropped first, it guards nothing.
        // Glasses the picture shows still guard what they cover.
        let pad: [(u32, u32, u32, u32); 1] = [(194, 185, 206, 188)];
        for worn in [false, true] {
            let dir = temp(if worn { "pad-worn" } else { "pad" });
            let mut nose = blob(&[(192, 172, 208, 190)], [235, 200, 185]);
            ops::over(&mut nose, &blob(&[(199, 176, 201, 184)], [140, 70, 60]));
            nose.save(dir.join("nose.png")).unwrap();
            blob(&pad, [90, 50, 40]).save(dir.join("eyewear.png")).unwrap();
            let mut marks: Vec<Paint<'_>> =
                vec![(&[(199, 176, 201, 184)], [140, 70, 60]), (&[(190, 195, 210, 200)], [200, 80, 80])];
            if worn {
                marks.push((&pad, [90, 50, 40]));
            }
            picture(&dir, &marks);
            let (set, report) = map_dir(&dir, Options { width: 300 }).unwrap();
            fs::remove_dir_all(&dir).unwrap();
            // Canvas px = source px - (50, 10): the disc under the pad.
            let under_pad = set.get(Role::Nose).unwrap().get_pixel(146, 176)[3];
            assert_eq!(set.get(Role::Eyewear).is_some(), worn, "{:?}", report.dropped);
            assert_eq!(under_pad, if worn { 255 } else { 0 }, "worn {worn}: {:?}", report.cleaned);
        }
    }
}

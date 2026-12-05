//! One part per usable layer (plus the synthesized mouth interior), in paint
//! order: its mesh (3.3), its own motions (3.6, the hang of 3.5), its clip
//! masks and the warp it hangs from (3.4).

use image::{Rgba, RgbaImage};
use vts_layers::{Role, Side};
use vts_model::{Morph, param};

use crate::atlas::Sprite;
use crate::geom::{Bounds, smoothstep};
use crate::hair::FrontSplit;
use crate::measure::{Layer, Layers, Measure, si};
use crate::mesh::{self, GridMesh};
use crate::motions;
use crate::pin::{Own, Pin};
use crate::profile::{
    BODY_CELLS, CROP_ALPHA, Cells, EYEWEAR_CELLS, FACE_CELLS, FEATURE_CELLS, FRAME_SIDE_BAND, HAIR_BACK_CELLS,
    HAIR_BACK_HANG, HAIR_FRONT_CELLS, HAIR_SIDE_CELLS, HAIR_SIDE_HANG, HAIR_SIDE_L, HAIR_SIDE_L2, HAIR_SIDE_R,
    HAIR_SIDE_R2, MOUTH_INNER_MIX, MOUTH_INNER_ROWS, MOUTH_INNER_TINT, MOUTH_OPEN_HEIGHT, MOUTH_OPEN_MAX,
    MOUTH_OPEN_MIN, MOUTH_REF_W, MOUTH_SMALL_WIDEN, MOUTH_TONGUE, MOUTH_TONGUE_AT, MOUTH_TONGUE_MIX,
    MOUTH_TONGUE_RADII, MOUTH_TOP_BAND, MOUTH_TOP_SHADE, MOUTH_UPPER_SHARE, MOUTH_WIDEN, OPAQUE_ALPHA, PIN_RAMP,
    ROLL_DEG, SIDE_HANG_BAND, SWAY_BANGS, SWAY_LOCK, SWAY_LOCK_TIP,
};
use crate::raster::{self, Coverage, luma};
use crate::turn::{Family, Turn};

/// The deformer a part hangs from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WarpId {
    BodyWarp,
    FaceTurn,
    EyeTurn(Side),
    BrowTurn(Side),
    NoseTurn,
    MouthTurn,
    EyewearTurn,
    HairFrontTurn,
    HairBackTurn,
}

impl WarpId {
    /// The head's warps, in the tree's order.
    pub const TURNS: [WarpId; 10] = [
        WarpId::FaceTurn,
        WarpId::EyeTurn(Side::Left),
        WarpId::EyeTurn(Side::Right),
        WarpId::BrowTurn(Side::Left),
        WarpId::BrowTurn(Side::Right),
        WarpId::NoseTurn,
        WarpId::MouthTurn,
        WarpId::EyewearTurn,
        WarpId::HairFrontTurn,
        WarpId::HairBackTurn,
    ];

    pub fn id(self) -> &'static str {
        match self {
            WarpId::BodyWarp => "body_warp",
            WarpId::FaceTurn => "face_turn",
            WarpId::EyeTurn(Side::Left) => "eye_L_turn",
            WarpId::EyeTurn(Side::Right) => "eye_R_turn",
            WarpId::BrowTurn(Side::Left) => "brow_L_turn",
            WarpId::BrowTurn(Side::Right) => "brow_R_turn",
            WarpId::NoseTurn => "nose_turn",
            WarpId::MouthTurn => "mouth_turn",
            WarpId::EyewearTurn => "eyewear_turn",
            WarpId::HairFrontTurn => "hair_front_turn",
            WarpId::HairBackTurn => "hair_back_turn",
        }
    }

    /// The parallax a head warp carries; `None` for the body's.
    pub fn family(self) -> Option<Family> {
        Some(match self {
            WarpId::BodyWarp => return None,
            WarpId::FaceTurn => Family::Face,
            WarpId::EyeTurn(s) => Family::Eye(s),
            WarpId::BrowTurn(s) => Family::Brow(s),
            WarpId::NoseTurn => Family::Nose,
            WarpId::MouthTurn => Family::Mouth,
            WarpId::EyewearTurn => Family::Eyewear,
            WarpId::HairFrontTurn => Family::HairFront,
            WarpId::HairBackTurn => Family::HairBack,
        })
    }
}

/// When a part's triangles close by design (the fold check skips them then).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Closes {
    Never,
    /// When that eye shuts: eye whites and lower lashes.
    WithEye(Side),
    /// Collapsed at rest: the mouth interior.
    Always,
}

/// A part ready to texture.
#[derive(Debug, Clone)]
pub(crate) struct PartBuild {
    pub id: String,
    pub warp: WarpId,
    /// Rest positions, canvas pixels.
    pub pos: Vec<[f32; 2]>,
    /// The canvas point each vertex samples (its rest position, except on
    /// the collapsed mouth interior).
    pub tex: Vec<[f32; 2]>,
    pub indices: Vec<u16>,
    pub sprite: Sprite,
    pub opacity: f32,
    pub morphs: Vec<Morph>,
    pub clip: Vec<String>,
    pub closes: Closes,
}

fn cells(role: Role) -> Cells {
    match role {
        Role::Face => FACE_CELLS,
        Role::HairFront => HAIR_FRONT_CELLS,
        Role::HairSide(_) => HAIR_SIDE_CELLS,
        Role::HairBack => HAIR_BACK_CELLS,
        Role::Body | Role::Arm(_) => BODY_CELLS,
        Role::Eyewear => EYEWEAR_CELLS,
        _ => FEATURE_CELLS,
    }
}

fn warp_of(role: Role, layers: &Layers<'_>) -> WarpId {
    match role {
        Role::Body | Role::Arm(_) => WarpId::BodyWarp,
        Role::Face | Role::Blush(_) => WarpId::FaceTurn,
        Role::Eye(s) | Role::Iris(s) | Role::LashLower(s) | Role::Lash(s) => WarpId::EyeTurn(s),
        Role::Brow(s) => WarpId::BrowTurn(s),
        Role::Nose => WarpId::NoseTurn,
        Role::Mouth => WarpId::MouthTurn,
        Role::Eyewear => WarpId::EyewearTurn,
        Role::HairFront => WarpId::HairFrontTurn,
        Role::HairSide(_) if layers.has(Role::HairFront) => WarpId::HairFrontTurn,
        Role::HairSide(_) => WarpId::FaceTurn,
        Role::HairBack => WarpId::HairBackTurn,
    }
}

/// What every part's motions read besides its own layer.
pub(crate) struct Context<'a> {
    pub layers: &'a Layers<'a>,
    pub m: &'a Measure,
    pub turn: &'a Turn,
    pub torso: &'a crate::body::Torso<'a>,
    pub has_body: bool,
    /// The blush layers are the rigger's own (`blush.rs`): hidden at rest.
    pub painted_blush: bool,
    /// The sides whose lower lash is the rigger's own lid line (`lid.rs`):
    /// shown only while the eye smiles open.
    pub painted_lids: &'a [Side],
}

/// Builds every part, back to front. A layer whose mesh keeps no cell is
/// skipped and noted in `dropped`.
pub(crate) fn build(cx: &Context<'_>, dropped: &mut Vec<String>) -> Vec<PartBuild> {
    let (layers, m) = (cx.layers, cx.m);
    let mut parts = Vec::new();
    for (role, layer) in layers.iter() {
        let cov = Coverage::within(layer.img, CROP_ALPHA, layer.crop);
        let grid = if role == Role::Mouth {
            mesh::mouth_mesh(&cov, layer.crop, layer.lbox, cells(role), m.hh, &m.lip).map(|(grid, parting)| {
                parts.push(mouth_inner(layer, m, &parting));
                grid
            })
        } else {
            mesh::part_mesh(&cov, layer.crop, cells(role), m.hh)
        };
        let Some(GridMesh { pos, indices, upper }) = grid else {
            dropped.push(format!("{role}: no mesh cell holds paint"));
            continue;
        };
        let mut part = PartBuild {
            id: role.to_string(),
            warp: warp_of(role, layers),
            tex: pos.clone(),
            pos,
            indices,
            sprite: Sprite { image: raster::crop(layer.img, layer.crop), canvas: layer.crop },
            opacity: 1.0,
            morphs: Vec::new(),
            clip: Vec::new(),
            closes: Closes::Never,
        };
        add_motions(&mut part, role, layer, cx, &upper);
        parts.push(part);
    }
    parts
}

fn add_motions(part: &mut PartBuild, role: Role, layer: &Layer<'_>, cx: &Context<'_>, upper: &[bool]) {
    let (layers, m) = (cx.layers, cx.m);
    let pos = &part.pos;
    let hh = m.hh;
    // A hair layer cut by the canvas bottom: from `pin_top` down it blends
    // from the head's motion to the body's, its roll share rising from its
    // own hang (`hang`) to all of it. One cut by the left or right edge stays
    // on that edge (`side`), easing back over `FRAME_SIDE_BAND`; its sway
    // fades there too.
    // Within a pixel of an edge, every edge alike (crop boxes are in pixel
    // edges: `x1 = W` touches the right edge).
    let bottom_cut = layer.crop.y1 >= m.height - 1.0;
    let (left_cut, right_cut) = (layer.crop.x0 <= 1.0, layer.crop.x1 >= m.width - 1.0);
    let cut = bottom_cut || left_cut || right_cut;
    let side = side_hold(m.width, hh, [left_cut, right_cut]);
    let free = move |x: f32| 1.0 - side(x).abs();
    // The pin blends from the part's own hang and sway (`own`) to the body
    // from `pin_top` down, reaching the body at the canvas bottom (a top past
    // the bottom would turn the ramp over, so it stays above it). A lock
    // whose hang ends within `PIN_RAMP` of the bottom (rooted there, under
    // the bangs) blends from the chin like the back hair: started that low,
    // the head's roll about the chin, carried down to the lock's root, met
    // the body's motion within a few rows and folded them.
    let pin = |part: &mut PartBuild, pin_top: f32, own: Own<'_>| {
        let family = part.warp.family().expect("hair hangs from a head warp");
        let pin = Pin { m, turn: cx.turn, torso: cx.torso, family, has_body: cx.has_body };
        let top = if pin_top > m.height - PIN_RAMP * hh { pin_top.min(m.chin_y) } else { pin_top };
        let top = top.min(m.height - 1.0);
        let share = |y: f32| if bottom_cut { smoothstep(top, m.height, y) } else { 0.0 };
        let morphs = pin.morphs(&part.pos, &own, share, side);
        part.morphs.extend(morphs);
    };
    // The sway morph and its offsets at +1, which the pin reads.
    let sway = |part: &mut PartBuild, id: &'static str, top: f32| -> Vec<[f32; 2]> {
        let morph = motions::sway(id, &part.pos, top, layer.crop.y1, hh, free);
        let at_one = morph.keys[1].offsets.clone();
        part.morphs.push(morph);
        at_one
    };
    match role {
        Role::Eye(s) => {
            part.morphs.push(lids(m, s).white(s, pos));
            part.closes = Closes::WithEye(s);
        }
        Role::LashLower(s) => {
            let lids = lids(m, s);
            part.morphs.push(if cx.painted_lids.contains(&s) {
                lids.painted_lid(s, pos)
            } else {
                lids.lower_lash(s, pos)
            });
            part.closes = Closes::WithEye(s);
        }
        Role::Lash(s) => {
            part.morphs.push(lids(m, s).upper_lash(s, pos, layer.lbox, lower_edge(layer)));
        }
        Role::Iris(s) => {
            part.morphs.extend(motions::gaze(pos, m.iris_w[si(s)]));
            part.clip.push(Role::Eye(s).to_string());
        }
        Role::Brow(s) => {
            part.morphs.extend(motions::brow(s, pos, hh, [layer.lbox.cx(), layer.lbox.cy()]));
            if layers.get(Role::Face).is_some_and(|face| covered_by(layer, face)) {
                part.clip.push(Role::Face.to_string());
            }
        }
        Role::Mouth => {
            part.morphs.push(motions::mouth_open(pos, upper, m.mouth, opening(m)));
            part.morphs.push(motions::mouth_form(pos, m.mouth));
            part.morphs.push(motions::mouth_width(pos, m.mouth));
        }
        Role::Blush(_) => part.morphs.push(motions::blush(cx.painted_blush)),
        Role::HairFront if cut => {
            // Bangs cut by the frame sway as one piece (the pin answers one
            // sway).
            let sway_at_one = sway(part, param::HAIR_FRONT, layer.crop.y0);
            let own = Own { hang_pivot: [m.axis_x, m.chin_y], hang: &|_| 0.0, sway: param::HAIR_FRONT, sway_at_one };
            pin(part, m.chin_y, own);
        }
        Role::HairFront => {
            // The bangs and the locks hanging beside the face, each on its
            // own pendulum.
            let split = FrontSplit::new(layer.img, layer.crop, m);
            let bangs = motions::sway_by(param::HAIR_FRONT, pos, SWAY_BANGS * hh, |p| split.bangs(p));
            part.morphs.push(bangs);
            for (side, ids) in [(Side::Left, [HAIR_SIDE_L, HAIR_SIDE_L2]), (Side::Right, [HAIR_SIDE_R, HAIR_SIDE_R2])] {
                if split.locks[si(side)].is_some() {
                    let pos = &part.pos;
                    let upper = motions::sway_by(ids[0], pos, SWAY_LOCK * hh, |p| split.lock(side, p, false));
                    let lower = motions::sway_by(ids[1], pos, SWAY_LOCK_TIP * hh, |p| split.lock(side, p, true));
                    part.morphs.extend([upper, lower]);
                }
            }
        }
        Role::HairSide(s) => {
            let root = m.root_y[si(s)].unwrap_or(layer.crop.y0);
            let sway_at_one = sway(part, param::HAIR_SIDE, root);
            let band = root + SIDE_HANG_BAND * hh;
            let hang = |y: f32| HAIR_SIDE_HANG * smoothstep(root, band, y);
            let pivot = [layer.crop.cx(), root];
            if cut {
                pin(
                    part,
                    band.max(m.chin_y),
                    Own { hang_pivot: pivot, hang: &hang, sway: param::HAIR_SIDE, sway_at_one },
                );
            } else if let Some(h) = motions::hang(&part.pos, pivot, ROLL_DEG, hang) {
                part.morphs.push(h);
            }
        }
        Role::HairBack => {
            let sway_at_one = sway(part, param::HAIR_BACK, layer.crop.y0);
            let bottom = layer.crop.y1;
            let hang = |y: f32| if bottom > m.chin_y { HAIR_BACK_HANG * smoothstep(m.chin_y, bottom, y) } else { 0.0 };
            let pivot = [m.axis_x, m.chin_y];
            if cut {
                pin(part, m.chin_y, Own { hang_pivot: pivot, hang: &hang, sway: param::HAIR_BACK, sway_at_one });
            } else if let Some(h) = motions::hang(&part.pos, pivot, ROLL_DEG, hang) {
                part.morphs.push(h);
            }
        }
        // Glasses have no motion of their own: they ride their turn warp at
        // the nose's bridge, ignore blinks and the eye smile, clip to
        // nothing and mask nothing, so the eye whites still clip the irises
        // alone.
        Role::Body | Role::Arm(_) | Role::Face | Role::Nose | Role::Eyewear => {}
    }
}

/// A layer's drawn lower edge in each column of its landmark box: its
/// lowest opaque pixel there (the box's bottom where a column has none),
/// the box's end columns' past its ends.
fn lower_edge(layer: &Layer<'_>) -> impl Fn(f32) -> f32 {
    let b = layer.lbox;
    let alpha = if layer.faint { CROP_ALPHA } else { OPAQUE_ALPHA };
    let (x0, x1) = (b.x0 as u32, (b.x1 as u32).max(b.x0 as u32 + 1));
    let edge: Vec<f32> = (x0..x1)
        .map(|x| {
            (b.y0 as u32..b.y1 as u32)
                .rev()
                .find(|&y| layer.img.get_pixel(x, y)[3] >= alpha)
                .map_or(b.y1, |y| y as f32 + 1.0)
        })
        .collect();
    move |x: f32| edge[(x.floor() - x0 as f32).clamp(0.0, (edge.len() - 1) as f32) as usize]
}

/// How much a hair layer cut by the canvas's left or right edge (`cut`) is
/// held at `x` on a canvas `width` wide: signed, negative toward the left
/// edge, positive toward the right, easing from 1 at the edge to 0
/// `FRAME_SIDE_BAND` hh in, or at the middle of a canvas narrower than
/// that twice (two overlapping bands flipped the held direction at the
/// middle, where both still held).
fn side_hold(width: f32, hh: f32, cut: [bool; 2]) -> impl Fn(f32) -> f32 + Copy {
    let band = (FRAME_SIDE_BAND * hh).min(width / 2.0);
    move |x: f32| {
        let left = if cut[0] { smoothstep(band, 0.0, x) } else { 0.0 };
        let right = if cut[1] { smoothstep(width - band, width, x) } else { 0.0 };
        if left >= right { -left } else { right }
    }
}

/// An eye's lids: its white's landmark box and its crease.
fn lids(m: &Measure, side: Side) -> motions::Lids {
    motions::Lids { eye: m.eye[si(side)], crease: m.crease(side) }
}

/// How the mouth opens (3.6): a small mouth widens more and opens at least
/// `MOUTH_OPEN_MIN` hh, so it still reads; any opening at most
/// `MOUTH_OPEN_MAX` hh, so a wide smile does not drop its jaw.
fn opening(m: &Measure) -> motions::Opening {
    let short = (1.0 - m.mouth.w() / (MOUTH_REF_W * m.hh)).clamp(0.0, 1.0);
    let widen = MOUTH_WIDEN + MOUTH_SMALL_WIDEN * short;
    let h = (MOUTH_OPEN_HEIGHT * m.mouth.w() * (1.0 + widen)).max(MOUTH_OPEN_MIN * m.hh).min(MOUTH_OPEN_MAX * m.hh);
    motions::Opening { h, widen }
}

/// Whether every opaque pixel of `layer` lies on an opaque pixel of `under`;
/// for a faint layer (none reaches alpha 128, so "every opaque pixel" would
/// hold of none), every pixel of its crop (alpha >= 8).
fn covered_by(layer: &Layer<'_>, under: &Layer<'_>) -> bool {
    let c = layer.crop;
    let own = if layer.faint { CROP_ALPHA } else { OPAQUE_ALPHA };
    (c.y0 as u32..c.y1 as u32).all(|y| {
        (c.x0 as u32..c.x1 as u32)
            .all(|x| layer.img.get_pixel(x, y)[3] < own || under.img.get_pixel(x, y)[3] >= OPAQUE_ALPHA)
    })
}

/// The synthesized mouth interior (3.6): a strip over the mouth's columns,
/// `MOUTH_INNER_ROWS` cells high, every vertex collapsed onto the parting
/// line (`parting`, one point per column) at rest and opened by
/// `MouthOpenY` into the lens between the lips. Its sprite is a band in the
/// mouth's darkest colour, darker at the top and with a lighter tongue at the
/// bottom; each vertex samples it by its column and row, so the shading
/// follows the lens however it opens.
fn mouth_inner(mouth: &Layer<'_>, m: &Measure, parting: &[[f32; 2]]) -> PartBuild {
    // It opens exactly as the lips do; only its sprite needs 2 px at least.
    let open = opening(m);
    let h = open.h.max(2.0);
    let (x0, x1) = (parting[0][0], parting[parting.len() - 1][0]);
    let band = Bounds::new(
        x0,
        m.mouth.cy() - MOUTH_UPPER_SHARE * h,
        x1.max(x0 + 1.0),
        m.mouth.cy() + (1.0 - MOUTH_UPPER_SHARE) * h,
    );
    let rows = usize::from(MOUTH_INNER_ROWS);
    let (mut pos, mut tex, mut v) = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..=rows {
        let share = r as f32 / rows as f32;
        for p in parting {
            pos.push(*p);
            tex.push([p[0], band.y0 + share * band.h()]);
            v.push(share);
        }
    }
    let cols = parting.len();
    let mut indices = Vec::new();
    for r in 0..rows {
        for c in 0..cols - 1 {
            let at = |r: usize, c: usize| (r * cols + c) as u16;
            let (tl, tr, bl, br) = (at(r, c), at(r, c + 1), at(r + 1, c), at(r + 1, c + 1));
            indices.extend([bl, br, tl, tl, br, tr]);
        }
    }
    let morphs = vec![
        motions::mouth_inner_open(&pos, &v, m.mouth, open),
        motions::mouth_form(&pos, m.mouth),
        motions::mouth_width(&pos, m.mouth),
    ];
    PartBuild {
        id: "mouth_inner".to_owned(),
        warp: WarpId::MouthTurn,
        pos,
        tex,
        indices,
        sprite: Sprite { image: interior(band, m.mouth, inner_colour(mouth)), canvas: band },
        opacity: 1.0,
        morphs,
        clip: Vec::new(),
        closes: Closes::Always,
    }
}

/// The darkest opaque mouth colour mixed with the tint.
fn inner_colour(mouth: &Layer<'_>) -> [u8; 3] {
    let c = mouth.crop;
    let mut best: Option<(f32, [u8; 3])> = None;
    for threshold in [OPAQUE_ALPHA, CROP_ALPHA] {
        for y in c.y0 as u32..c.y1 as u32 {
            for x in c.x0 as u32..c.x1 as u32 {
                let p = mouth.img.get_pixel(x, y);
                if p[3] < threshold {
                    continue;
                }
                let l = luma([f32::from(p[0]), f32::from(p[1]), f32::from(p[2])]);
                if best.is_none_or(|(b, _)| l < b) {
                    best = Some((l, [p[0], p[1], p[2]]));
                }
            }
        }
        if best.is_some() {
            break;
        }
    }
    let dark = best.map_or(MOUTH_INNER_TINT, |(_, c)| c);
    [0, 1, 2].map(|i| {
        let v = f32::from(dark[i]) * (1.0 - MOUTH_INNER_MIX) + f32::from(MOUTH_INNER_TINT[i]) * MOUTH_INNER_MIX;
        raster::to_u8(v / 255.0)
    })
}

/// The interior's sprite over `band` (the opening's columns by its full
/// height): the interior colour `rgb`, darker over its top `MOUTH_TOP_BAND`
/// and lighter toward the tongue at the bottom middle (across measured in
/// the mouth's half-widths, so the tongue sits under its centre).
fn interior(band: Bounds, mouth: Bounds, rgb: [u8; 3]) -> RgbaImage {
    let (w, h) = (band.w().ceil().max(2.0) as u32, band.h().ceil().max(2.0) as u32);
    let half = (mouth.w() / 2.0).max(1.0);
    RgbaImage::from_fn(w, h, |x, y| {
        let across = (band.x0 + (x as f32 + 0.5) * band.w() / w as f32 - mouth.cx()) / half;
        let down = (y as f32 + 0.5) / h as f32;
        let [tx, ty] = MOUTH_TONGUE_AT;
        let [rx, ry] = MOUTH_TONGUE_RADII;
        let rt = (((across - tx) / rx).powi(2) + ((down - ty) / ry).powi(2)).sqrt();
        let tongue = MOUTH_TONGUE_MIX * smoothstep(1.0, 0.7, rt);
        let shade = 1.0 - MOUTH_TOP_SHADE * smoothstep(MOUTH_TOP_BAND, 0.0, down);
        let c = [0, 1, 2].map(|i| {
            let v = (f32::from(rgb[i]) * (1.0 - tongue) + f32::from(MOUTH_TONGUE[i]) * tongue) * shade;
            raster::to_u8(v / 255.0)
        });
        Rgba([c[0], c[1], c[2], 255])
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_side_hold_is_continuous_on_a_canvas_narrower_than_its_bands() {
        // Regression: the two bands overlapped on a canvas narrower than hh,
        // and the hold jumped from -0.6 (against moving right) to +0.6 (against
        // moving left) at the middle.
        let side = side_hold(100.0, 230.0, [true, true]);
        let mut x = 0.0;
        while x < 100.0 {
            assert!((side(x + 0.25) - side(x)).abs() < 0.05, "a jump at x {x}: {} -> {}", side(x), side(x + 0.25));
            x += 0.25;
        }
        assert_eq!((side(0.0), side(50.0), side(100.0)), (-1.0, 0.0, 1.0));
        // A canvas wide enough keeps the full band.
        let side = side_hold(1000.0, 200.0, [true, false]);
        assert!(side(99.0) < 0.0 && side(100.0) == 0.0);
    }
}

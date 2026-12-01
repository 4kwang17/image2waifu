//! One part per usable layer (plus the synthesized mouth interior), in paint
//! order: its mesh (3.3), its own motions (3.6, the hang of 3.5), its clip
//! masks and the warp it hangs from (3.4).

use image::{Rgba, RgbaImage};
use vts_layers::{Role, Side};
use vts_model::{Morph, param};

use crate::atlas::Sprite;
use crate::geom::{Bounds, smoothstep};
use crate::measure::{Layer, Layers, Measure, si};
use crate::mesh::{self, GridMesh};
use crate::motions;
use crate::pin::Pin;
use crate::profile::{
    BODY_CELLS, BODY_WARP, BROW_TURN, CROP_ALPHA, Cells, EYE_TURN, FACE_CELLS, FACE_TURN, FEATURE_CELLS,
    HAIR_BACK_CELLS, HAIR_BACK_HANG, HAIR_BACK_TURN, HAIR_FRONT_CELLS, HAIR_FRONT_TURN, HAIR_SIDE_CELLS,
    HAIR_SIDE_HANG, Lattice, MOUTH_INNER_GRID, MOUTH_INNER_MIX, MOUTH_INNER_TINT, MOUTH_INNER_WIDTH, MOUTH_OPEN_HEIGHT,
    MOUTH_OPEN_MAX, MOUTH_TONGUE, MOUTH_TONGUE_AT, MOUTH_TONGUE_MIX, MOUTH_TONGUE_RADII, MOUTH_TOP_SHADE, MOUTH_TURN,
    MOUTH_UPPER_SHARE, NOSE_TURN, OPAQUE_ALPHA, ROLL_DEG, SIDE_HANG_BAND,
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
    HairFrontTurn,
    HairBackTurn,
}

impl WarpId {
    /// The head's warps, in the tree's order.
    pub const TURNS: [WarpId; 9] = [
        WarpId::FaceTurn,
        WarpId::EyeTurn(Side::Left),
        WarpId::EyeTurn(Side::Right),
        WarpId::BrowTurn(Side::Left),
        WarpId::BrowTurn(Side::Right),
        WarpId::NoseTurn,
        WarpId::MouthTurn,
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
            WarpId::HairFrontTurn => "hair_front_turn",
            WarpId::HairBackTurn => "hair_back_turn",
        }
    }

    pub fn lattice(self) -> Lattice {
        match self {
            WarpId::BodyWarp => BODY_WARP,
            WarpId::FaceTurn => FACE_TURN,
            WarpId::EyeTurn(_) => EYE_TURN,
            WarpId::BrowTurn(_) => BROW_TURN,
            WarpId::NoseTurn => NOSE_TURN,
            WarpId::MouthTurn => MOUTH_TURN,
            WarpId::HairFrontTurn => HAIR_FRONT_TURN,
            WarpId::HairBackTurn => HAIR_BACK_TURN,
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
    pub has_body: bool,
}

/// Builds every part, back to front. A layer whose mesh keeps no cell is
/// skipped and noted in `dropped`.
pub(crate) fn build(cx: &Context<'_>, dropped: &mut Vec<String>) -> Vec<PartBuild> {
    let (layers, m) = (cx.layers, cx.m);
    let mut parts = Vec::new();
    for (role, layer) in layers.iter() {
        if role == Role::Mouth {
            parts.push(mouth_inner(layer, m));
        }
        let cov = Coverage::new(layer.img, CROP_ALPHA);
        let grid = if role == Role::Mouth {
            mesh::mouth_mesh(&cov, layer.crop, cells(role), m.hh, m.mouth.cy())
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
    // own hang (`hang`) to all of it.
    let cut = layer.crop.y1 >= m.height - 1.0;
    let pin = |part: &mut PartBuild, pin_top: f32, hang: &dyn Fn(f32) -> f32| {
        let family = part.warp.family().expect("hair hangs from a head warp");
        let pin = Pin { m, turn: cx.turn, family, has_body: cx.has_body };
        let share = |y: f32| smoothstep(pin_top, m.height, y);
        let roll = |y: f32| {
            let g = hang(y);
            g + (1.0 - g) * share(y)
        };
        let morphs = pin.morphs(&part.pos, share, roll);
        part.morphs.extend(morphs);
    };
    match role {
        Role::Eye(s) | Role::LashLower(s) => {
            part.morphs.push(motions::blink(s, pos, m.crease(s)));
            part.closes = Closes::WithEye(s);
        }
        Role::Lash(s) => {
            part.morphs.push(motions::lash_blink(s, pos, m.crease(s), m.eye[si(s)].h(), layer.lbox));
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
            part.morphs.push(motions::mouth_open(pos, upper, m.mouth.cx(), open_height(m)));
            part.morphs.push(motions::mouth_form(pos, m.mouth));
        }
        Role::Blush(_) => part.morphs.push(motions::blush()),
        Role::HairFront => {
            part.morphs.push(motions::sway(param::HAIR_FRONT, pos, layer.crop.y0, layer.crop.y1, hh));
            if cut {
                pin(part, m.chin_y, &|_| 0.0);
            }
        }
        Role::HairSide(s) => {
            let root = m.root_y[si(s)].unwrap_or(layer.crop.y0);
            part.morphs.push(motions::sway(param::HAIR_SIDE, pos, root, layer.crop.y1, hh));
            let band = root + SIDE_HANG_BAND * hh;
            let hang = |y: f32| HAIR_SIDE_HANG * smoothstep(root, band, y);
            if cut {
                pin(part, band.max(m.chin_y), &hang);
            } else if let Some(h) = motions::hang(pos, [layer.crop.cx(), root], ROLL_DEG, hang) {
                part.morphs.push(h);
            }
        }
        Role::HairBack => {
            part.morphs.push(motions::sway(param::HAIR_BACK, pos, layer.crop.y0, layer.crop.y1, hh));
            let bottom = layer.crop.y1;
            let hang = |y: f32| if bottom > m.chin_y { HAIR_BACK_HANG * smoothstep(m.chin_y, bottom, y) } else { 0.0 };
            if cut {
                pin(part, m.chin_y, &hang);
            } else if let Some(h) = motions::hang(pos, [m.axis_x, m.chin_y], ROLL_DEG, hang) {
                part.morphs.push(h);
            }
        }
        Role::Body | Role::Arm(_) | Role::Face | Role::Nose => {}
    }
}

/// `H`: the open mouth's height.
fn open_height(m: &Measure) -> f32 {
    (MOUTH_OPEN_HEIGHT * m.mouth.w()).min(MOUTH_OPEN_MAX * m.hh)
}

/// Whether every opaque pixel of `layer` lies on an opaque pixel of `under`.
fn covered_by(layer: &Layer<'_>, under: &Layer<'_>) -> bool {
    let c = layer.crop;
    (c.y0 as u32..c.y1 as u32).all(|y| {
        (c.x0 as u32..c.x1 as u32)
            .all(|x| layer.img.get_pixel(x, y)[3] < OPAQUE_ALPHA || under.img.get_pixel(x, y)[3] >= OPAQUE_ALPHA)
    })
}

/// The synthesized mouth interior (3.6): an ellipse in the mouth's darkest
/// colour, collapsed onto the lip line at rest and opened by `MouthOpenY`.
fn mouth_inner(mouth: &Layer<'_>, m: &Measure) -> PartBuild {
    let h = open_height(m);
    let (cx, lip) = (m.mouth.cx(), m.mouth.cy());
    let half = MOUTH_INNER_WIDTH * m.mouth.w() / 2.0;
    let open = Bounds::new(cx - half, lip - MOUTH_UPPER_SHARE * h, cx + half, lip + (1.0 - MOUTH_UPPER_SHARE) * h);
    let (cols, rows) = MOUTH_INNER_GRID;
    let xs = mesh::lines(open.x0, open.x1, cols);
    let ys = mesh::lines(open.y0, open.y1, rows);
    let grid = mesh::lattice_mesh(&xs, &ys, None, |_| true).expect("a full grid has cells");
    let pos: Vec<[f32; 2]> = grid.pos.iter().map(|p| [p[0], lip]).collect();
    let morphs = vec![motions::mouth_inner_open(&pos, &grid.pos, cx), motions::mouth_form(&pos, m.mouth)];
    PartBuild {
        id: "mouth_inner".to_owned(),
        warp: WarpId::MouthTurn,
        pos,
        tex: grid.pos,
        indices: grid.indices,
        sprite: Sprite { image: ellipse(open, inner_colour(mouth)), canvas: open },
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

/// A filled ellipse spanning the raster of box `b`, its alpha ramping to 0
/// over about one pixel at the edge: the interior colour `rgb`, a lighter
/// tongue in its lower part and a darker top.
fn ellipse(b: Bounds, rgb: [u8; 3]) -> RgbaImage {
    let (w, h) = (b.w().ceil().max(2.0) as u32, b.h().ceil().max(2.0) as u32);
    let (rx, ry) = (w as f32 / 2.0, h as f32 / 2.0);
    RgbaImage::from_fn(w, h, |x, y| {
        let (dx, dy) = ((x as f32 + 0.5 - rx) / rx, (y as f32 + 0.5 - ry) / ry);
        let r2 = dx * dx + dy * dy;
        // Distance to the edge in pixels, to first order: (1 - r²) / |∇r²|.
        let grad = 2.0 * ((dx / rx).powi(2) + (dy / ry).powi(2)).sqrt();
        let d = if grad > 0.0 { (1.0 - r2) / grad } else { rx.min(ry) };
        let a = (d + 0.5).clamp(0.0, 1.0);
        if a == 0.0 {
            return Rgba([0, 0, 0, 0]);
        }
        let [tx, ty] = MOUTH_TONGUE_RADII;
        let rt = ((dx / tx).powi(2) + ((dy - MOUTH_TONGUE_AT) / ty).powi(2)).sqrt();
        let tongue = MOUTH_TONGUE_MIX * smoothstep(1.0, 0.7, rt);
        let shade = 1.0 - MOUTH_TOP_SHADE * smoothstep(-0.2, -1.0, dy);
        let c = [0, 1, 2].map(|i| {
            let v = (f32::from(rgb[i]) * (1.0 - tongue) + f32::from(MOUTH_TONGUE[i]) * tongue) * shade;
            raster::to_u8(v / 255.0)
        });
        Rgba([c[0], c[1], c[2], raster::to_u8(a)])
    })
}

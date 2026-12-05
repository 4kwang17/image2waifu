//! Auto-rigger: turns a role-named [`LayerSet`] into a rigged [`Model`]
//! with blink, gaze, lip-sync mouth, head turn, breathing and hair physics,
//! from geometry alone (no machine learning).
//!
//! [`rig`] follows the "Auto-rigger" section of `docs/design/rig.md`; each
//! module does one step of it:
//!
//! | module | rig.md | job |
//! |---|---|---|
//! | `profile` | 3 | every tunable constant |
//! | `measure` | 3.2 | landmarks off the alpha: axis, eye row, chin, `hh` |
//! | `mesh` | 3.3 | grid meshes from the alpha, the mouth's lip-line cut |
//! | `atlas` | 3.3 | sprites packed into aligned, gapped pages; UVs |
//! | `parts` | 3.3, 3.6 | one part per layer, with its motions and masks |
//! | `motions` | 3.5, 3.6 | blink, gaze, brows, mouth, blush, sway, hang |
//! | `turn` | 3.5 | turn and nod as a pseudo-3D projection onto the head |
//! | `body` | 3.7 | body and breath, stated once for warp and head |
//! | `deformers` | 3.4 | the tree and each warp's covering rect |
//! | `physics` | 3.7 | hair springs |
//! | `expressions` | 3.8 | the default expressions |
//! | `checks` | 3.9 | the fold check |
//! | `inspect` | 3.9 | warnings about odd layers |
//!
//! The library does no file or thread work, so it runs on
//! `wasm32-unknown-unknown` too.
//!
//! The rigger ports the ideas and constants of Iki's auto-rigger (MIT,
//! `packages/editor/src/auto-rig`); each module names the Iki files it
//! follows.

mod atlas;
mod blush;
mod body;
mod checks;
mod deformers;
mod expressions;
mod geom;
mod hair;
mod inspect;
mod lid;
mod measure;
mod mesh;
mod motions;
mod parts;
mod physics;
mod pin;
pub mod profile;
mod raster;
mod report;
mod turn;

use std::collections::BTreeSet;

use vts_layers::{LayerSet, Role, Side};
use vts_model::{Mesh, Model, ModelError, Part, Texture, ValidationError, param};

use crate::measure::{Layers, Measure};
use crate::parts::PartBuild;
pub use crate::report::{PartSummary, Report, WarpSummary};

/// How to rig a layer set.
#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    /// The model's display name.
    pub name: String,
    /// Texture resolution relative to the layers (e.g. 0.5 for the web), in
    /// `(0, 1]`. Positions stay canvas pixels; only the atlas shrinks.
    pub texture_scale: f32,
    /// Run the fold check (3.9) and report its findings.
    pub check_folds: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self { name: "character".to_owned(), texture_scale: 1.0, check_folds: true }
    }
}

/// The largest canvas side a model may have (`vts-model`'s rule, rig.md
/// 1.11): a larger layer set is refused before any work is done.
pub const MAX_CANVAS: u32 = 16_384;

#[derive(Debug, thiserror::Error)]
pub enum RigError {
    #[error("the layer set lacks required roles: {}", names(.0))]
    MissingRoles(Vec<Role>),
    #[error("the canvas is {width} x {height} px; a model's sides must be 1..={max} px")]
    CanvasSize { width: u32, height: u32, max: u32 },
    #[error("required layer {0} has no pixel with alpha >= 8")]
    EmptyLayer(Role),
    #[error("the face is {width:.0} px wide; at least {min:.0} px are needed to mesh it")]
    FaceTooNarrow { width: f32, min: f32 },
    #[error("the face is {height:.0} px tall; at least {min:.0} px are needed to mesh it")]
    FaceTooShort { height: f32, min: f32 },
    #[error(
        "eye_L (centre x {left_x:.0}) is not to the right of eye_R (centre x {right_x:.0}); \
         the character's left eye is on the viewer's right"
    )]
    EyesSwapped { left_x: f32, right_x: f32 },
    #[error("the mouth (centre y {mouth_y:.0}) is not below the eyes (y {eye_y:.0})")]
    MouthAboveEyes { mouth_y: f32, eye_y: f32 },
    #[error("invalid option: {0}")]
    InvalidOption(String),
    #[error("cannot encode an atlas page")]
    Texture(#[source] ModelError),
    /// The rigger built a model that breaks the format's rules: a bug.
    #[error("the rigger built an invalid model (a bug): {0}")]
    Invalid(#[source] ValidationError),
}

/// A rigged model and the report on how it was built.
#[derive(Debug, Clone, PartialEq)]
pub struct Rigged {
    pub model: Model,
    pub report: Report,
}

/// Rigs `layers` into a model.
pub fn rig(layers: &LayerSet, options: &Options) -> Result<Rigged, RigError> {
    let missing = layers.missing_required();
    if !missing.is_empty() {
        return Err(RigError::MissingRoles(missing));
    }
    let (width, height) = (layers.width(), layers.height());
    if !(1..=MAX_CANVAS).contains(&width) || !(1..=MAX_CANVAS).contains(&height) {
        return Err(RigError::CanvasSize { width, height, max: MAX_CANVAS });
    }
    let scale = options.texture_scale;
    if !(scale > 0.0 && scale <= 1.0) {
        return Err(RigError::InvalidOption(format!("texture_scale {scale} is outside (0, 1]")));
    }
    let mut report = Report::default();
    // A set without a blush gets one painted, hidden at rest (3.8).
    let no_blush = Side::BOTH.iter().all(|&side| layers.get(Role::Blush(side)).is_none());
    let painted = if no_blush { blush::paint(layers) } else { None };
    let with_blush;
    let layers = match painted {
        Some(sides) => {
            let mut set = layers.clone();
            let ids: Vec<String> = sides.iter().map(|(side, _)| Role::Blush(*side).to_string()).collect();
            for (side, img) in sides {
                set.insert(Role::Blush(side), img).expect("painted at the set's size");
            }
            report.added.push(format!(
                "{}: the layer set has no blush, so the rigger painted one under each eye for ParamCheek (hidden \
                 at rest; smile, laugh and shy show it)",
                ids.join(", ")
            ));
            with_blush = set;
            &with_blush
        }
        None => layers,
    };
    let painted_blush = !report.added.is_empty();
    // An eye without a lower lash gets a lid line for its smile (3.8).
    let with_lids;
    let mut painted_lids = Vec::new();
    let layers = match lid::paint(layers) {
        Some(sides) => {
            let mut set = layers.clone();
            for (side, img) in sides {
                // A speck of a drawn lash stays under the line.
                let img = match set.get(Role::LashLower(side)) {
                    Some(drawn) => {
                        let mut both = drawn.clone();
                        image::imageops::overlay(&mut both, &img, 0, 0);
                        both
                    }
                    None => img,
                };
                set.insert(Role::LashLower(side), img).expect("painted at the set's size");
                painted_lids.push(side);
            }
            let ids: Vec<String> = painted_lids.iter().map(|side| Role::LashLower(*side).to_string()).collect();
            report.added.push(format!(
                "{}: the eye has no lower lash to speak of, so the rigger painted its lid line for the smile (shown \
                 only while the eye smiles open)",
                ids.join(", ")
            ));
            with_lids = set;
            &with_lids
        }
        None => layers,
    };
    let mut set = Layers::collect(layers, &mut report.dropped)?;
    if !set.has(Role::Body) {
        for side in Side::BOTH {
            if set.has(Role::Arm(side)) {
                set.remove(Role::Arm(side));
                report.dropped.push(format!("{}: arms ride the body, and there is no body layer", Role::Arm(side)));
            }
        }
    }
    let m = Measure::new(&set)?;
    report.measurements = m.entries().into_iter().collect();
    report.warnings = inspect::warnings(&set, &m);

    let turn = turn::Turn::new(&m);
    // A body layer always meshes: its crop box holds paint.
    let has_body = set.has(Role::Body);
    let body_crops: Vec<geom::Bounds> = [Role::Body, Role::Arm(Side::Left), Role::Arm(Side::Right)]
        .iter()
        .filter_map(|&r| set.get(r).map(|l| l.crop))
        .collect();
    // Within a pixel of the edge, as hair (`parts.rs`) and the bottom.
    let cut = [body_crops.iter().any(|c| c.x0 <= 1.0), body_crops.iter().any(|c| c.x1 >= m.width - 1.0)];
    let torso = body::Torso::new(&m, &turn, cut);
    let context = parts::Context {
        layers: &set,
        m: &m,
        turn: &turn,
        torso: &torso,
        has_body,
        painted_blush,
        painted_lids: &painted_lids,
    };
    let mut built = parts::build(&context, &mut report.dropped);
    // A clip mask whose layer was skipped would dangle.
    let ids: BTreeSet<String> = built.iter().map(|p| p.id.clone()).collect();
    for p in &mut built {
        p.clip.retain(|c| ids.contains(c));
    }
    let declared = declare(&built, has_body, &mut report.dropped);

    let sprites: Vec<atlas::Sprite> = built.iter().map(|p| p.sprite.clone()).collect();
    let atlas = atlas::pack(&sprites, scale);
    let tree = deformers::build(&built, &m, &turn, &torso, has_body);

    let mut model = Model::new(options.name.clone(), layers.width(), layers.height());
    model.generator = Some(format!("vts-rig {}", env!("CARGO_PKG_VERSION")));
    model.parameters =
        param::STANDARD.iter().filter(|s| declared.contains(s.id)).map(param::Standard::to_parameter).collect();
    model.parameters.extend(profile::CUSTOM_PARAMS.iter().filter(|c| declared.contains(c.0)).map(
        |&(id, name, min, max, default)| vts_model::Parameter {
            id: id.to_owned(),
            name: name.to_owned(),
            min,
            max,
            default,
        },
    ));
    for page in &atlas.pages {
        model.textures.push(Texture::from_image(page).map_err(RigError::Texture)?);
        report.pages.push([page.width(), page.height()]);
    }
    let mut closes = Vec::with_capacity(built.len());
    for (i, p) in built.into_iter().enumerate() {
        let placed = atlas.placed[i];
        report.parts.push(PartSummary {
            id: p.id.clone(),
            parent: p.warp.id().to_owned(),
            vertices: p.pos.len(),
            triangles: p.indices.len() / 3,
            page: placed.page,
        });
        closes.push(p.closes);
        model.parts.push(Part {
            id: p.id,
            parent: Some(p.warp.id().to_owned()),
            mesh: Mesh {
                texture: placed.page,
                uvs: p.tex.iter().map(|&t| atlas.uv(i, t)).collect(),
                positions: p.pos,
                indices: p.indices,
            },
            opacity: p.opacity,
            morphs: p.morphs,
            clip: p.clip,
        });
    }
    model.deformers = tree.deformers;
    report.warps = tree.warps;
    model.physics = physics::rigs(&declared);
    model.expressions = expressions::expressions(&declared, &mut report.dropped);
    round_offsets(&mut model);
    model.validate().map_err(RigError::Invalid)?;

    if options.check_folds {
        let rig = vts_engine::Rig::new(model.clone()).map_err(|e| match e {
            vts_engine::EngineError::Invalid(v) => RigError::Invalid(v),
        })?;
        let found = checks::fold_check(&rig, &closes);
        report.fold_poses = found.poses;
        report.folds = found.folds;
    }
    Ok(Rigged { model, report })
}

/// The standard parameters this model's parts use (3.4), noting the motions
/// left out for lack of a layer.
fn declare(built: &[PartBuild], has_body: bool, dropped: &mut Vec<String>) -> BTreeSet<&'static str> {
    let has = |id: &str| built.iter().any(|p| p.id == id);
    let mut out: BTreeSet<&'static str> = [
        param::ANGLE_X,
        param::ANGLE_Y,
        param::ANGLE_Z,
        param::EYE_L_OPEN,
        param::EYE_R_OPEN,
        param::MOUTH_OPEN,
        param::MOUTH_FORM,
        param::BREATH,
    ]
    .into();
    let mut gate = |on: bool, ids: &[&'static str], why: &str| {
        if on {
            out.extend(ids);
        } else {
            dropped.push(format!("{}: {why}", ids.join(", ")));
        }
    };
    gate(has("iris_L") || has("iris_R"), &[param::EYE_BALL_X, param::EYE_BALL_Y], "no iris to move");
    gate(has("brow_L"), &[param::BROW_L_Y, param::BROW_L_ANGLE], "no brow_L");
    gate(has("brow_R"), &[param::BROW_R_Y, param::BROW_R_ANGLE], "no brow_R");
    gate(has("blush_L") || has("blush_R"), &[param::CHEEK], "no blush");
    gate(
        has_body,
        &[param::BODY_ANGLE_X, param::BODY_ANGLE_Y, param::BODY_ANGLE_Z],
        "no body (no body_warp; upper_body keeps only the breath)",
    );
    gate(has("hair_front"), &[param::HAIR_FRONT], "no hair_front");
    gate(has("hair_side_L") || has("hair_side_R"), &[param::HAIR_SIDE], "no side lock");
    gate(has("hair_back"), &[param::HAIR_BACK], "no hair_back");
    let hair = ["hair_front", "hair_side_L", "hair_side_R", "hair_back"].iter().any(|id| has(id));
    gate(hair, &[param::AMBIENT_SWAY], "no hair to sway");
    // The rigger's own parameters, wherever a part's morph uses one (the
    // locks split from the bangs).
    for (id, ..) in profile::CUSTOM_PARAMS {
        if built.iter().flat_map(|p| &p.morphs).flat_map(|m| &m.axes).any(|a| a.param == id) {
            out.insert(id);
        }
    }
    out
}

/// Rounds every morph offset to 1/100 px: the file stays small and a re-rig
/// is byte-stable, far below what shows.
fn round_offsets(model: &mut Model) {
    let round = |v: &mut [f32; 2]| *v = v.map(|c| (c * 100.0).round() / 100.0 + 0.0);
    for part in &mut model.parts {
        for key in part.morphs.iter_mut().flat_map(|m| m.keys.iter_mut()) {
            key.offsets.iter_mut().for_each(round);
        }
    }
    for d in &mut model.deformers {
        if let vts_model::Deformer::Warp(w) = d {
            for key in w.morphs.iter_mut().flat_map(|m| m.keys.iter_mut()) {
                key.offsets.iter_mut().for_each(round);
            }
        }
    }
}

fn names(roles: &[Role]) -> String {
    roles.iter().map(Role::to_string).collect::<Vec<_>>().join(", ")
}

#[cfg(test)]
mod tests;

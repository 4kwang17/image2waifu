//! The model's serde types. Field-level rules (ranges, lengths, references)
//! are checked by `validate.rs` and documented in `docs/design/rig.md`.

use serde::{Deserialize, Serialize};

use crate::texture::Texture;
use crate::{DEFAULT_FADE_SECONDS, FORMAT, VERSION};

/// A complete rigged puppet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    /// Always [`FORMAT`].
    pub format: String,
    /// The schema version, [`VERSION`] for models this crate writes.
    pub version: u32,
    /// The character's display name.
    pub name: String,
    /// What made the model, e.g. `vts-rig 0.1.0`; informational only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generator: Option<String>,
    /// The canvas the parts are laid out on, in pixels.
    pub canvas: Canvas,
    pub parameters: Vec<Parameter>,
    /// Atlas pages; meshes sample them by index.
    pub textures: Vec<Texture>,
    /// Drawable parts, back to front: the array order is the draw order.
    pub parts: Vec<Part>,
    /// Deformers, every parent before its children.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub deformers: Vec<Deformer>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub physics: Vec<PhysicsRig>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub expressions: Vec<Expression>,
}

impl Model {
    /// An empty model of the current format and version.
    pub fn new(name: impl Into<String>, width: u32, height: u32) -> Self {
        Self {
            format: FORMAT.to_owned(),
            version: VERSION,
            name: name.into(),
            generator: None,
            canvas: Canvas { width, height },
            parameters: Vec::new(),
            textures: Vec::new(),
            parts: Vec::new(),
            deformers: Vec::new(),
            physics: Vec::new(),
            expressions: Vec::new(),
        }
    }

    pub fn parameter(&self, id: &str) -> Option<&Parameter> {
        self.parameters.iter().find(|p| p.id == id)
    }

    pub fn part(&self, id: &str) -> Option<&Part> {
        self.parts.iter().find(|p| p.id == id)
    }

    pub fn deformer(&self, id: &str) -> Option<&Deformer> {
        self.deformers.iter().find(|d| d.id() == id)
    }
}

/// The logical canvas, in pixels. Model coordinates are pixels on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Canvas {
    pub width: u32,
    pub height: u32,
}

/// A controllable value: a head angle, how open an eye is, a physics output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Parameter {
    /// Stable id; see [`crate::param`] for the standard ones.
    pub id: String,
    /// A label for editors.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub name: String,
    pub min: f32,
    pub max: f32,
    /// The resting value, inside `min..=max`.
    pub default: f32,
}

/// A drawable piece of the character: one textured triangle mesh.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Part {
    /// Unique among parts. Auto-rigged parts use the layer role (`eye_L`).
    pub id: String,
    /// The deformer this part hangs from; none means model space as is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
    pub mesh: Mesh,
    /// Base opacity, `0..=1`, multiplied by every morph's opacity.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub opacity: f32,
    /// Per-vertex offsets keyed on parameters, summed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub morphs: Vec<Morph>,
    /// Ids of mask parts: this part draws only inside the union of their
    /// coverage. A mask is never itself clipped.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub clip: Vec<String>,
}

/// A triangle mesh in model space (canvas pixels) at rest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Mesh {
    /// Index into [`Model::textures`].
    pub texture: u32,
    /// Rest vertex positions, canvas pixels.
    pub positions: Vec<[f32; 2]>,
    /// Texture coordinates, one per vertex: `0..=1`, origin at the page's
    /// top-left corner.
    pub uvs: Vec<[f32; 2]>,
    /// Triangle list; its length is a multiple of 3.
    pub indices: Vec<u16>,
}

/// One parameter axis of a keyform grid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Axis {
    /// Id of the parameter that drives this axis.
    pub param: String,
    /// Parameter values the keys are authored at, strictly ascending, at
    /// least two.
    pub stops: Vec<f32>,
}

/// Per-point offsets (and, on parts, opacity) keyed on one or two parameters.
///
/// `keys` holds one key per combination of stops, the first axis varying
/// fastest: with axes `X` (3 stops) and `Y` (2 stops), key `i + 3 * j` is at
/// `(X.stops[i], Y.stops[j])`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Morph {
    pub axes: Vec<Axis>,
    pub keys: Vec<MorphKey>,
}

/// One authored pose of a [`Morph`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MorphKey {
    /// One offset per vertex (or warp control point), pixels, added to the
    /// rest position. Empty means no offset.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub offsets: Vec<[f32; 2]>,
    /// Opacity factor at this key, `0..=1`; parts only. Absent means 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opacity: Option<f32>,
}

/// A node of the deformer tree. Externally tagged in JSON:
/// `{"warp": {...}}` or `{"rotation": {...}}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Deformer {
    Warp(WarpDeformer),
    Rotation(RotationDeformer),
}

impl Deformer {
    pub fn id(&self) -> &str {
        match self {
            Deformer::Warp(w) => &w.id,
            Deformer::Rotation(r) => &r.id,
        }
    }

    pub fn parent(&self) -> Option<&str> {
        match self {
            Deformer::Warp(w) => w.parent.as_deref(),
            Deformer::Rotation(r) => r.parent.as_deref(),
        }
    }
}

/// A rectangle in canvas pixels.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

/// Bends whatever hangs from it through a lattice of control points.
///
/// At rest the lattice is regular: `cols × rows` equal cells over `rect`,
/// `(cols + 1) × (rows + 1)` control points stored row by row from the top,
/// left to right. Morph offsets move the control points; a point bound to a
/// rest cell lands at the same bilinear position in the moved cell.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarpDeformer {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
    pub rect: Rect,
    pub cols: u16,
    pub rows: u16,
    /// Control point offsets keyed on parameters, summed. Keys carry no
    /// opacity.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub morphs: Vec<Morph>,
}

impl WarpDeformer {
    /// `(cols + 1) * (rows + 1)`.
    pub fn point_count(&self) -> usize {
        (usize::from(self.cols) + 1) * (usize::from(self.rows) + 1)
    }

    /// The rest position of control point `(col, row)`.
    pub fn rest_point(&self, col: u16, row: u16) -> [f32; 2] {
        [
            self.rect.x + self.rect.width * f32::from(col) / f32::from(self.cols),
            self.rect.y + self.rect.height * f32::from(row) / f32::from(self.rows),
        ]
    }
}

/// Rotates, scales and moves whatever hangs from it about a pivot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RotationDeformer {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
    /// Canvas pixels.
    pub pivot: [f32; 2],
    /// Transform keys; angles and offsets add, scales multiply.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub morphs: Vec<RotationMorph>,
}

/// A [`RotationDeformer`]'s transform keyed on one or two parameters, laid
/// out as in [`Morph`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RotationMorph {
    pub axes: Vec<Axis>,
    pub keys: Vec<RotationKey>,
}

/// One authored transform of a [`RotationMorph`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RotationKey {
    /// Degrees, positive clockwise on screen.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub angle: f32,
    /// Translation of the pivot, pixels.
    #[serde(default, skip_serializing_if = "is_zero2")]
    pub offset: [f32; 2],
    /// Uniform scale about the pivot, `> 0`.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub scale: f32,
}

impl Default for RotationKey {
    fn default() -> Self {
        Self { angle: 0.0, offset: [0.0, 0.0], scale: 1.0 }
    }
}

/// A 1D spring that drives one parameter from others, lagging and
/// overshooting them: hair and accessory sway.
///
/// Each input's value is normalized to `-1..=1` around its default and
/// weighted; the spring position `x` chases their sum `T`. The output is
/// `default + scale * (x - L)`, where `L` is the lag inputs' share of `T`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhysicsRig {
    pub id: String,
    pub inputs: Vec<PhysicsInput>,
    pub output: PhysicsOutput,
    /// `> 0`.
    pub mass: f32,
    /// `> 0`, per second squared per unit mass.
    pub stiffness: f32,
    /// `>= 0`.
    pub damping: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhysicsInput {
    pub param: String,
    pub weight: f32,
    #[serde(default, skip_serializing_if = "InputMode::is_follow")]
    pub mode: InputMode,
}

/// What a held input value does to a physics rig's output.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputMode {
    /// The output settles displaced while the input is held.
    #[default]
    Follow,
    /// The output swings while the input moves and settles back to rest.
    Lag,
}

impl InputMode {
    fn is_follow(&self) -> bool {
        *self == InputMode::Follow
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhysicsOutput {
    pub param: String,
    /// Parameter units per unit of spring displacement.
    pub scale: f32,
}

/// A named pose a host plays by id: a smile, a pout, closed happy eyes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Expression {
    pub id: String,
    /// What the expression shows, for a picker such as an LLM.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
    /// Seconds, `>= 0`.
    #[serde(default = "default_fade", skip_serializing_if = "is_default_fade")]
    pub fade_in: f32,
    /// Seconds, `>= 0`.
    #[serde(default = "default_fade", skip_serializing_if = "is_default_fade")]
    pub fade_out: f32,
    pub params: Vec<ExpressionParam>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExpressionParam {
    pub param: String,
    pub value: f32,
    #[serde(default, skip_serializing_if = "Blend::is_add")]
    pub blend: Blend,
}

/// How an expression value combines with the parameter's current value.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Blend {
    #[default]
    Add,
    Multiply,
    Overwrite,
}

impl Blend {
    fn is_add(&self) -> bool {
        *self == Blend::Add
    }
}

fn one() -> f32 {
    1.0
}

fn default_fade() -> f32 {
    DEFAULT_FADE_SECONDS
}

fn is_default_fade(v: &f32) -> bool {
    *v == DEFAULT_FADE_SECONDS
}

// serde's skip_serializing_if hands a reference.
fn is_one(v: &f32) -> bool {
    *v == 1.0
}

fn is_zero(v: &f32) -> bool {
    *v == 0.0
}

fn is_zero2(v: &[f32; 2]) -> bool {
    *v == [0.0, 0.0]
}

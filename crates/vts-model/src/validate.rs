//! Structural validation. Every rule a model breaks is reported with the path
//! of the offending value, in document order.

use std::collections::{HashMap, HashSet};

use crate::{
    Axis, Deformer, Expression, FORMAT, Issue, Mesh, Model, Morph, Part, PhysicsRig, RotationDeformer, RotationMorph,
    VERSION, ValidationError, WarpDeformer,
};

/// The most parameter axes one morph may have.
pub const MAX_AXES: usize = 2;

/// The fastest a physics rig may respond, per second: both its natural
/// frequency `sqrt(stiffness / mass)` and its damping rate `damping / mass`
/// must stay at or below this, so the engine's fixed 1/60 s sub-step
/// integrates it stably.
pub const MAX_PHYSICS_RATE: f32 = 60.0;

/// The largest magnitude any number in a model may have (pixels, degrees,
/// parameter units, physics constants). Far beyond any real model, and far
/// enough below `f32::MAX` that one evaluation step (a morph sum, one
/// deformer) cannot overflow. Chains can still compound (nested deformers,
/// many scale keys multiplied), so the engine bounds what each step hands on;
/// see `docs/design/rig.md` 2.4.
pub const MAX_MAGNITUDE: f32 = 1e6;

/// The most stops one morph axis may have.
pub const MAX_STOPS: usize = 64;

/// The most cells a warp lattice may have along each side.
pub const MAX_WARP_CELLS: u16 = 256;

/// The largest canvas side, in pixels.
const MAX_CANVAS: u32 = 16_384;

/// The largest texture page side, in pixels: what desktop GPUs allocate. A
/// renderer still checks pages against its device's limit (2048 on some
/// WebGL2 devices), and decodes the pixels, which validation does not.
pub const MAX_TEXTURE_SIDE: u32 = 16_384;

/// Validation stops collecting after this many issues.
const MAX_ISSUES: usize = 64;

impl Model {
    /// Checks every structural rule of the format: ids, references, ranges,
    /// array lengths and finiteness. A model that passes can be evaluated
    /// without further checks.
    pub fn validate(&self) -> Result<(), ValidationError> {
        let mut v = Validator::new(self);
        v.model();
        ValidationError::from_issues(v.issues).map_or(Ok(()), Err)
    }
}

struct Validator<'a> {
    model: &'a Model,
    issues: Vec<Issue>,
    params: HashMap<&'a str, usize>,
    parts: HashMap<&'a str, usize>,
    deformers: HashMap<&'a str, usize>,
}

impl<'a> Validator<'a> {
    fn new(model: &'a Model) -> Self {
        Self {
            model,
            issues: Vec::new(),
            params: first_index(model.parameters.iter().map(|p| p.id.as_str())),
            parts: first_index(model.parts.iter().map(|p| p.id.as_str())),
            deformers: first_index(model.deformers.iter().map(Deformer::id)),
        }
    }

    fn issue(&mut self, path: impl Into<String>, message: impl Into<String>) {
        if self.issues.len() < MAX_ISSUES {
            self.issues.push(Issue { path: path.into(), message: message.into() });
        }
    }

    fn model(&mut self) {
        let m = self.model;
        if m.format != FORMAT {
            self.issue("format", format!("expected {FORMAT:?}, found {:?}", m.format));
        }
        if m.version != VERSION {
            self.issue("version", format!("unsupported version {} (this build reads version {VERSION})", m.version));
        }
        for (name, side) in [("width", m.canvas.width), ("height", m.canvas.height)] {
            if !(1..=MAX_CANVAS).contains(&side) {
                self.issue(format!("canvas.{name}"), format!("{side} is outside 1..={MAX_CANVAS}"));
            }
        }
        self.parameters();
        self.textures();
        for (i, part) in m.parts.iter().enumerate() {
            self.part(i, part);
        }
        for (i, deformer) in m.deformers.iter().enumerate() {
            self.deformer(i, deformer);
        }
        let mut outputs: HashMap<&str, usize> = HashMap::new();
        for (i, rig) in m.physics.iter().enumerate() {
            self.physics(i, rig, &mut outputs);
        }
        let mut ids = HashMap::new();
        for (i, expr) in m.expressions.iter().enumerate() {
            self.expression(i, expr, &mut ids);
        }
    }

    /// Reports a blank id, or one an earlier entry of `list` already has.
    /// `first` is the index of the first entry with this id.
    fn id(&mut self, path: &str, id: &str, kind: &str, index: usize, list: &str, first: Option<usize>) {
        if id.trim().is_empty() {
            self.issue(format!("{path}.id"), "must not be blank");
        } else if let Some(j) = first
            && j != index
        {
            self.issue(format!("{path}.id"), format!("duplicate {kind} id {id:?} (first at {list}[{j}])"));
        }
    }

    fn parameters(&mut self) {
        let m = self.model;
        for (i, p) in m.parameters.iter().enumerate() {
            let path = format!("parameters[{i}]");
            let first = self.params.get(p.id.as_str()).copied();
            self.id(&path, &p.id, "parameter", i, "parameters", first);
            if [p.min, p.max, p.default].into_iter().any(|v| bad(v).is_some()) {
                self.issue(&path, "min, max and default must be finite and within ±1e6");
            } else if p.min >= p.max {
                self.issue(&path, format!("min {} is not below max {}", p.min, p.max));
            } else if !(p.min..=p.max).contains(&p.default) {
                self.issue(format!("{path}.default"), format!("{} is outside {}..={}", p.default, p.min, p.max));
            }
        }
    }

    fn textures(&mut self) {
        for (i, t) in self.model.textures.iter().enumerate() {
            let path = format!("textures[{i}]");
            if t.width == 0 || t.height == 0 {
                self.issue(&path, format!("{}x{} px has no pixels", t.width, t.height));
            } else if t.width > MAX_TEXTURE_SIDE || t.height > MAX_TEXTURE_SIDE {
                self.issue(&path, format!("{}x{} px; each side needs 1..={MAX_TEXTURE_SIDE}", t.width, t.height));
            }
            match t.png_size() {
                None => self.issue(format!("{path}.png"), "not a PNG file"),
                Some(size) if size != (t.width, t.height) => self.issue(
                    format!("{path}.png"),
                    format!("the PNG is {}x{} px, but the texture says {}x{} px", size.0, size.1, t.width, t.height),
                ),
                Some(_) => {}
            }
        }
    }

    fn part(&mut self, i: usize, part: &Part) {
        let path = format!("parts[{i}]");
        let first = self.parts.get(part.id.as_str()).copied();
        self.id(&path, &part.id, "part", i, "parts", first);
        if let Some(parent) = &part.parent
            && !self.deformers.contains_key(parent.as_str())
        {
            self.issue(format!("{path}.parent"), format!("unknown deformer {parent:?}"));
        }
        self.mesh(&format!("{path}.mesh"), &part.mesh);
        if !unit(part.opacity) {
            self.issue(format!("{path}.opacity"), format!("{} is outside 0..=1", part.opacity));
        }
        let vertices = part.mesh.positions.len();
        for (k, morph) in part.morphs.iter().enumerate() {
            self.morph(&format!("{path}.morphs[{k}]"), morph, vertices, "the mesh has", "vertices", true);
        }
        self.clip(&path, i, part);
    }

    fn mesh(&mut self, path: &str, mesh: &Mesh) {
        let textures = self.model.textures.len();
        if mesh.texture as usize >= textures {
            self.issue(
                format!("{path}.texture"),
                format!("texture {} out of range ({textures} textures)", mesh.texture),
            );
        }
        let n = mesh.positions.len();
        if n < 3 {
            self.issue(format!("{path}.positions"), format!("a mesh needs at least 3 vertices, found {n}"));
        } else if n > usize::from(u16::MAX) + 1 {
            self.issue(format!("{path}.positions"), format!("{n} vertices; 16-bit indices reach 65536"));
        }
        if mesh.uvs.len() != n {
            self.issue(format!("{path}.uvs"), format!("{} UVs for {n} vertices", mesh.uvs.len()));
        }
        if let Some((k, why)) = mesh.positions.iter().enumerate().find_map(|(k, p)| bad2(*p).map(|w| (k, w))) {
            self.issue(format!("{path}.positions[{k}]"), why);
        }
        if let Some((k, uv)) = mesh.uvs.iter().enumerate().find(|(_, uv)| !(unit(uv[0]) && unit(uv[1]))) {
            self.issue(format!("{path}.uvs[{k}]"), format!("{uv:?} is outside 0..=1"));
        }
        if mesh.indices.is_empty() {
            self.issue(format!("{path}.indices"), "a mesh needs at least one triangle");
        } else if !mesh.indices.len().is_multiple_of(3) {
            self.issue(format!("{path}.indices"), format!("length {} is not a multiple of 3", mesh.indices.len()));
        }
        if let Some((k, &index)) = mesh.indices.iter().enumerate().find(|&(_, &index)| usize::from(index) >= n) {
            self.issue(format!("{path}.indices[{k}]"), format!("index {index} out of range ({n} vertices)"));
        }
    }

    fn clip(&mut self, path: &str, i: usize, part: &Part) {
        let parts = &self.model.parts;
        let mut seen = HashSet::new();
        for (k, mask) in part.clip.iter().enumerate() {
            let at = format!("{path}.clip[{k}]");
            match self.parts.get(mask.as_str()) {
                None => self.issue(at, format!("unknown part {mask:?}")),
                Some(&j) if j == i => self.issue(at, "a part cannot clip itself"),
                Some(&j) if !parts[j].clip.is_empty() => {
                    self.issue(at, format!("mask {mask:?} is itself clipped; masks do not nest"));
                }
                Some(_) if !seen.insert(mask.as_str()) => self.issue(at, format!("duplicate mask {mask:?}")),
                Some(_) => {}
            }
        }
    }

    fn deformer(&mut self, i: usize, deformer: &Deformer) {
        let (kind, id, parent) = match deformer {
            Deformer::Warp(w) => ("warp", &w.id, &w.parent),
            Deformer::Rotation(r) => ("rotation", &r.id, &r.parent),
        };
        let path = format!("deformers[{i}].{kind}");
        let first = self.deformers.get(id.as_str()).copied();
        self.id(&path, id, "deformer", i, "deformers", first);
        if let Some(parent) = parent {
            match self.deformers.get(parent.as_str()) {
                None => self.issue(format!("{path}.parent"), format!("unknown deformer {parent:?}")),
                Some(&j) if j >= i => {
                    self.issue(format!("{path}.parent"), format!("{parent:?} must come before this deformer"));
                }
                Some(_) => {}
            }
        }
        match deformer {
            Deformer::Warp(w) => self.warp(&path, w),
            Deformer::Rotation(r) => self.rotation(&path, r),
        }
    }

    fn warp(&mut self, path: &str, w: &WarpDeformer) {
        let r = w.rect;
        if [r.x, r.y, r.width, r.height].into_iter().any(|v| bad(v).is_some()) || r.width < 1.0 || r.height < 1.0 {
            self.issue(format!("{path}.rect"), "must be finite, within ±1e6 and at least 1 px wide and high");
        }
        let cells = 1..=MAX_WARP_CELLS;
        if !cells.contains(&w.cols) || !cells.contains(&w.rows) {
            self.issue(path, format!("{} x {} cells; each side needs 1..={MAX_WARP_CELLS}", w.cols, w.rows));
            return;
        }
        for (k, morph) in w.morphs.iter().enumerate() {
            let at = format!("{path}.morphs[{k}]");
            self.morph(&at, morph, w.point_count(), "the lattice has", "control points", false);
        }
    }

    fn rotation(&mut self, path: &str, r: &RotationDeformer) {
        if let Some(why) = bad2(r.pivot) {
            self.issue(format!("{path}.pivot"), why);
        }
        for (k, morph) in r.morphs.iter().enumerate() {
            self.rotation_morph(&format!("{path}.morphs[{k}]"), morph);
        }
    }

    /// Checks the axes and returns the number of keys they call for.
    fn axes(&mut self, path: &str, axes: &[Axis]) -> Option<usize> {
        if axes.is_empty() || axes.len() > MAX_AXES {
            self.issue(format!("{path}.axes"), format!("a morph has 1 to {MAX_AXES} axes, found {}", axes.len()));
            return None;
        }
        let mut keys = Some(1usize);
        for (a, axis) in axes.iter().enumerate() {
            let at = format!("{path}.axes[{a}]");
            if !self.params.contains_key(axis.param.as_str()) {
                self.issue(format!("{at}.param"), format!("unknown parameter {:?}", axis.param));
            } else if axes[..a].iter().any(|b| b.param == axis.param) {
                self.issue(format!("{at}.param"), format!("parameter {:?} drives two axes", axis.param));
            }
            if !(2..=MAX_STOPS).contains(&axis.stops.len()) {
                self.issue(
                    format!("{at}.stops"),
                    format!("an axis needs 2..={MAX_STOPS} stops, found {}", axis.stops.len()),
                );
                keys = None;
                continue;
            }
            for (s, &stop) in axis.stops.iter().enumerate() {
                if let Some(why) = bad(stop) {
                    self.issue(format!("{at}.stops[{s}]"), why);
                } else if s > 0 && stop <= axis.stops[s - 1] {
                    let prev = axis.stops[s - 1];
                    self.issue(format!("{at}.stops[{s}]"), format!("{stop} is not above the previous stop {prev}"));
                }
            }
            // At most MAX_STOPS^MAX_AXES keys: no overflow, even on 32-bit targets.
            keys = keys.map(|k| k * axis.stops.len());
        }
        keys
    }

    fn key_count(&mut self, path: &str, expected: Option<usize>, found: usize) -> bool {
        match expected {
            Some(n) if n != found => {
                self.issue(
                    format!("{path}.keys"),
                    format!("expected {n} keys (one per combination of stops), found {found}"),
                );
                false
            }
            Some(_) => true,
            None => false,
        }
    }

    fn morph(&mut self, path: &str, morph: &Morph, points: usize, owner: &str, unit_name: &str, opacity: bool) {
        let expected = self.axes(path, &morph.axes);
        self.key_count(path, expected, morph.keys.len());
        for (k, key) in morph.keys.iter().enumerate() {
            let at = format!("{path}.keys[{k}]");
            let n = key.offsets.len();
            if n != 0 && n != points {
                self.issue(format!("{at}.offsets"), format!("{n} offsets, but {owner} {points} {unit_name}"));
            }
            if let Some((o, why)) = key.offsets.iter().enumerate().find_map(|(o, d)| bad2(*d).map(|w| (o, w))) {
                self.issue(format!("{at}.offsets[{o}]"), why);
            }
            match key.opacity {
                Some(_) if !opacity => self.issue(format!("{at}.opacity"), "only part morphs carry opacity"),
                Some(a) if !unit(a) => self.issue(format!("{at}.opacity"), format!("{a} is outside 0..=1")),
                _ => {}
            }
        }
    }

    fn rotation_morph(&mut self, path: &str, morph: &RotationMorph) {
        let expected = self.axes(path, &morph.axes);
        self.key_count(path, expected, morph.keys.len());
        for (k, key) in morph.keys.iter().enumerate() {
            let at = format!("{path}.keys[{k}]");
            if let Some(why) = bad(key.angle) {
                self.issue(format!("{at}.angle"), why);
            }
            if let Some(why) = bad2(key.offset) {
                self.issue(format!("{at}.offset"), why);
            }
            if bad(key.scale).is_some() || key.scale <= 0.0 {
                self.issue(format!("{at}.scale"), format!("{} is not a positive number", key.scale));
            }
        }
    }

    fn physics(&mut self, i: usize, rig: &PhysicsRig, outputs: &mut HashMap<&'a str, usize>) {
        let path = format!("physics[{i}]");
        let first = self.model.physics.iter().position(|r| r.id == rig.id);
        self.id(&path, &rig.id, "physics rig", i, "physics", first);
        if rig.inputs.is_empty() {
            self.issue(format!("{path}.inputs"), "a rig needs at least one input");
        }
        for (k, input) in rig.inputs.iter().enumerate() {
            let at = format!("{path}.inputs[{k}]");
            if !self.params.contains_key(input.param.as_str()) {
                self.issue(format!("{at}.param"), format!("unknown parameter {:?}", input.param));
            } else if rig.inputs[..k].iter().any(|j| j.param == input.param) {
                self.issue(format!("{at}.param"), format!("parameter {:?} is already an input", input.param));
            }
            if let Some(why) = bad(input.weight) {
                self.issue(format!("{at}.weight"), why);
            }
        }
        let out = &rig.output.param;
        let model = self.model;
        if !self.params.contains_key(out.as_str()) {
            self.issue(format!("{path}.output.param"), format!("unknown parameter {out:?}"));
        } else if rig.inputs.iter().any(|input| &input.param == out) {
            self.issue(format!("{path}.output.param"), format!("{out:?} is also an input of this rig"));
        } else if let Some(&j) = outputs.get(out.as_str()) {
            self.issue(format!("{path}.output.param"), format!("{out:?} is already driven by physics[{j}]"));
        } else {
            outputs.insert(&model.physics[i].output.param, i);
        }
        if let Some(why) = bad(rig.output.scale) {
            self.issue(format!("{path}.output.scale"), why);
        }
        let positive = |v: f32| bad(v).is_none() && v > 0.0;
        if !positive(rig.mass) {
            self.issue(format!("{path}.mass"), format!("{} is not a positive number", rig.mass));
        }
        if !positive(rig.stiffness) {
            self.issue(format!("{path}.stiffness"), format!("{} is not a positive number", rig.stiffness));
        }
        if bad(rig.damping).is_some() || rig.damping < 0.0 {
            self.issue(format!("{path}.damping"), format!("{} is negative, not finite or beyond ±1e6", rig.damping));
        }
        if positive(rig.mass) && positive(rig.stiffness) && bad(rig.damping).is_none() {
            let omega = (rig.stiffness / rig.mass).sqrt();
            if omega > MAX_PHYSICS_RATE {
                self.issue(
                    format!("{path}.stiffness"),
                    format!(
                        "natural frequency {omega:.1}/s exceeds {MAX_PHYSICS_RATE}/s; lower stiffness or raise mass"
                    ),
                );
            }
            let rate = rig.damping / rig.mass;
            if rate > MAX_PHYSICS_RATE {
                self.issue(
                    format!("{path}.damping"),
                    format!("damping rate {rate:.1}/s exceeds {MAX_PHYSICS_RATE}/s; lower damping or raise mass"),
                );
            }
        }
    }

    fn expression(&mut self, i: usize, expr: &'a Expression, ids: &mut HashMap<&'a str, usize>) {
        let path = format!("expressions[{i}]");
        if expr.id.trim().is_empty() {
            self.issue(format!("{path}.id"), "must not be blank");
        } else if let Some(&j) = ids.get(expr.id.as_str()) {
            self.issue(
                format!("{path}.id"),
                format!("duplicate expression id {:?} (first at expressions[{j}])", expr.id),
            );
        } else {
            ids.insert(&expr.id, i);
        }
        for (name, fade) in [("fade_in", expr.fade_in), ("fade_out", expr.fade_out)] {
            if bad(fade).is_some() || fade < 0.0 {
                self.issue(format!("{path}.{name}"), format!("{fade} is negative, not finite or beyond ±1e6"));
            }
        }
        if expr.params.is_empty() {
            self.issue(format!("{path}.params"), "an expression sets at least one parameter");
        }
        for (k, p) in expr.params.iter().enumerate() {
            let at = format!("{path}.params[{k}]");
            if !self.params.contains_key(p.param.as_str()) {
                self.issue(format!("{at}.param"), format!("unknown parameter {:?}", p.param));
            } else if expr.params[..k].iter().any(|q| q.param == p.param) {
                self.issue(format!("{at}.param"), format!("parameter {:?} is set twice", p.param));
            }
            if let Some(why) = bad(p.value) {
                self.issue(format!("{at}.value"), why);
            }
        }
    }
}

/// Each id's first index.
fn first_index<'a>(ids: impl Iterator<Item = &'a str>) -> HashMap<&'a str, usize> {
    let mut map = HashMap::new();
    for (i, id) in ids.enumerate() {
        map.entry(id).or_insert(i);
    }
    map
}

/// Why `v` is not a usable number, if it is not.
fn bad(v: f32) -> Option<&'static str> {
    if !v.is_finite() {
        Some("not finite")
    } else if v.abs() > MAX_MAGNITUDE {
        Some("beyond ±1e6")
    } else {
        None
    }
}

fn bad2(p: [f32; 2]) -> Option<&'static str> {
    bad(p[0]).or(bad(p[1]))
}

fn unit(v: f32) -> bool {
    (0.0..=1.0).contains(&v)
}

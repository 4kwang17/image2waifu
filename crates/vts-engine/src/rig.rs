//! A validated model compiled for evaluation, and the per-frame pose it
//! evaluates to.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use vts_model::{Axis, Deformer, MAX_MAGNITUDE, Mesh, Model, Morph};

use crate::deform::{self, Affine};
use crate::keyform;
use crate::{EngineError, ParamStore};

/// The largest magnitude an evaluated vertex coordinate can have, in canvas
/// pixels. Evaluation clamps every point to it after the part's morphs and
/// after each deformer, so a [`Frame`] is always finite, even for a valid but
/// pathological model (deep chains of extreme scales or extrapolating warps).
/// Real models stay orders of magnitude inside it.
pub const MAX_POSITION: f32 = 1e7;

/// A model ready to evaluate: validated, with every id resolved to an index.
///
/// A renderer uploads the static data once ([`Rig::mesh`]: indices, UVs,
/// texture page, laid out by [`Rig::vertex_range`]) and then, every frame,
/// only the positions and opacities that [`Rig::evaluate_into`] writes into a
/// [`Frame`]. Cloning is cheap: the model is shared.
#[derive(Debug, Clone)]
pub struct Rig {
    model: Arc<Model>,
    defaults: ParamStore,
    part_index: HashMap<String, usize>,
    parts: Vec<PartLinks>,
    deformers: Vec<DeformerLinks>,
    /// Part `i`'s vertices are `starts[i]..starts[i + 1]` of a frame's
    /// positions. Shared with every frame this rig makes, which is how
    /// [`Rig::evaluate_into`] recognizes them.
    starts: Arc<[usize]>,
}

#[derive(Debug, Clone)]
struct PartLinks {
    parent: Option<usize>,
    /// Parameter index of each axis of each morph.
    morphs: Vec<Vec<usize>>,
    clip: Vec<usize>,
    is_mask: bool,
}

#[derive(Debug, Clone)]
struct DeformerLinks {
    parent: Option<usize>,
    morphs: Vec<Vec<usize>>,
}

/// The evaluated pose of one part, borrowed from a [`Frame`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PartPose<'a> {
    /// Deformed vertex positions, canvas pixels, parallel to the mesh's.
    pub positions: &'a [[f32; 2]],
    /// Final opacity, `0..=1`.
    pub opacity: f32,
}

/// The pose of every part for one set of parameter values. Reuse one frame
/// across evaluations: after the first, evaluation allocates nothing.
///
/// Every part's positions sit in one array, in part order, so a renderer
/// uploads them with a single buffer write ([`Frame::positions`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    starts: Arc<[usize]>,
    positions: Vec<[f32; 2]>,
    opacities: Vec<f32>,
    deformers: Vec<DeformerPose>,
}

#[derive(Debug, Clone, PartialEq)]
enum DeformerPose {
    /// Current control points of a warp.
    Warp(Vec<[f32; 2]>),
    Rotation(Affine),
}

impl Frame {
    /// Every part's deformed vertex positions, canvas pixels, concatenated in
    /// part order: part `i`'s are at [`Rig::vertex_range`]`(i)`. Each
    /// coordinate is finite and within [`MAX_POSITION`].
    pub fn positions(&self) -> &[[f32; 2]] {
        &self.positions
    }

    /// Each part's final opacity, `0..=1`, in part order.
    pub fn opacities(&self) -> &[f32] {
        &self.opacities
    }

    pub fn part_count(&self) -> usize {
        self.opacities.len()
    }

    /// Part poses, in model order (the draw order).
    pub fn parts(&self) -> impl ExactSizeIterator<Item = PartPose<'_>> {
        (0..self.part_count()).map(|i| self.part(i))
    }

    pub fn part(&self, index: usize) -> PartPose<'_> {
        PartPose {
            positions: &self.positions[self.starts[index]..self.starts[index + 1]],
            opacity: self.opacities[index],
        }
    }
}

impl Rig {
    /// Validates `model` and compiles it.
    pub fn new(model: Model) -> Result<Self, EngineError> {
        model.validate()?;
        let defaults = ParamStore::new(&model.parameters);
        // Validation guarantees every reference below resolves.
        let resolve = |axes: &[Axis]| -> Vec<usize> {
            axes.iter().map(|a| defaults.index(&a.param).expect("validated parameter id")).collect()
        };
        let deformer_index: HashMap<&str, usize> =
            model.deformers.iter().enumerate().map(|(i, d)| (d.id(), i)).collect();
        let part_index: HashMap<String, usize> =
            model.parts.iter().enumerate().map(|(i, p)| (p.id.clone(), i)).collect();

        let mut parts: Vec<PartLinks> = model
            .parts
            .iter()
            .map(|p| PartLinks {
                parent: p.parent.as_deref().map(|id| deformer_index[id]),
                morphs: p.morphs.iter().map(|m| resolve(&m.axes)).collect(),
                clip: p.clip.iter().map(|id| part_index[id]).collect(),
                is_mask: false,
            })
            .collect();
        let masks: Vec<usize> = parts.iter().flat_map(|p| p.clip.iter().copied()).collect();
        for m in masks {
            parts[m].is_mask = true;
        }
        let deformers = model
            .deformers
            .iter()
            .map(|d| DeformerLinks {
                parent: d.parent().map(|id| deformer_index[id]),
                morphs: match d {
                    Deformer::Warp(w) => w.morphs.iter().map(|m| resolve(&m.axes)).collect(),
                    Deformer::Rotation(r) => r.morphs.iter().map(|m| resolve(&m.axes)).collect(),
                },
            })
            .collect();
        let starts = std::iter::once(0)
            .chain(model.parts.iter().scan(0, |end, p| {
                *end += p.mesh.positions.len();
                Some(*end)
            }))
            .collect();
        Ok(Self { model: Arc::new(model), defaults, part_index, parts, deformers, starts })
    }

    pub fn model(&self) -> &Model {
        &self.model
    }

    /// A parameter store for this rig, every value at its default.
    pub fn params(&self) -> ParamStore {
        self.defaults.clone()
    }

    pub fn part_count(&self) -> usize {
        self.parts.len()
    }

    pub fn part_index(&self, id: &str) -> Option<usize> {
        self.part_index.get(id).copied()
    }

    /// A part's static mesh data: indices, UVs, texture page and rest positions.
    pub fn mesh(&self, part: usize) -> &Mesh {
        &self.model.parts[part].mesh
    }

    /// Where part `part`'s vertices sit in [`Frame::positions`]; a renderer
    /// lays its UV buffer out the same way.
    pub fn vertex_range(&self, part: usize) -> Range<usize> {
        self.starts[part]..self.starts[part + 1]
    }

    /// The number of vertices of all parts together.
    pub fn vertex_count(&self) -> usize {
        self.starts[self.parts.len()]
    }

    /// The mask parts `part` is clipped to; empty when it is not clipped.
    pub fn clip_masks(&self, part: usize) -> &[usize] {
        &self.parts[part].clip
    }

    /// Whether some part is clipped to `part`.
    pub fn is_mask(&self, part: usize) -> bool {
        self.parts[part].is_mask
    }

    /// Part indices back to front.
    pub fn draw_order(&self) -> std::ops::Range<usize> {
        0..self.parts.len()
    }

    /// A frame sized for this rig, holding the pose at the default values.
    pub fn new_frame(&self) -> Frame {
        self.evaluate(&self.defaults)
    }

    /// Evaluates the pose at `params` into a new frame.
    pub fn evaluate(&self, params: &ParamStore) -> Frame {
        let mut frame = self.blank_frame();
        self.evaluate_into(params, &mut frame);
        frame
    }

    /// A frame of the right shape for this rig, not yet evaluated.
    fn blank_frame(&self) -> Frame {
        Frame {
            starts: Arc::clone(&self.starts),
            positions: vec![[0.0; 2]; self.vertex_count()],
            opacities: vec![0.0; self.parts.len()],
            deformers: self
                .model
                .deformers
                .iter()
                .map(|d| match d {
                    Deformer::Warp(w) => DeformerPose::Warp(Vec::with_capacity(w.point_count())),
                    Deformer::Rotation(_) => DeformerPose::Rotation(Affine::IDENTITY),
                })
                .collect(),
        }
    }

    /// Evaluates the pose at `params` into `frame`. A frame from
    /// [`Rig::new_frame`] or [`Rig::evaluate`] of this rig (or a clone of it)
    /// is reused without allocating; any other frame, e.g. one from the model
    /// a viewer just replaced, is first rebuilt for this rig.
    ///
    /// Each deformer is resolved once (warp control points, rotation
    /// affines); then each part's rest vertices get their morph offsets and
    /// pass up through their deformer chain, innermost first.
    ///
    /// # Panics
    ///
    /// If `params` is not a store of this rig's parameters (its length
    /// differs).
    pub fn evaluate_into(&self, params: &ParamStore, frame: &mut Frame) {
        assert_eq!(params.len(), self.defaults.len(), "the parameter store does not belong to this rig");
        if !Arc::ptr_eq(&frame.starts, &self.starts) {
            *frame = self.blank_frame();
        }
        let values = params.values();
        for (i, deformer) in self.model.deformers.iter().enumerate() {
            let links = &self.deformers[i];
            match (deformer, &mut frame.deformers[i]) {
                (Deformer::Warp(w), DeformerPose::Warp(points)) => {
                    deform::rest_lattice(w, points);
                    for (morph, axes) in w.morphs.iter().zip(&links.morphs) {
                        add_offsets(morph, axes, values, points);
                    }
                }
                (Deformer::Rotation(r), DeformerPose::Rotation(affine)) => {
                    let (mut angle, mut offset, mut scale) = (0.0, [0.0f32; 2], 1.0f32);
                    for (morph, axes) in r.morphs.iter().zip(&links.morphs) {
                        let (mut a, mut o, mut s) = (0.0, [0.0f32; 2], 0.0);
                        for (k, w) in weights(&morph.axes, axes, values).iter() {
                            let key = &morph.keys[k];
                            a += w * key.angle;
                            o = [o[0] + w * key.offset[0], o[1] + w * key.offset[1]];
                            s += w * key.scale;
                        }
                        angle += a;
                        offset = [offset[0] + o[0], offset[1] + o[1]];
                        scale *= s;
                    }
                    // Each key's scale is at most MAX_MAGNITUDE, but their
                    // product is not; saturate it (an infinite product would
                    // turn the affine into NaN).
                    *affine = Affine::about(r.pivot, angle, offset, scale.min(MAX_MAGNITUDE));
                }
                _ => unreachable!("the frame was built for this rig"),
            }
        }

        let Frame { positions, opacities, deformers, .. } = frame;
        for (i, part) in self.model.parts.iter().enumerate() {
            let links = &self.parts[i];
            let points = &mut positions[self.vertex_range(i)];
            points.copy_from_slice(&part.mesh.positions);
            let mut opacity = part.opacity;
            for (morph, axes) in part.morphs.iter().zip(&links.morphs) {
                opacity *= add_offsets(morph, axes, values, points);
            }
            opacities[i] = opacity.clamp(0.0, 1.0);
            for p in points {
                let q = bound(*p);
                *p = match links.parent {
                    Some(parent) => self.deform(deformers, parent, q),
                    None => q,
                };
            }
        }
    }

    /// Passes `p` through deformer `d` and its ancestors, innermost first,
    /// bounding the point after each.
    fn deform(&self, poses: &[DeformerPose], d: usize, mut p: [f32; 2]) -> [f32; 2] {
        let mut next = Some(d);
        while let Some(i) = next {
            p = bound(match (&poses[i], &self.model.deformers[i]) {
                (DeformerPose::Warp(points), Deformer::Warp(w)) => deform::warp_point(w, points, p),
                (DeformerPose::Rotation(affine), _) => affine.apply(p),
                _ => unreachable!("the frame was built for this rig"),
            });
            next = self.deformers[i].parent;
        }
        p
    }
}

/// `p` clamped to `±MAX_POSITION` on each axis. Validated inputs keep every
/// step finite before this clamp (see `MAX_MAGNITUDE`), and clamping keeps
/// the next step's inputs bounded in turn.
#[expect(clippy::manual_clamp, reason = "unlike clamp, max/min turn even a NaN into a finite value")]
fn bound([x, y]: [f32; 2]) -> [f32; 2] {
    [x.max(-MAX_POSITION).min(MAX_POSITION), y.max(-MAX_POSITION).min(MAX_POSITION)]
}

fn weights(axes: &[Axis], params: &[usize], values: &[f32]) -> keyform::Weights {
    keyform::weights(axes.iter().zip(params).map(|(axis, &p)| (axis.stops.as_slice(), values[p])))
}

/// Adds `morph`'s interpolated offsets to `points` and returns its
/// interpolated opacity factor.
fn add_offsets(morph: &Morph, axes: &[usize], values: &[f32], points: &mut [[f32; 2]]) -> f32 {
    let mut opacity = 0.0;
    for (k, w) in weights(&morph.axes, axes, values).iter() {
        let key = &morph.keys[k];
        opacity += w * key.opacity.unwrap_or(1.0);
        for (p, d) in points.iter_mut().zip(&key.offsets) {
            p[0] += w * d[0];
            p[1] += w * d[1];
        }
    }
    opacity
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_model::{axis, base_model, part, quad, shift};
    use vts_model::{MorphKey, Rect, RotationDeformer, RotationKey, RotationMorph, WarpDeformer, param};

    fn close(a: [f32; 2], b: [f32; 2]) -> bool {
        (a[0] - b[0]).abs() < 1e-3 && (a[1] - b[1]).abs() < 1e-3
    }

    #[test]
    fn rest_parameters_give_the_rest_mesh() {
        let mut m = base_model(&[param::EYE_L_OPEN]);
        let mut eye = part("eye_L", quad(10.0, 10.0, 20.0, 10.0));
        eye.morphs.push(Morph {
            axes: vec![axis(param::EYE_L_OPEN, &[0.0, 1.0])],
            keys: vec![shift(4, [0.0, 5.0]), MorphKey::default()],
        });
        m.parts.push(eye);
        let rig = Rig::new(m).unwrap();
        let frame = rig.new_frame();
        assert_eq!(frame.part(0).positions, rig.mesh(0).positions);
        assert_eq!(frame.part(0).opacity, 1.0);
    }

    #[test]
    fn part_morphs_interpolate_and_sum() {
        let mut m = base_model(&[param::EYE_L_OPEN, param::ANGLE_X, param::ANGLE_Y]);
        let mut eye = part("eye_L", quad(10.0, 10.0, 20.0, 10.0));
        // Blink: shut moves every vertex 4 px down.
        eye.morphs.push(Morph {
            axes: vec![axis(param::EYE_L_OPEN, &[0.0, 1.0])],
            keys: vec![shift(4, [0.0, 4.0]), MorphKey::default()],
        });
        // Turn x nod, 2D: corners (±6, ±2).
        eye.morphs.push(Morph {
            axes: vec![axis(param::ANGLE_X, &[-30.0, 0.0, 30.0]), axis(param::ANGLE_Y, &[-30.0, 30.0])],
            keys: vec![
                shift(4, [-6.0, 2.0]),
                shift(4, [0.0, 2.0]),
                shift(4, [6.0, 2.0]),
                shift(4, [-6.0, -2.0]),
                shift(4, [0.0, -2.0]),
                shift(4, [6.0, -2.0]),
            ],
        });
        m.parts.push(eye);
        let rig = Rig::new(m).unwrap();
        let mut params = rig.params();
        params.set_id(param::EYE_L_OPEN, 0.5);
        params.set_id(param::ANGLE_X, 15.0);
        params.set_id(param::ANGLE_Y, 15.0);
        let frame = rig.evaluate(&params);
        // Blink 2 px down; x: half of 6; y: 3/4 of the way from +2 to -2 = -1.
        assert!(close(frame.part(0).positions[0], [10.0 + 3.0, 10.0 + 2.0 - 1.0]), "{:?}", frame.part(0).positions);
    }

    #[test]
    fn opacity_multiplies_base_and_morphs() {
        let mut m = base_model(&[param::CHEEK, param::MOUTH_OPEN]);
        let mut blush = part("blush", quad(0.0, 0.0, 4.0, 4.0));
        blush.opacity = 0.8;
        let fade = |a, b| Morph {
            axes: vec![axis(param::CHEEK, &[0.0, 1.0])],
            keys: vec![
                MorphKey { offsets: Vec::new(), opacity: Some(a) },
                MorphKey { offsets: Vec::new(), opacity: Some(b) },
            ],
        };
        blush.morphs.push(fade(0.0, 1.0));
        blush.morphs.push(Morph { axes: vec![axis(param::MOUTH_OPEN, &[0.0, 1.0])], ..fade(1.0, 0.5) });
        m.parts.push(blush);
        let rig = Rig::new(m).unwrap();
        let mut params = rig.params();
        assert_eq!(rig.evaluate(&params).part(0).opacity, 0.0);
        params.set_id(param::CHEEK, 0.5);
        params.set_id(param::MOUTH_OPEN, 1.0);
        assert!((rig.evaluate(&params).part(0).opacity - 0.8 * 0.5 * 0.5).abs() < 1e-6);
    }

    /// A part in a warp that shifts it right 10 px at AngleX 30, inside a
    /// rotation that turns 90° about the origin at AngleZ 30.
    fn chain_model() -> Rig {
        let mut m = base_model(&[param::ANGLE_X, param::ANGLE_Z]);
        m.deformers.push(Deformer::Rotation(RotationDeformer {
            id: "head".to_owned(),
            parent: None,
            pivot: [0.0, 0.0],
            morphs: vec![RotationMorph {
                axes: vec![axis(param::ANGLE_Z, &[0.0, 30.0])],
                keys: vec![RotationKey::default(), RotationKey { angle: 90.0, ..RotationKey::default() }],
            }],
        }));
        m.deformers.push(Deformer::Warp(WarpDeformer {
            id: "turn".to_owned(),
            parent: Some("head".to_owned()),
            rect: Rect { x: 0.0, y: 0.0, width: 40.0, height: 40.0 },
            cols: 1,
            rows: 1,
            morphs: vec![Morph {
                axes: vec![axis(param::ANGLE_X, &[0.0, 30.0])],
                keys: vec![MorphKey::default(), shift(4, [10.0, 0.0])],
            }],
        }));
        let mut p = part("eye", quad(10.0, 10.0, 10.0, 10.0));
        p.parent = Some("turn".to_owned());
        m.parts.push(p);
        Rig::new(m).unwrap()
    }

    #[test]
    fn deformer_chains_apply_innermost_first() {
        let rig = chain_model();
        let mut params = rig.params();
        params.set_id(param::ANGLE_X, 30.0);
        let frame = rig.evaluate(&params);
        assert!(close(frame.part(0).positions[0], [20.0, 10.0]));
        params.set_id(param::ANGLE_Z, 30.0);
        let frame = rig.evaluate(&params);
        // Shifted to (20, 10) by the warp, then turned 90° clockwise: (-10, 20).
        assert!(close(frame.part(0).positions[0], [-10.0, 20.0]), "{:?}", frame.part(0).positions[0]);
    }

    #[test]
    fn rotation_morphs_add_angles_and_offsets_and_multiply_scales() {
        let mut m = base_model(&[param::ANGLE_Z, param::BREATH]);
        let key = |angle, offset, scale| RotationKey { angle, offset, scale };
        m.deformers.push(Deformer::Rotation(RotationDeformer {
            id: "head".to_owned(),
            parent: None,
            pivot: [10.0, 10.0],
            morphs: vec![
                RotationMorph {
                    axes: vec![axis(param::ANGLE_Z, &[0.0, 30.0])],
                    keys: vec![key(0.0, [0.0, 0.0], 1.0), key(60.0, [0.0, 0.0], 2.0)],
                },
                RotationMorph {
                    axes: vec![axis(param::BREATH, &[0.0, 1.0])],
                    keys: vec![key(0.0, [0.0, 0.0], 1.0), key(30.0, [0.0, -4.0], 1.5)],
                },
            ],
        }));
        let mut p = part("face", quad(10.0, 10.0, 10.0, 10.0));
        p.parent = Some("head".to_owned());
        m.parts.push(p);
        let rig = Rig::new(m).unwrap();
        let mut params = rig.params();
        params.set_id(param::ANGLE_Z, 30.0);
        params.set_id(param::BREATH, 1.0);
        let frame = rig.evaluate(&params);
        // The pivot only moves by the offset.
        assert!(close(frame.part(0).positions[0], [10.0, 6.0]));
        // (20, 10) is 10 px right of the pivot: scaled 3x, turned 90°, offset up 4.
        assert!(close(frame.part(0).positions[1], [10.0, 36.0]), "{:?}", frame.part(0).positions[1]);
    }

    #[test]
    fn exposes_static_draw_data() {
        let mut m = base_model(&[param::EYE_L_OPEN]);
        m.parts.push(part("eye_L", quad(0.0, 0.0, 4.0, 4.0)));
        let mut iris = part("iris_L", quad(1.0, 1.0, 2.0, 2.0));
        iris.clip = vec!["eye_L".to_owned()];
        m.parts.push(iris);
        let rig = Rig::new(m).unwrap();
        assert_eq!(rig.draw_order().collect::<Vec<_>>(), vec![0, 1]);
        assert_eq!(rig.clip_masks(1), &[0]);
        assert!(rig.clip_masks(0).is_empty());
        assert!(rig.is_mask(0) && !rig.is_mask(1));
        assert_eq!(rig.part_index("iris_L"), Some(1));
        assert_eq!(rig.mesh(1).indices, vec![0, 1, 2, 2, 1, 3]);
        assert_eq!(rig.part_count(), 2);
    }

    #[test]
    fn evaluating_into_a_frame_reuses_its_buffers() {
        let rig = chain_model();
        let mut frame = rig.new_frame();
        let ptr = frame.positions().as_ptr();
        let mut params = rig.params();
        for v in [0.0, 10.0, 30.0] {
            params.set_id(param::ANGLE_X, v);
            rig.evaluate_into(&params, &mut frame);
        }
        assert_eq!(frame.positions().as_ptr(), ptr);
        assert_eq!(frame, rig.evaluate(&params));
        // A clone shares the model, and its frames are interchangeable.
        let clone = rig.clone();
        assert!(std::ptr::eq(clone.model(), rig.model()));
        clone.evaluate_into(&params, &mut frame);
        assert_eq!(frame.positions().as_ptr(), ptr);
    }

    #[test]
    fn positions_are_one_array_in_part_order() {
        let mut m = base_model(&[]);
        m.parts.push(part("a", quad(0.0, 0.0, 4.0, 4.0)));
        let mut b = part("b", quad(10.0, 0.0, 4.0, 4.0));
        b.mesh.positions.push([12.0, 6.0]);
        b.mesh.uvs.push([0.5, 1.0]);
        b.mesh.indices.extend([2, 3, 4]);
        m.parts.push(b);
        let rig = Rig::new(m).unwrap();
        assert_eq!((rig.vertex_range(0), rig.vertex_range(1), rig.vertex_count()), (0..4, 4..9, 9));
        let frame = rig.new_frame();
        assert_eq!(frame.positions().len(), 9);
        assert_eq!(frame.positions()[4..], rig.mesh(1).positions[..]);
        assert_eq!(frame.part(1).positions, rig.mesh(1).positions);
        assert_eq!(frame.opacities(), &[1.0, 1.0]);
        assert_eq!(frame.parts().len(), 2);
    }

    #[test]
    fn a_frame_from_another_rig_is_rebuilt_for_this_one() {
        let mut m = base_model(&[param::ANGLE_X, param::ANGLE_Z]);
        m.parts.push(part("a", quad(0.0, 0.0, 4.0, 4.0)));
        let small = Rig::new(m).unwrap();
        let big = chain_model();
        let mut frame = small.new_frame();
        let mut params = big.params();
        params.set_id(param::ANGLE_Z, 30.0);
        big.evaluate_into(&params, &mut frame);
        assert_eq!(frame, big.evaluate(&params));
        // And back: the deformer poses of the other rig are dropped too.
        small.evaluate_into(&small.params(), &mut frame);
        assert_eq!(frame, small.new_frame());
    }

    #[test]
    #[should_panic(expected = "the parameter store does not belong to this rig")]
    fn a_parameter_store_of_another_rig_is_refused() {
        let rig = chain_model();
        let other = Rig::new(base_model(&[param::BREATH])).unwrap();
        rig.evaluate(&other.params());
    }

    fn scaling(id: &str, parent: Option<&str>, morphs: usize) -> Deformer {
        let key = RotationKey { scale: 1e6, ..RotationKey::default() };
        Deformer::Rotation(RotationDeformer {
            id: id.to_owned(),
            parent: parent.map(str::to_owned),
            pivot: [0.0, 0.0],
            morphs: (0..morphs)
                .map(|_| RotationMorph { axes: vec![axis(param::BREATH, &[0.0, 1.0])], keys: vec![key, key] })
                .collect(),
        })
    }

    #[track_caller]
    fn assert_bounded(m: Model) {
        let rig = Rig::new(m).unwrap();
        let frame = rig.new_frame();
        let ok = |v: f32| v.is_finite() && v.abs() <= MAX_POSITION;
        assert!(frame.positions().iter().all(|p| ok(p[0]) && ok(p[1])), "{:?}", frame.positions());
    }

    /// Valid models whose chains compound past `f32::MAX` still evaluate to
    /// finite, bounded positions.
    #[test]
    fn compounding_chains_stay_finite() {
        let hang = |m: &mut Model, x: f32, parent: &str| {
            let mut p = part("p", quad(x, 0.0, 1.0, 1.0));
            p.parent = Some(parent.to_owned());
            m.parts.push(p);
        };
        // Seven scale keys of 1e6 multiplied on one rotation: 1e42 is inf.
        let mut m = base_model(&[param::BREATH]);
        m.deformers.push(scaling("r0", None, 7));
        hang(&mut m, 1.0, "r0");
        assert_bounded(m);
        // Seven nested rotations, each scaling by 1e6.
        let mut m = base_model(&[param::BREATH]);
        for i in 0..7 {
            let parent = (i > 0).then(|| format!("r{}", i - 1));
            m.deformers.push(scaling(&format!("r{i}"), parent.as_deref(), 1));
        }
        hang(&mut m, 1.0, "r6");
        assert_bounded(m);
        // Six nested 1 px warps stretching their right column by 1e6, with
        // the part far outside: extrapolation multiplies by ~1e6 per level.
        let mut m = base_model(&[param::BREATH]);
        let stretch = MorphKey { offsets: vec![[0.0, 0.0], [1e6, 0.0], [0.0, 0.0], [1e6, 0.0]], opacity: None };
        for i in 0..6 {
            m.deformers.push(Deformer::Warp(WarpDeformer {
                id: format!("w{i}"),
                parent: (i > 0).then(|| format!("w{}", i - 1)),
                rect: Rect { x: 0.0, y: 0.0, width: 1.0, height: 1.0 },
                cols: 1,
                rows: 1,
                morphs: vec![Morph {
                    axes: vec![axis(param::BREATH, &[0.0, 1.0])],
                    keys: vec![stretch.clone(), stretch.clone()],
                }],
            }));
        }
        hang(&mut m, 1e6 - 1.0, "w5");
        assert_bounded(m);
    }

    #[test]
    fn rejects_an_invalid_model() {
        let mut m = base_model(&[]);
        let mut p = part("face", quad(0.0, 0.0, 4.0, 4.0));
        p.mesh.indices[0] = 9;
        m.parts.push(p);
        let err = Rig::new(m).unwrap_err();
        assert_eq!(err.to_string(), "invalid model: parts[0].mesh.indices[0]: index 9 out of range (4 vertices)");
    }
}

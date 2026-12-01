//! A validated model compiled for evaluation, and the per-frame pose it
//! evaluates to.

use std::collections::HashMap;

use vts_model::{Axis, Deformer, Mesh, Model, Morph};

use crate::deform::{self, Affine};
use crate::keyform;
use crate::{EngineError, ParamStore};

/// A model ready to evaluate: validated, with every id resolved to an index.
///
/// A renderer uploads each part's static data once ([`Rig::mesh`]: indices,
/// UVs, texture page) and then, every frame, only the positions and opacity
/// that [`Rig::evaluate_into`] writes into a [`Frame`].
#[derive(Debug, Clone)]
pub struct Rig {
    model: Model,
    defaults: ParamStore,
    part_index: HashMap<String, usize>,
    parts: Vec<PartLinks>,
    deformers: Vec<DeformerLinks>,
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

/// The evaluated pose of one part.
#[derive(Debug, Clone, PartialEq)]
pub struct PartPose {
    /// Deformed vertex positions, canvas pixels, parallel to the mesh's.
    pub positions: Vec<[f32; 2]>,
    /// Final opacity, `0..=1`.
    pub opacity: f32,
}

/// The pose of every part for one set of parameter values. Reuse one frame
/// across evaluations: after the first, evaluation allocates nothing.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    parts: Vec<PartPose>,
    deformers: Vec<DeformerPose>,
}

#[derive(Debug, Clone, PartialEq)]
enum DeformerPose {
    /// Current control points of a warp.
    Warp(Vec<[f32; 2]>),
    Rotation(Affine),
}

impl Frame {
    /// Part poses, in model order (the draw order).
    pub fn parts(&self) -> &[PartPose] {
        &self.parts
    }

    pub fn part(&self, index: usize) -> &PartPose {
        &self.parts[index]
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
        Ok(Self { model, defaults, part_index, parts, deformers })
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
        let mut frame = Frame {
            parts: self
                .model
                .parts
                .iter()
                .map(|p| PartPose { positions: Vec::with_capacity(p.mesh.positions.len()), opacity: p.opacity })
                .collect(),
            deformers: self
                .model
                .deformers
                .iter()
                .map(|d| match d {
                    Deformer::Warp(w) => DeformerPose::Warp(Vec::with_capacity(w.point_count())),
                    Deformer::Rotation(_) => DeformerPose::Rotation(Affine::IDENTITY),
                })
                .collect(),
        };
        self.evaluate_into(params, &mut frame);
        frame
    }

    /// Evaluates the pose at `params` into `frame`, which must come from
    /// [`Rig::new_frame`] of this rig.
    ///
    /// Each deformer is resolved once (warp control points, rotation
    /// affines); then each part's rest vertices get their morph offsets and
    /// pass up through their deformer chain, innermost first.
    pub fn evaluate_into(&self, params: &ParamStore, frame: &mut Frame) {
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
                    let (mut angle, mut offset, mut scale) = (0.0, [0.0f32; 2], 1.0);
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
                    *affine = Affine::about(r.pivot, angle, offset, scale);
                }
                _ => unreachable!("frame does not belong to this rig"),
            }
        }

        for (i, part) in self.model.parts.iter().enumerate() {
            let links = &self.parts[i];
            let pose = &mut frame.parts[i];
            pose.positions.clear();
            pose.positions.extend_from_slice(&part.mesh.positions);
            let mut opacity = part.opacity;
            for (morph, axes) in part.morphs.iter().zip(&links.morphs) {
                opacity *= add_offsets(morph, axes, values, &mut pose.positions);
            }
            pose.opacity = opacity.clamp(0.0, 1.0);
            if let Some(parent) = links.parent {
                for p in &mut pose.positions {
                    *p = self.deform(&frame.deformers, parent, *p);
                }
            }
        }
    }

    /// Passes `p` through deformer `d` and its ancestors, innermost first.
    fn deform(&self, poses: &[DeformerPose], d: usize, mut p: [f32; 2]) -> [f32; 2] {
        let mut next = Some(d);
        while let Some(i) = next {
            p = match (&poses[i], &self.model.deformers[i]) {
                (DeformerPose::Warp(points), Deformer::Warp(w)) => deform::warp_point(w, points, p),
                (DeformerPose::Rotation(affine), _) => affine.apply(p),
                _ => unreachable!("frame does not belong to this rig"),
            };
            next = self.deformers[i].parent;
        }
        p
    }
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
        let ptr = frame.part(0).positions.as_ptr();
        let mut params = rig.params();
        for v in [0.0, 10.0, 30.0] {
            params.set_id(param::ANGLE_X, v);
            rig.evaluate_into(&params, &mut frame);
        }
        assert_eq!(frame.part(0).positions.as_ptr(), ptr);
        assert_eq!(frame, rig.evaluate(&params));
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

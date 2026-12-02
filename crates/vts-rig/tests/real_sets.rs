//! Rigs the real layer sets (`workspace/sample-layers`, `workspace/silver-layers`,
//! gitignored) and checks the model at every corner of its parameter box.
//! Each set is skipped with a message when absent.

use std::path::PathBuf;

use vts_engine::{Frame, ParamStore, Puppet, Rig};
use vts_layers::{LayerSet, Role};
use vts_model::{Deformer, Model, WarpDeformer, param};
use vts_rig::profile::{
    EYE_LIFT, EYEWEAR_LIFT, EYEWEAR_RIM, HAIR_SHELL, NOD_PITCH_DEG, NOSE_LIFT_TOP, SURFACE_EDGE, SURFACE_SPHERE,
    TURN_YAW_DEG,
};
use vts_rig::{Options, Rigged};

fn layers(name: &str) -> Option<LayerSet> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../workspace").join(name);
    if !dir.join("face.png").is_file() {
        eprintln!("skipped: no layer set at workspace/{name}");
        return None;
    }
    Some(LayerSet::load_dir(&dir).expect("the layer set loads"))
}

/// The head, body, eye and mouth parameters: their corners are crossed with
/// every other parameter at its min, its default and its max.
const CORNERS: [&str; 9] = [
    param::ANGLE_X,
    param::ANGLE_Y,
    param::ANGLE_Z,
    param::BODY_ANGLE_X,
    param::BODY_ANGLE_Y,
    param::BODY_ANGLE_Z,
    param::EYE_L_OPEN,
    param::EYE_R_OPEN,
    param::MOUTH_OPEN,
];

fn doubled_area(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f32 {
    (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
}

/// The fold check's triangle test (rig.md 3.9) on any pose: a triangle whose
/// signed area flips or falls below 10 % of rest, skipping the intended
/// closures and slivers.
struct Folds {
    rest: Vec<Vec<f32>>,
    found: Vec<String>,
}

impl Folds {
    fn new(rig: &Rig) -> Self {
        let frame = rig.evaluate(&rig.params());
        Self { rest: (0..rig.part_count()).map(|i| areas(rig, &frame, i)).collect(), found: Vec::new() }
    }

    fn check(&mut self, rig: &Rig, params: &ParamStore, frame: &Frame, pose: &str) {
        let shut = |id: &str| params.get_id(id).is_some_and(|v| v < 1.0);
        for i in 0..rig.part_count() {
            let closes = match rig.model().parts[i].id.as_str() {
                "mouth_inner" => true,
                "eye_L" | "lash_lower_L" => shut(param::EYE_L_OPEN),
                "eye_R" | "lash_lower_R" => shut(param::EYE_R_OPEN),
                _ => false,
            };
            if closes {
                continue;
            }
            for (t, (area, rest)) in areas(rig, frame, i).into_iter().zip(&self.rest[i]).enumerate() {
                let ratio = area / rest;
                if rest.abs() >= 0.01 && (ratio.is_nan() || ratio < 0.1) && self.found.len() < 20 {
                    self.found.push(format!(
                        "{} triangle {t}: {:.2} of rest at {pose}",
                        rig.model().parts[i].id,
                        area / rest
                    ));
                }
            }
        }
    }
}

fn areas(rig: &Rig, frame: &Frame, i: usize) -> Vec<f32> {
    let p = frame.part(i).positions;
    rig.mesh(i)
        .indices
        .chunks(3)
        .map(|t| doubled_area(p[usize::from(t[0])], p[usize::from(t[1])], p[usize::from(t[2])]))
        .collect()
}

/// A frame-cut part's vertices on the frame (hair, held by its pin; the body
/// and arms, by their weight and side hold): on the canvas bottom, and on a
/// side (with that side's x).
struct CutHair {
    part: usize,
    bottom: Vec<usize>,
    sides: Vec<(usize, f32)>,
}

/// How far hair cut by the frame strays from it: its vertices on the canvas
/// bottom rise above it, those on a side move in from it (worst of each,
/// with the pose).
struct Edges {
    parts: Vec<CutHair>,
    height: f32,
    worst: (f32, f32, String, String),
}

impl Edges {
    fn new(rig: &Rig) -> Self {
        let (w, h) = (rig.model().canvas.width as f32, rig.model().canvas.height as f32);
        let mut parts = Vec::new();
        let held = |id: &str| id.starts_with("hair") || id == "body" || id.starts_with("arm");
        for (i, part) in rig.model().parts.iter().enumerate().filter(|(_, p)| held(&p.id)) {
            let rest = &part.mesh.positions;
            let bottom = (0..rest.len()).filter(|&k| rest[k][1] >= h - 0.01).collect();
            let sides = (0..rest.len())
                .filter_map(|k| {
                    if rest[k][0] <= 0.01 {
                        Some((k, 0.0))
                    } else if rest[k][0] >= w - 0.01 {
                        Some((k, w))
                    } else {
                        None
                    }
                })
                .collect();
            parts.push(CutHair { part: i, bottom, sides });
        }
        Self { parts, height: h, worst: (0.0, 0.0, String::new(), String::new()) }
    }

    fn check(&mut self, frame: &Frame, pose: &str) {
        for CutHair { part, bottom, sides } in &self.parts {
            let p = frame.part(*part).positions;
            for &k in bottom {
                if self.height - p[k][1] > self.worst.0 {
                    self.worst.0 = self.height - p[k][1];
                    self.worst.2 = pose.to_owned();
                }
            }
            for &(k, x) in sides {
                let inward = (p[k][0] - x) * if x == 0.0 { 1.0 } else { -1.0 };
                if inward > self.worst.1 {
                    self.worst.1 = inward;
                    self.worst.3 = pose.to_owned();
                }
            }
        }
    }
}

fn warp<'m>(model: &'m Model, id: &str) -> &'m WarpDeformer {
    match model.deformer(id) {
        Some(Deformer::Warp(w)) => w,
        other => panic!("{id}: {other:?}"),
    }
}

/// The head's surface depth over its normalized radius (rig.md 3.5): a
/// sphere out to `SURFACE_SPHERE`, then a cubic easing to 0 at
/// `SURFACE_EDGE`.
fn surface_depth(r: f32) -> f32 {
    let (rs, re) = (SURFACE_SPHERE, SURFACE_EDGE);
    if r <= rs {
        return (1.0 - r * r).max(0.0).sqrt();
    }
    if r >= re {
        return 0.0;
    }
    let (g0, l) = ((1.0 - rs * rs).sqrt(), re - rs);
    let t = (r - rs) / l;
    (2.0 * t.powi(3) - 3.0 * t * t + 1.0) * g0 + (t.powi(3) - 2.0 * t * t + t) * l * (-rs / g0)
}

/// The glasses of a real set (rig.md 3.5, 3.6): on their own turn warp at
/// the nose's bridge (settling toward the face's rim), without motions or
/// masks of their own, unmoved by the eyes' motions, and changing nothing
/// else in the rig.
fn check_glasses(set: &LayerSet, model: &Model, m: &std::collections::BTreeMap<String, f32>) {
    let glasses = model.part("eyewear").expect("the glasses are rigged");
    assert_eq!(glasses.parent.as_deref(), Some("eyewear_turn"));
    assert!(glasses.morphs.is_empty() && glasses.clip.is_empty());
    assert!(model.parts.iter().all(|p| !p.clip.iter().any(|c| c == "eyewear")));
    assert_eq!(model.part("iris_L").unwrap().clip, ["eye_L"]);
    assert_eq!(model.part("iris_R").unwrap().clip, ["eye_R"]);
    let at = |id: &str| model.parts.iter().position(|p| p.id == id).unwrap();
    assert!(at("brow_L") < at("eyewear") && at("brow_R") < at("eyewear") && at("eyewear") < at("hair_front"));

    // The glasses' lattice and the left eye's lie on one grid; where they
    // share a control point, each key moves the glasses' further by the
    // depth between the nose's bridge and the eye (toward the rim, between
    // the glasses' settled lift and the eye's), turned by the key's pitch
    // and yaw (offsets are rounded to 1/100 px).
    assert_eq!(EYEWEAR_LIFT, NOSE_LIFT_TOP, "the glasses rest on the nose's bridge");
    let (g, e) = (warp(model, "eyewear_turn"), warp(model, "eye_L_turn"));
    let points = |w: &WarpDeformer| -> Vec<[f32; 2]> {
        (0..=w.rows).flat_map(|r| (0..=w.cols).map(move |c| (c, r))).map(|(c, r)| w.rest_point(c, r)).collect()
    };
    let (gp, ep) = (points(g), points(e));
    let (centre, radii) = ([m["axis_x"], m["head_cy"]], [m["head_rx"], m["head_ry"]]);
    let (mut shared, mut bridge) = (0, 0);
    for (i, p) in gp.iter().enumerate() {
        let Some(j) = ep.iter().position(|q| (q[0] - p[0]).abs() < 0.01 && (q[1] - p[1]).abs() < 0.01) else {
            continue;
        };
        shared += 1;
        let r = ((p[0] - centre[0]) / radii[0]).hypot((p[1] - centre[1]) / radii[1]);
        let lift = EYEWEAR_LIFT.min(EYEWEAR_RIM * HAIR_SHELL * surface_depth(r));
        bridge += usize::from(lift == EYEWEAR_LIFT);
        let depth = (lift - EYE_LIFT) * m["head_depth"];
        for (k, (gk, ek)) in g.morphs[0].keys.iter().zip(&e.morphs[0].keys).enumerate() {
            let (a, b) = ((k % 3) as f32 - 1.0, (k / 3) as f32 - 1.0);
            let (yaw, pitch) = ((a * TURN_YAW_DEG).to_radians(), (b * NOD_PITCH_DEG).to_radians());
            let want = [depth * pitch.cos() * yaw.sin(), -depth * pitch.sin()];
            let (go, eo) =
                (gk.offsets.get(i).copied().unwrap_or_default(), ek.offsets.get(j).copied().unwrap_or_default());
            let lead = [go[0] - eo[0], go[1] - eo[1]];
            assert!(
                (lead[0] - want[0]).abs() < 0.02 && (lead[1] - want[1]).abs() < 0.02,
                "key {k} at {p:?}: the glasses lead the eye by {lead:?}, want {want:?}"
            );
        }
    }
    assert!(shared > 20 && bridge > 10, "{shared} shared control points, {bridge} at the bridge's lift");

    // The eyes' own motions leave the glasses where they are.
    let rig = Rig::new(model.clone()).unwrap();
    let k = rig.part_index("eyewear").unwrap();
    let rest = rig.evaluate(&rig.params()).part(k).positions.to_vec();
    let mut params = rig.params();
    for (id, v) in [
        (param::EYE_L_OPEN, 0.0),
        (param::EYE_R_OPEN, 0.0),
        ("ParamEyeLSmile", 1.0),
        ("ParamEyeRSmile", 1.0),
        (param::EYE_BALL_X, -1.0),
        (param::BROW_L_Y, 1.0),
        (param::MOUTH_OPEN, 1.0),
    ] {
        assert!(params.set_id(id, v), "{id}");
    }
    assert_eq!(rig.evaluate(&params).part(k).positions, rest.as_slice());

    // Rigged without them, every other part is the same.
    let mut bare = LayerSet::new(set.width(), set.height());
    for (role, img) in set.iter().filter(|(r, _)| *r != Role::Eyewear) {
        bare.insert(role, img.clone()).unwrap();
    }
    let without = vts_rig::rig(&bare, &Options { check_folds: false, ..Options::default() }).unwrap().model;
    let others: Vec<_> = model.parts.iter().filter(|p| p.id != "eyewear").collect();
    assert_eq!(others.len(), without.parts.len());
    for (a, b) in others.iter().zip(&without.parts) {
        assert_eq!((&a.id, &a.mesh.positions, &a.morphs, &a.clip), (&b.id, &b.mesh.positions, &b.morphs, &b.clip));
    }
    let deformers: Vec<_> = model.deformers.iter().filter(|d| d.id() != "eyewear_turn").collect();
    assert_eq!(deformers, without.deformers.iter().collect::<Vec<_>>());
}

/// Rigs the set and checks it; `expected` are the starts of the warnings it
/// must give, and it may give no others. `glasses`: whether the set wears
/// glasses (the picture shows them), which are then checked too.
fn check(name: &str, expected: &[&str], glasses: bool) {
    let Some(set) = layers(name) else { return };
    let Rigged { model, report } = vts_rig::rig(&set, &Options::default()).expect("the set rigs");
    if glasses {
        check_glasses(&set, &model, &report.measurements);
    } else {
        assert!(model.part("eyewear").is_none() && model.deformer("eyewear_turn").is_none());
        assert!(report.dropped.iter().any(|d| d == "eyewear: absent"), "{:?}", report.dropped);
    }
    eprintln!("{name}:\n{report}");
    model.validate().expect("a valid model");
    assert_eq!(Model::from_json(&model.to_json().unwrap()).unwrap(), model);
    assert!(report.folds.is_empty(), "unexpected folds: {:?}", report.folds);
    assert!(report.fold_poses > 500);
    for start in expected {
        assert!(
            report.warnings.iter().any(|w| w.starts_with(start)),
            "expected a warning starting {start:?}: {:?}",
            report.warnings
        );
    }
    assert!(
        report.warnings.iter().all(|w| expected.iter().any(|start| w.starts_with(start))),
        "unexpected warnings (layer sets made by an older `vts layers from-seethrough`? regenerate them): {:?}",
        report.warnings
    );
    for id in [param::ANGLE_X, param::EYE_BALL_X, param::BROW_L_Y, param::HAIR_FRONT, param::HAIR_BACK] {
        assert!(model.parameter(id).is_some(), "{id} is declared");
    }

    let rig = Rig::new(model.clone()).unwrap();
    let defaults = rig.params();
    let corner_ids: Vec<usize> = CORNERS.iter().filter_map(|id| defaults.index(id)).collect();
    let others: Vec<usize> = (0..defaults.len()).filter(|i| !corner_ids.contains(i)).collect();
    let mut params = rig.params();
    let mut frame = rig.new_frame();
    let mut folds = Folds::new(&rig);
    let mut edges = Edges::new(&rig);
    let mut poses = 0;
    for bits in 0..1u32 << corner_ids.len() {
        for rest in 0..3 {
            params.copy_from(&defaults);
            for (k, &i) in corner_ids.iter().enumerate() {
                let info = defaults.info(i);
                params.set(i, if bits >> k & 1 == 1 { info.max } else { info.min });
            }
            for &i in &others {
                let info = defaults.info(i);
                params.set(i, [info.min, info.default, info.max][rest]);
            }
            rig.evaluate_into(&params, &mut frame);
            poses += 1;
            assert!(
                frame.positions().iter().all(|p| p[0].is_finite() && p[1].is_finite()),
                "non-finite position at corner {bits:b}, others {rest}"
            );
            assert!(frame.opacities().iter().all(|o| (0.0..=1.0).contains(o)));
            folds.check(&rig, &params, &frame, &format!("corner {bits:b}, others {rest}"));
            edges.check(&frame, &format!("corner {bits:b}, others {rest}"));
        }
    }
    eprintln!("{name}: {poses} corner poses evaluated; frame-cut hair strays {:?}", edges.worst);
    assert!(folds.found.is_empty(), "folds at the corner poses: {:#?}", folds.found);
    // The sways as physics drives them: each spring on its own (the bangs
    // and a lock out of phase), each lock's two links independently, on the
    // head's turn, nod and roll at their min, rest and max (rig.md 3.9),
    // part by part: the bangs with their locks' links (all on hair_front),
    // the side locks, the back hair. With every sway at one end together,
    // silver's lock swinging against its bangs flipped a strand to -0.51
    // unseen.
    let axes = [param::ANGLE_X, param::ANGLE_Y, param::ANGLE_Z];
    let by_part: [&[&str]; 3] = [
        &[param::HAIR_FRONT, "ParamHairSideL", "ParamHairSideL2", "ParamHairSideR", "ParamHairSideR2"],
        &[param::HAIR_SIDE],
        &[param::HAIR_BACK],
    ];
    let mut sway_folds = Folds::new(&rig);
    for sways in by_part {
        let swayed: Vec<usize> = sways.iter().chain(&axes).filter_map(|id| defaults.index(id)).collect();
        for code in 0..3usize.pow(swayed.len() as u32) {
            params.copy_from(&defaults);
            let mut rest = code;
            for &i in &swayed {
                let info = defaults.info(i);
                params.set(i, [info.min, info.default, info.max][rest % 3]);
                rest /= 3;
            }
            rig.evaluate_into(&params, &mut frame);
            sway_folds.check(&rig, &params, &frame, &format!("{} sway pattern {code}", sways[0]));
        }
    }
    assert!(sway_folds.found.is_empty(), "folds at the sway patterns: {:#?}", sway_folds.found);
    // Every head and body angle at its extreme together, with the breath and
    // the sways: the cut bottom stays on the frame; the side hold, which
    // only acts inward and so does not add across motions, lets a cut side
    // in by up to about 3 px there (rig.md 3.5).
    assert!(edges.worst.0 < 1.0 && edges.worst.1 < 4.0, "frame-cut hair strays {:?}", edges.worst);

    // Each pin parameter between its keys and every pair of them at their
    // ends: within a pixel.
    let pins = [
        param::ANGLE_X,
        param::ANGLE_Y,
        param::ANGLE_Z,
        param::BODY_ANGLE_X,
        param::BODY_ANGLE_Y,
        param::BODY_ANGLE_Z,
        param::BREATH,
        param::HAIR_BACK,
        param::HAIR_FRONT,
    ];
    let ids: Vec<usize> = pins.iter().filter_map(|id| defaults.index(id)).collect();
    let mut edges = Edges::new(&rig);
    let z = defaults.index(param::ANGLE_Z).unwrap();
    for v in [-26.25, -18.75, -11.25, -3.75, 3.75, 11.25, 18.75, 26.25] {
        params.copy_from(&defaults);
        params.set(z, v);
        rig.evaluate_into(&params, &mut frame);
        edges.check(&frame, &format!("AngleZ {v}"));
    }
    for (n, &a) in ids.iter().enumerate() {
        for &b in &ids[n + 1..] {
            for va in [defaults.info(a).min, defaults.info(a).max] {
                for vb in [defaults.info(b).min, defaults.info(b).max] {
                    params.copy_from(&defaults);
                    params.set(a, va);
                    params.set(b, vb);
                    rig.evaluate_into(&params, &mut frame);
                    edges.check(&frame, &format!("{}={va} {}={vb}", defaults.info(a).id, defaults.info(b).id));
                }
            }
        }
    }
    eprintln!("{name}: off-key and paired poses: frame-cut hair strays {:?}", edges.worst);
    assert!(edges.worst.0 < 0.5 && edges.worst.1 < 1.0, "frame-cut hair strays {:?}", edges.worst);

    // The hair reads on a head turn without going wild: turn the head from
    // 0 to 30 in half a second and hold, and each hair spring swings to a
    // clear share of its range, but not to its end (v1's front hair peaked
    // under 0.1 of it).
    let mut puppet = Puppet::new(model.clone(), 3).unwrap();
    puppet.set_idle_enabled(false);
    let outputs: Vec<(String, usize)> =
        puppet.physics().outputs().map(|i| (puppet.params().info(i).id.clone(), i)).collect();
    let mut peak = vec![0.0f32; outputs.len()];
    for frame in 0..120 {
        let t = (frame as f32 / 15.0).min(1.0);
        puppet.set_param(param::ANGLE_X, 30.0 * t * t * (3.0 - 2.0 * t));
        puppet.update(1.0 / 30.0);
        for (k, &(_, i)) in outputs.iter().enumerate() {
            peak[k] = peak[k].max(puppet.params().get(i).abs());
        }
    }
    eprintln!("{name}: hair peaks on a turn: {:?}", outputs.iter().map(|o| &o.0).zip(&peak).collect::<Vec<_>>());
    for ((id, _), p) in outputs.iter().zip(&peak) {
        assert!((0.15..0.95).contains(p), "{id} peaks at {p}");
    }

    // A puppet runs idle, expressions and lip-sync on it.
    let mut puppet = Puppet::new(model, 11).unwrap();
    for (i, id) in ["smile", "laugh", "sad", "angry", "surprised", "shy", "eyes_closed"].iter().enumerate() {
        puppet.play_expression(id);
        for t in 0..120 {
            puppet.set_lip_sync(Some(((i * 120 + t) as f32 * 0.21).sin().abs()));
            let frame = puppet.update(1.0 / 60.0);
            assert!(frame.positions().iter().all(|p| p[0].is_finite() && p[1].is_finite()));
        }
    }
}

#[test]
fn the_sample_set_rigs_cleanly() {
    // The mapper drops the grey headwear strip See-through hallucinated
    // beside the hair, so nothing is left to warn about; it keeps the round
    // glasses the picture shows.
    check("sample-layers", &[], true);
}

#[test]
fn the_silver_set_rigs_cleanly() {
    // The mapper turned See-through's skin disc back into the picture's soft
    // nose shading, which still spans 0.16 hh at alpha 128. She wears no
    // glasses, and the mapper gives her none.
    check("silver-layers", &["nose: its box is"], false);
}

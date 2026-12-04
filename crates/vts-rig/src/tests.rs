//! Rules of `docs/design/rig.md` 3 on synthetic layer sets: shapes painted on
//! a small canvas, one per role, as in `vts-layers`'s See-through tests.

use image::{Rgba, RgbaImage};
use vts_engine::{Frame, Puppet, Rig};
use vts_layers::{LayerSet, Role, Side};
use vts_model::{Deformer, Model, Morph, param};

use super::*;
use crate::profile::{BODY_FOLLOW_ROLL, BODY_MOTIONS, BODY_ROLL_DEG, BREATH_HEAD_SHARE, head_roll};

pub(crate) const W: u32 = 400;
pub(crate) const H: u32 = 480;

const SKIN: [u8; 4] = [250, 220, 200, 255];

fn blank() -> RgbaImage {
    RgbaImage::new(W, H)
}

pub(crate) fn rect(img: &mut RgbaImage, x0: u32, y0: u32, x1: u32, y1: u32, c: [u8; 4]) {
    for y in y0..y1.min(H) {
        for x in x0..x1.min(W) {
            img.put_pixel(x, y, Rgba(c));
        }
    }
}

pub(crate) fn ellipse(img: &mut RgbaImage, cx: f32, cy: f32, rx: f32, ry: f32, c: [u8; 4]) {
    for y in 0..H {
        for x in 0..W {
            let (dx, dy) = ((x as f32 + 0.5 - cx) / rx, (y as f32 + 0.5 - cy) / ry);
            if dx * dx + dy * dy <= 1.0 {
                img.put_pixel(x, y, Rgba(c));
            }
        }
    }
}

pub(crate) fn layer(f: impl FnOnce(&mut RgbaImage)) -> RgbaImage {
    let mut img = blank();
    f(&mut img);
    img
}

/// A full set: face 200 px wide centred at x 200, eyes at y 180..200, a
/// mouth at y 270..278, round glasses over the eyes, hair, side locks,
/// blush and a body cut by the canvas bottom.
pub(crate) fn full_set() -> LayerSet {
    let mut set = LayerSet::new(W, H);
    let mut put = |role: Role, img: RgbaImage| {
        set.insert(role, img).unwrap();
    };
    put(Role::HairBack, layer(|i| rect(i, 80, 70, 320, 420, [60, 40, 30, 255])));
    put(
        Role::Body,
        layer(|i| {
            rect(i, 175, 290, 225, 370, SKIN);
            rect(i, 40, 360, 360, H, [40, 40, 60, 255]);
        }),
    );
    put(Role::Face, layer(|i| ellipse(i, 200.0, 200.0, 100.0, 120.0, SKIN)));
    for (side, x) in [(Side::Left, 250.0), (Side::Right, 150.0)] {
        put(Role::Blush(side), layer(|i| ellipse(i, x, 232.0, 15.0, 8.0, [255, 150, 150, 128])));
    }
    put(Role::Nose, layer(|i| rect(i, 197, 235, 203, 241, [200, 150, 140, 255])));
    put(Role::Mouth, layer(|i| rect(i, 185, 270, 215, 278, [150, 50, 60, 255])));
    for (side, x0) in [(Side::Left, 225), (Side::Right, 135)] {
        put(Role::Eye(side), layer(|i| rect(i, x0, 180, x0 + 40, 200, [255, 255, 255, 255])));
        put(Role::Iris(side), layer(|i| ellipse(i, x0 as f32 + 20.0, 190.0, 9.0, 9.0, [40, 80, 200, 255])));
        put(Role::LashLower(side), layer(|i| rect(i, x0 + 3, 199, x0 + 37, 202, [30, 20, 20, 255])));
        put(Role::Lash(side), layer(|i| rect(i, x0 - 3, 176, x0 + 43, 182, [20, 10, 10, 255])));
        put(Role::Brow(side), layer(|i| rect(i, x0, 158, x0 + 40, 164, [70, 50, 40, 255])));
    }
    put(Role::Eyewear, glasses());
    put(Role::HairSide(Side::Left), layer(|i| rect(i, 285, 110, 310, 380, [60, 40, 30, 255])));
    put(Role::HairSide(Side::Right), layer(|i| rect(i, 90, 110, 115, 380, [60, 40, 30, 255])));
    put(Role::HairFront, layer(|i| rect(i, 90, 60, 310, 140, [70, 50, 40, 255])));
    set
}

/// Round glasses over `full_set`'s eyes: 3 px frames at radius 26 about
/// each eye's centre (y 190), a bridge between them and a faint tint inside.
pub(crate) fn glasses() -> RgbaImage {
    layer(|i| {
        for cx in [155.0f32, 245.0] {
            ellipse(i, cx, 190.0, 26.0, 26.0, [40, 30, 35, 255]);
            ellipse(i, cx, 190.0, 23.0, 23.0, [200, 225, 255, 50]);
        }
        rect(i, 179, 186, 222, 189, [40, 30, 35, 255]);
    })
}

/// Only the required roles.
fn minimal_set() -> LayerSet {
    let full = full_set();
    let mut set = LayerSet::new(W, H);
    for role in Role::REQUIRED {
        set.insert(role, full.get(role).unwrap().clone()).unwrap();
    }
    set
}

fn rigged(set: &LayerSet) -> Rigged {
    rig(set, &Options::default()).unwrap_or_else(|e| panic!("rig failed: {e}"))
}

fn pose(rig: &Rig, values: &[(&str, f32)]) -> Frame {
    let mut params = rig.params();
    for &(id, v) in values {
        assert!(params.set_id(id, v), "no parameter {id}");
    }
    rig.evaluate(&params)
}

fn part_points<'a>(rig: &Rig, frame: &'a Frame, id: &str) -> &'a [[f32; 2]] {
    frame.part(rig.part_index(id).unwrap_or_else(|| panic!("no part {id}"))).positions
}

fn centroid(points: &[[f32; 2]]) -> [f32; 2] {
    let n = points.len() as f32;
    let s = points.iter().fold([0.0, 0.0], |a, p| [a[0] + p[0], a[1] + p[1]]);
    [s[0] / n, s[1] / n]
}

#[test]
fn reports_missing_roles_before_anything_else() {
    let mut set = LayerSet::new(4, 4);
    set.insert(Role::Face, RgbaImage::new(4, 4)).unwrap();
    let err = rig(&set, &Options::default()).unwrap_err();
    assert_eq!(err.to_string(), "the layer set lacks required roles: eye_L, eye_R, mouth");
}

#[test]
fn refuses_a_canvas_the_model_format_cannot_hold_before_any_work() {
    let set = |w: u32, h: u32| {
        let mut set = LayerSet::new(w, h);
        for role in Role::REQUIRED {
            set.insert(role, RgbaImage::new(w, h)).unwrap();
        }
        set
    };
    let err = rig(&set(MAX_CANVAS + 16, 4), &Options::default()).unwrap_err();
    assert!(matches!(err, RigError::CanvasSize { width: 16_400, height: 4, max: MAX_CANVAS }), "{err}");
    assert_eq!(err.to_string(), "the canvas is 16400 x 4 px; a model's sides must be 1..=16384 px");
    assert!(matches!(rig(&set(0, 0), &Options::default()), Err(RigError::CanvasSize { .. })));
    // The largest side passes the check (and then fails on its empty face).
    assert!(matches!(rig(&set(MAX_CANVAS, 4), &Options::default()), Err(RigError::EmptyLayer(Role::Face))));
    // The constant is the format's own limit.
    let mut model = Model::new("probe", MAX_CANVAS, 1);
    assert!(model.validate().is_ok());
    model.canvas.width += 1;
    assert!(model.validate().is_err());
}

#[test]
fn rigs_a_full_set_into_a_valid_model_with_every_motion() {
    let Rigged { model, report } = rigged(&full_set());
    model.validate().unwrap();
    let back = Model::from_json(&model.to_json().unwrap()).unwrap();
    assert_eq!(back, model);
    let ids: Vec<&str> = model.parameters.iter().map(|p| p.id.as_str()).collect();
    let mut expected: Vec<&str> = param::STANDARD.iter().map(|s| s.id).collect();
    // And the rigger's own: the eye smiles and the mouth's width (no lock
    // splits off bangs this short).
    expected.extend([crate::profile::EYE_L_SMILE, crate::profile::EYE_R_SMILE, crate::profile::MOUTH_WIDTH]);
    assert_eq!(ids, expected, "a full set declares every standard parameter");
    let parts: Vec<&str> = model.parts.iter().map(|p| p.id.as_str()).collect();
    assert_eq!(
        parts.iter().position(|&p| p == "mouth_inner").unwrap() + 1,
        parts.iter().position(|&p| p == "mouth").unwrap()
    );
    assert_eq!(parts.len(), full_set().len() + 1);
    let deformers: Vec<&str> = model.deformers.iter().map(Deformer::id).collect();
    assert_eq!(
        deformers,
        [
            "body_warp",
            "upper_body",
            "head",
            "face_turn",
            "eye_L_turn",
            "eye_R_turn",
            "brow_L_turn",
            "brow_R_turn",
            "nose_turn",
            "mouth_turn",
            "eyewear_turn",
            "hair_front_turn",
            "hair_back_turn"
        ]
    );
    assert_eq!(model.expressions.len(), 7);
    assert!(report.folds.is_empty(), "{:?}", report.folds);
    assert!(report.fold_poses > 500);
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    assert_eq!(report.measurements["axis_x"], 200.0);
    assert!((report.measurements["hh"] - 129.5).abs() < 1.0, "{}", report.measurements["hh"]);
    let text = report.to_string();
    assert!(text.contains("warp face_turn:") && text.contains("folds: none"), "{text}");
}

#[test]
fn the_eye_white_folds_onto_the_crease_and_the_lash_follows() {
    let Rigged { model, .. } = rigged(&full_set());
    let rig = Rig::new(model).unwrap();
    let shut = pose(&rig, &[(param::EYE_L_OPEN, 0.0)]);
    // crease = eye top + 0.72 of its height = 180 + 14.4.
    for p in part_points(&rig, &shut, "eye_L").iter().chain(part_points(&rig, &shut, "lash_lower_L")) {
        assert!((p[1] - 194.4).abs() < 0.02, "{p:?}");
    }
    // The upper lash (y 176..182) comes down: its bottom edge just under the
    // crease (+0.04 of the eye's height) and sagging in the middle, its top
    // half its thickness above.
    let lash = part_points(&rig, &shut, "lash_L");
    let rest_lash = rig.mesh(rig.part_index("lash_L").unwrap()).positions.clone();
    for (p, r) in lash.iter().zip(&rest_lash) {
        let u = (r[0] - 245.0) / 23.0;
        let expected = 195.2 - 0.5 * (182.0 - r[1]) + 0.3 * 6.0 * (1.0 - u * u);
        assert!((p[1] - expected).abs() < 0.02, "{r:?} -> {p:?}, expected y {expected}");
    }
    let rest = pose(&rig, &[]);
    assert_eq!(part_points(&rig, &shut, "eye_R"), part_points(&rig, &rest, "eye_R"), "the other eye stays open");
    // Smiling eyes (EyeOpen 0.85): the lid comes down, the white's lower edge
    // hardly rises, so the iris is not cut flat at the bottom.
    let soft = pose(&rig, &[(param::EYE_L_OPEN, 0.85)]);
    let bottom = |f: &Frame| part_points(&rig, f, "eye_L").iter().map(|p| p[1]).fold(f32::MIN, f32::max);
    let top = |f: &Frame| part_points(&rig, f, "eye_L").iter().map(|p| p[1]).fold(f32::MAX, f32::min);
    assert!(bottom(&rest) - bottom(&soft) < 0.05 * 20.0, "the lower edge rose {}", bottom(&rest) - bottom(&soft));
    assert!(top(&soft) - top(&rest) > 0.1 * 20.0, "the lid came down {}", top(&soft) - top(&rest));
}

#[test]
fn the_nose_leads_the_plate_on_a_turn_and_the_back_hair_lags() {
    let Rigged { model, .. } = rigged(&full_set());
    let rig = Rig::new(model).unwrap();
    let rest = pose(&rig, &[]);
    for sign in [1.0, -1.0] {
        let turned = pose(&rig, &[(param::ANGLE_X, 30.0 * sign)]);
        let dx = |id: &str| centroid(part_points(&rig, &turned, id))[0] - centroid(part_points(&rig, &rest, id))[0];
        let (nose, face, mouth, back) = (dx("nose"), dx("face"), dx("mouth"), dx("hair_back"));
        assert!(sign * face > 0.0, "the plate turns toward the turn");
        assert!(sign * nose > sign * mouth && sign * mouth > sign * face, "nose {nose}, mouth {mouth}, face {face}");
        // The back hair sits behind the centre: it moves the other way, the
        // upper body's follow aside, so less than the face.
        assert!(sign * back < 0.5 * sign * face, "back hair {back}, face {face}");
    }
    let up = pose(&rig, &[(param::ANGLE_Y, 30.0)]);
    let dy = |id: &str| centroid(part_points(&rig, &up, id))[1] - centroid(part_points(&rig, &rest, id))[1];
    assert!(dy("nose") < dy("face") && dy("face") < 0.0, "looking up raises the face, the nose more");
}

#[test]
fn the_head_rolls_about_the_chin() {
    let Rigged { model, report } = rigged(&full_set());
    let rig = Rig::new(model).unwrap();
    let chin = report.measurements["chin_y"];
    let rolled = pose(&rig, &[(param::ANGLE_Z, 30.0)]);
    let rest = pose(&rig, &[]);
    // Clockwise: the eyes, above the pivot, move toward the viewer's right.
    let dx = centroid(part_points(&rig, &rolled, "eye_R"))[0] - centroid(part_points(&rig, &rest, "eye_R"))[0];
    assert!(dx > 5.0, "{dx}");
    let mouth = centroid(part_points(&rig, &rolled, "mouth"));
    assert!(mouth[1] < chin, "the mouth stays above the chin");
}

/// Where a 14° world roll at `AngleZ` 30 takes `p` that first hangs back
/// by `g` of it about `hang`: with a body the head turns 12.5° about the
/// chin and the upper body 1.5° about the canvas bottom; without, the head
/// all 14°.
fn rolled(p: [f32; 2], chin: [f32; 2], body: bool, hang: [f32; 2], g: f32) -> [f32; 2] {
    let p = vts_engine::Affine::about(hang, -14.0 * g, [0.0, 0.0], 1.0).apply(p);
    let follow = BODY_FOLLOW_ROLL * BODY_ROLL_DEG;
    assert!((head_roll(body) + if body { follow } else { 0.0 } - 14.0).abs() < 1e-5);
    let p = vts_engine::Affine::about(chin, head_roll(body), [0.0, 0.0], 1.0).apply(p);
    if body { vts_engine::Affine::about([chin[0], H as f32], follow, [0.0, 0.0], 1.0).apply(p) } else { p }
}

#[test]
fn a_roll_turns_the_head_14_degrees_about_the_chin_and_the_hair_hangs() {
    for set in [full_set(), minimal_set()] {
        let body = set.get(Role::Body).is_some();
        let Rigged { model, report } = rigged(&set);
        let rig = Rig::new(model).unwrap();
        let chin = [report.measurements["axis_x"], report.measurements["chin_y"]];
        let (rest, roll) = (pose(&rig, &[]), pose(&rig, &[(param::ANGLE_Z, 30.0)]));
        // Rigid on the face (no hang), and the bangs do not hang either.
        let parts: &[&str] = if body { &["face", "eye_L", "hair_front"] } else { &["face", "eye_L"] };
        for id in parts {
            for (r, q) in part_points(&rig, &rest, id).iter().zip(part_points(&rig, &roll, id)) {
                let want = rolled(*r, chin, body, chin, 0.0);
                assert!(
                    (q[0] - want[0]).abs() < 0.05 && (q[1] - want[1]).abs() < 0.05,
                    "{id}: {r:?} -> {q:?}, want {want:?}"
                );
            }
        }
        if !body {
            continue;
        }
        // The back hair gives back 0.35 of the roll at its tips (y 420),
        // about the chin; a side lock 0.45 below its hang band, about (its
        // crop's centre, its root).
        let hh = report.measurements["hh"];
        let root = report.measurements["root_y_L"];
        let check = |id: &str, hang: [f32; 2], g: &dyn Fn(f32) -> f32| {
            let mut n = 0;
            for (r, q) in part_points(&rig, &rest, id).iter().zip(part_points(&rig, &roll, id)) {
                let want = rolled(*r, chin, true, hang, g(r[1]));
                // The hang morph's keys sit at AngleZ 0 and ±30, so at 30 it is exact.
                assert!(
                    (q[0] - want[0]).abs() < 0.05 && (q[1] - want[1]).abs() < 0.05,
                    "{id}: {r:?} -> {q:?}, want {want:?}"
                );
                n += 1;
            }
            assert!(n > 4);
        };
        check("hair_back", chin, &|y| 0.35 * geom::smoothstep(chin[1], 420.0, y));
        check("hair_side_L", [297.5, root], &|y| 0.45 * geom::smoothstep(root, root + 0.2 * hh, y));
    }
}

#[test]
fn a_turn_moves_each_part_by_its_family_field_as_the_engine_evaluates_it() {
    // The turn warps' lattices lie on their families' grids, so the engine
    // moves every vertex by exactly `Turn::field` (which the frame pin
    // inverts), plus the upper body's rigid follow, the same for all.
    let set = full_set();
    let Rigged { model, .. } = rigged(&set);
    let rig = Rig::new(model).unwrap();
    let mut dropped = Vec::new();
    let layers = measure::Layers::collect(&set, &mut dropped).unwrap();
    let m = measure::Measure::new(&layers).unwrap();
    let turn = turn::Turn::new(&m);
    let rest = pose(&rig, &[]);
    let families = [
        ("face", turn::Family::Face),
        ("blush_L", turn::Family::Face),
        ("eye_L", turn::Family::Eye(Side::Left)),
        ("iris_R", turn::Family::Eye(Side::Right)),
        ("brow_R", turn::Family::Brow(Side::Right)),
        ("nose", turn::Family::Nose),
        ("mouth", turn::Family::Mouth),
        ("eyewear", turn::Family::Eyewear),
        ("hair_front", turn::Family::HairFront),
    ];
    // Between keys too, where the engine blends the keys (a chord of the
    // rotation), not the projection at that angle.
    let poses = [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (0.5, 0.0), (-0.25, 0.75)];
    for (a, b) in poses {
        let turned = pose(&rig, &[(param::ANGLE_X, 30.0 * a), (param::ANGLE_Y, 30.0 * b)]);
        let mut follow: Option<[f32; 2]> = None;
        for (id, fam) in families {
            for (r, q) in part_points(&rig, &rest, id).iter().zip(part_points(&rig, &turned, id)) {
                let f = turn.field(fam, *r, a, b);
                let u = [q[0] - r[0] - f[0], q[1] - r[1] - f[1]];
                let first = *follow.get_or_insert(u);
                assert!(
                    (u[0] - first[0]).abs() < 0.02 && (u[1] - first[1]).abs() < 0.02,
                    "{id} at ({a}, {b}): {r:?} -> {q:?}, field {f:?}, follow {u:?} vs {first:?}"
                );
            }
        }
    }
}

#[test]
fn the_body_moves_by_its_field_as_the_engine_evaluates_it_between_keys_too() {
    // Regression: `Torso::field` took the motion at the value itself (a
    // rotation's arc) where the engine blends `body_warp`'s keys (its
    // chord); the frame pin asks about `BodyAngleZ` ±5, between those keys,
    // which rests hair 0.3 px off silver's shoulders there.
    let set = full_set();
    let Rigged { model, .. } = rigged(&set);
    let rig = Rig::new(model).unwrap();
    let mut dropped = Vec::new();
    let layers = measure::Layers::collect(&set, &mut dropped).unwrap();
    let m = measure::Measure::new(&layers).unwrap();
    let turn = turn::Turn::new(&m);
    let torso = body::Torso::new(&m, &turn, [false, false]);
    let rest = pose(&rig, &[]);
    for values in [
        vec![(param::BODY_ANGLE_Z, 5.0)],
        vec![(param::BODY_ANGLE_Z, -7.5), (param::BODY_ANGLE_X, 2.5)],
        vec![(param::ANGLE_X, 15.0), (param::ANGLE_Y, -20.0), (param::BREATH, 0.5)],
        vec![(param::ANGLE_Z, 22.5), (param::BODY_ANGLE_Y, -6.0)],
    ] {
        let moved = pose(&rig, &values);
        let value = |id: &str| values.iter().find(|(p, _)| *p == id).map_or(0.0, |(_, v)| *v);
        for (r, q) in part_points(&rig, &rest, "body").iter().zip(part_points(&rig, &moved, "body")) {
            let f = torso.field(*r, true, value);
            let off = [q[0] - r[0] - f[0], q[1] - r[1] - f[1]];
            assert!(off[0].abs() < 0.02 && off[1].abs() < 0.02, "{values:?}: {r:?} -> {q:?}, field {f:?}");
        }
    }
}

#[test]
fn glasses_ride_the_head_over_the_eyes_and_ignore_the_eyes_own_motions() {
    let Rigged { model, report } = rigged(&full_set());
    let glasses = model.part("eyewear").expect("an eyewear part");
    assert_eq!(glasses.parent.as_deref(), Some("eyewear_turn"));
    assert!(glasses.morphs.is_empty() && glasses.clip.is_empty() && glasses.opacity == 1.0);
    // Clipping stays the eyes' own: no part clips to the glasses, and each
    // iris still clips to its eye white alone.
    assert!(model.parts.iter().all(|p| !p.clip.iter().any(|c| c == "eyewear")));
    assert_eq!(
        (model.part("iris_L").unwrap().clip.as_slice(), model.part("iris_R").unwrap().clip.as_slice()),
        (["eye_L".to_owned()].as_slice(), ["eye_R".to_owned()].as_slice())
    );
    // Drawn over the eyes, lashes and brows, under every hair layer.
    let at = |id: &str| model.parts.iter().position(|p| p.id == id).unwrap();
    for below in ["eye_L", "iris_R", "lash_L", "lash_lower_R", "brow_L", "brow_R", "nose", "mouth"] {
        assert!(at(below) < at("eyewear"), "{below}");
    }
    for above in ["hair_side_L", "hair_side_R", "hair_front"] {
        assert!(at("eyewear") < at(above), "{above}");
    }
    assert!(!report.dropped.iter().any(|d| d.starts_with("eyewear")), "{:?}", report.dropped);
    // Blinks, the eye smile, the gaze, the brows and the mouth leave the
    // glasses where they are.
    let rig = Rig::new(model).unwrap();
    let rest = pose(&rig, &[]);
    let faces: [&[(&str, f32)]; 4] = [
        &[(param::EYE_L_OPEN, 0.0), (param::EYE_R_OPEN, 0.0)],
        &[(param::EYE_L_OPEN, 0.0), (crate::profile::EYE_L_SMILE, 1.0), (crate::profile::EYE_R_SMILE, 1.0)],
        &[(param::EYE_BALL_X, 1.0), (param::EYE_BALL_Y, -1.0), (param::BROW_L_Y, 1.0), (param::BROW_R_ANGLE, -1.0)],
        &[(param::MOUTH_OPEN, 1.0), (param::MOUTH_FORM, 1.0), (param::CHEEK, 1.0)],
    ];
    for values in faces {
        let posed = pose(&rig, values);
        assert_eq!(part_points(&rig, &posed, "eyewear"), part_points(&rig, &rest, "eyewear"), "{values:?}");
    }
    // A turn and a nod carry them with the face, leading the eyes (they lie
    // in front of them, at the nose's bridge) by exactly the depth between
    // them (`turn`'s tests); a roll turns them with the head.
    let turned = pose(&rig, &[(param::ANGLE_X, 30.0)]);
    let dx = |id: &str| centroid(part_points(&rig, &turned, id))[0] - centroid(part_points(&rig, &rest, id))[0];
    assert!(dx("eyewear") > 0.5 * (dx("eye_L") + dx("eye_R")), "{} {} {}", dx("eyewear"), dx("eye_L"), dx("eye_R"));
    let rolled = pose(&rig, &[(param::ANGLE_Z, 30.0)]);
    let drift = |id: &str| {
        let (a, b) = (centroid(part_points(&rig, &rolled, id)), centroid(part_points(&rig, &rest, id)));
        [a[0] - b[0], a[1] - b[1]]
    };
    let (g, e) = (
        drift("eyewear"),
        [0.5 * (drift("eye_L")[0] + drift("eye_R")[0]), 0.5 * (drift("eye_L")[1] + drift("eye_R")[1])],
    );
    assert!((g[0] - e[0]).abs() < 2.0 && (g[1] - e[1]).abs() < 2.0, "{g:?} {e:?}");
}

#[test]
fn glasses_change_nothing_else_in_the_rig() {
    // The parts the glasses hide are rigged exactly as without them: the
    // same meshes, motions, masks and warps (only the atlas packs one more
    // sprite), so they stay right however the glasses move over them.
    let options = Options { check_folds: false, ..Options::default() };
    let with = rig_with(&full_set(), options.clone()).model;
    let mut set = LayerSet::new(W, H);
    for (role, img) in full_set().iter().filter(|(r, _)| *r != Role::Eyewear) {
        set.insert(role, img.clone()).unwrap();
    }
    let without = rig_with(&set, options).model;
    let others: Vec<&vts_model::Part> = with.parts.iter().filter(|p| p.id != "eyewear").collect();
    assert_eq!(others.len(), without.parts.len());
    for (a, b) in others.iter().zip(&without.parts) {
        assert_eq!(
            (&a.id, &a.parent, &a.mesh.positions, &a.mesh.indices, &a.morphs, &a.clip, a.opacity),
            (&b.id, &b.parent, &b.mesh.positions, &b.mesh.indices, &b.morphs, &b.clip, b.opacity)
        );
    }
    let deformers: Vec<&Deformer> = with.deformers.iter().filter(|d| d.id() != "eyewear_turn").collect();
    assert_eq!(deformers, without.deformers.iter().collect::<Vec<_>>());
    assert_eq!(
        (&with.parameters, &with.physics, &with.expressions),
        (&without.parameters, &without.physics, &without.expressions)
    );
}

#[test]
fn the_iris_follows_the_gaze_inside_its_eye_white() {
    let Rigged { model, report } = rigged(&full_set());
    assert_eq!(model.part("iris_L").unwrap().clip, ["eye_L"]);
    assert!(model.part("eye_L").unwrap().morphs.iter().all(|m| m.keys.iter().all(|k| k.opacity.is_none())));
    let rig = Rig::new(model).unwrap();
    let rest = pose(&rig, &[]);
    let look = pose(&rig, &[(param::EYE_BALL_X, 1.0), (param::EYE_BALL_Y, 1.0)]);
    let a = centroid(part_points(&rig, &rest, "iris_L"));
    let b = centroid(part_points(&rig, &look, "iris_L"));
    let iris_w = report.measurements["iris_L_w"];
    assert!((b[0] - a[0] - 0.2 * iris_w).abs() < 0.05, "{a:?} -> {b:?}");
    assert!((b[1] - a[1] + 0.1 * iris_w).abs() < 0.05, "{a:?} -> {b:?}");
}

#[test]
fn brows_rise_and_clip_to_the_face_only_when_inside_it() {
    let Rigged { model, report } = rigged(&full_set());
    assert_eq!(model.part("brow_L").unwrap().clip, ["face"]);
    let rig = Rig::new(model).unwrap();
    let rest = pose(&rig, &[]);
    let up = pose(&rig, &[(param::BROW_L_Y, 1.0)]);
    let dy = centroid(part_points(&rig, &up, "brow_L"))[1] - centroid(part_points(&rig, &rest, "brow_L"))[1];
    assert!((dy + 0.15 * report.measurements["hh"]).abs() < 0.05, "{dy}");

    let mut set = full_set();
    set.insert(Role::Brow(Side::Left), layer(|i| rect(i, 225, 158, 330, 164, [70, 50, 40, 255]))).unwrap();
    let Rigged { model, .. } = rigged(&set);
    assert!(model.part("brow_L").unwrap().clip.is_empty(), "a brow reaching past the face is not clipped to it");
    // A translucent brow (drawn through the bangs) has no pixel at alpha
    // 128, so its own faint pixels decide.
    set.insert(Role::Brow(Side::Left), layer(|i| rect(i, 225, 158, 330, 164, [70, 50, 40, 100]))).unwrap();
    let Rigged { model, .. } = rigged(&set);
    assert!(model.part("brow_L").unwrap().clip.is_empty(), "a faint brow past the face is not clipped to it");
    set.insert(Role::Brow(Side::Left), layer(|i| rect(i, 225, 158, 265, 164, [70, 50, 40, 100]))).unwrap();
    let Rigged { model, .. } = rigged(&set);
    assert_eq!(model.part("brow_L").unwrap().clip, ["face"], "a faint brow inside the face is");
}

#[test]
fn the_mouth_opens_in_two_islands_over_its_interior() {
    let Rigged { model, report } = rigged(&full_set());
    let rig = Rig::new(model).unwrap();
    let mouth = rig.part_index("mouth").unwrap();
    let inner = rig.part_index("mouth_inner").unwrap();
    let rest = rig.evaluate(&rig.params());
    assert_eq!(rest.opacities()[inner], 0.0, "hidden while shut");
    let open = pose(&rig, &[(param::MOUTH_OPEN, 1.0)]);
    assert_eq!(open.opacities()[inner], 1.0);
    let half = pose(&rig, &[(param::MOUTH_OPEN, 0.5)]);
    assert_eq!(half.opacities()[inner], 1.0, "a half-open mouth is not see-through");
    // The mouth is 30 px wide, short of 0.3 hh: it widens by 0.1 plus 0.3
    // of its shortfall, and H = 0.6 * 30 * (1 + widen), within 0.08..0.12
    // hh; a flat blob parts along its middle row, y 274, and the opening
    // tapers to the corners as sqrt(1 - u²).
    let hh = report.measurements["hh"];
    let widen = 0.1 + 0.3 * (1.0 - 30.0 / (0.3 * hh)).clamp(0.0, 1.0);
    let h = (0.6f32 * 30.0 * (1.0 + widen)).max(0.08 * hh).min(0.12 * hh);
    let (lip, cx) = (274.0, 200.0);
    let taper = |x: f32| (1.0 - ((x - cx) / 15.0).powi(2)).max(0.0).sqrt();
    let (r, o) = (rest.part(mouth).positions, open.part(mouth).positions);
    let (mut up, mut down) = (0, 0);
    for (a, b) in r.iter().zip(o) {
        let dy = b[1] - a[1];
        if a[1] < lip || (a[1] == lip && dy < 0.0) {
            assert!((dy + 0.15 * h * taper(a[0])).abs() < 0.02, "upper island {a:?} -> {b:?}");
            up += 1;
        } else {
            assert!((dy - 0.85 * h * taper(a[0])).abs() < 0.02, "lower island {a:?} -> {b:?}");
            down += 1;
        }
        assert!((b[0] - a[0] - widen * (a[0] - cx)).abs() < 0.02, "widening {a:?} -> {b:?}");
    }
    assert!(up > 0 && down > 0);
    assert!(r.iter().any(|p| p[1] == lip), "a row on the parting line");
    // The interior fills the gap between the islands.
    let inner_open = open.part(inner).positions;
    let top = inner_open.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
    let bottom = inner_open.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
    assert!((top - (lip - 0.15 * h)).abs() < 0.05 && (bottom - (lip + 0.85 * h)).abs() < 0.05, "{top}..{bottom}");
    // A smile lifts the corners.
    let smile = pose(&rig, &[(param::MOUTH_FORM, 1.0)]);
    let corner = r.iter().position(|p| p[0] == r.iter().map(|q| q[0]).fold(f32::INFINITY, f32::min)).unwrap();
    assert!(smile.part(mouth).positions[corner][1] < r[corner][1]);
}

#[test]
fn a_curved_mouth_parts_along_its_line_and_the_interior_fills_the_lens() {
    // A smile: a dark curve sagging 8 px in the middle over a light lower lip.
    let mut set = full_set();
    let smile = layer(|i| {
        rect(i, 180, 268, 220, 284, [230, 170, 170, 255]);
        for x in 180..220u32 {
            let u = (x as f32 + 0.5 - 200.0) / 20.0;
            let yc = (270.0 + 8.0 * (1.0 - u * u)).round() as u32;
            rect(i, x, yc - 1, x + 1, yc + 2, [90, 30, 40, 255]);
        }
    });
    set.insert(Role::Mouth, smile).unwrap();
    let Rigged { model, report } = rigged(&set);
    let (mid, corners) = (report.measurements["lip_y_mid"], report.measurements["lip_y_corners"]);
    assert!((mid - 278.5).abs() < 1.0 && mid - corners > 5.0, "lip line {mid} / {corners}");

    let rig = Rig::new(model).unwrap();
    let (mouth, inner) = (rig.part_index("mouth").unwrap(), rig.part_index("mouth_inner").unwrap());
    let open = pose(&rig, &[(param::MOUTH_OPEN, 1.0)]);
    let (lips, lens) = (open.part(mouth).positions, open.part(inner).positions);
    let cols = lens.len() / 3;
    let (top, bottom) = (&lens[..cols], &lens[2 * cols..]);
    // Every edge point of the lens is a point of a lip: no gap, no overlap.
    for p in top.iter().chain(bottom) {
        let d = lips.iter().map(|q| (q[0] - p[0]).hypot(q[1] - p[1])).fold(f32::INFINITY, f32::min);
        assert!(d < 0.05, "lens point {p:?} is {d} px from the lips");
    }
    // The corners stay shut, the middle opens most.
    assert!((bottom[0][1] - top[0][1]).abs() < 0.5 && (bottom[cols - 1][1] - top[cols - 1][1]).abs() < 0.5);
    let gap = |c: usize| bottom[c][1] - top[c][1];
    assert!(gap(cols / 2) > 5.0 && gap(cols / 2) > gap(1), "{:?}", (0..cols).map(gap).collect::<Vec<_>>());
}

#[test]
fn a_stray_speck_beside_the_mouth_leaves_its_lips_their_columns() {
    // A faint speck 85 px right of the lips widened the mouth's crop, and
    // its columns spread over the crop left the lips three of them. The
    // columns lie over the lips; one more reaches the speck.
    let mut set = full_set();
    set.insert(
        Role::Mouth,
        layer(|i| {
            rect(i, 185, 270, 215, 278, [150, 50, 60, 255]);
            rect(i, 298, 273, 301, 276, [150, 50, 60, 20]);
        }),
    )
    .unwrap();
    let Rigged { model, report } = rigged(&set);
    assert!(report.folds.is_empty(), "{:?}", report.folds);
    let mouth = model.part("mouth").unwrap();
    let mut xs: Vec<f32> = mouth.mesh.positions.iter().map(|p| p[0]).filter(|x| (185.0..=215.0).contains(x)).collect();
    xs.sort_by(f32::total_cmp);
    xs.dedup();
    assert!(xs.len() >= 9, "columns over the lips: {xs:?}");
    // And the mouth still opens.
    let rig = Rig::new(model).unwrap();
    let (rest, open) = (pose(&rig, &[]), pose(&rig, &[(param::MOUTH_OPEN, 1.0)]));
    let (r, o) = (part_points(&rig, &rest, "mouth"), part_points(&rig, &open, "mouth"));
    assert!(r.iter().zip(o).any(|(a, b)| b[1] - a[1] > 5.0), "the lower lip drops");
}

#[test]
fn a_dot_mouth_opens_its_interior_no_wider_than_its_lips() {
    // A 3 px mouth opens at least 0.08 hh (it would open 0.6 * 3 = 1.8 px
    // by its width); the interior's opening must still be the lips' own.
    let mut set = full_set();
    set.insert(Role::Mouth, layer(|i| rect(i, 199, 272, 202, 276, [150, 50, 60, 255]))).unwrap();
    let Rigged { model, .. } = rigged(&set);
    let rig = Rig::new(model).unwrap();
    let (mouth, inner) = (rig.part_index("mouth").unwrap(), rig.part_index("mouth_inner").unwrap());
    let open = pose(&rig, &[(param::MOUTH_OPEN, 1.0)]);
    let (lips, lens) = (open.part(mouth).positions, open.part(inner).positions);
    let cols = lens.len() / 3;
    for p in lens[..cols].iter().chain(&lens[2 * cols..]) {
        let d = lips.iter().map(|q| (q[0] - p[0]).hypot(q[1] - p[1])).fold(f32::INFINITY, f32::min);
        assert!(d < 0.01, "lens point {p:?} is {d} px from the lips");
    }
}

#[test]
fn a_small_mouth_still_reads_open_and_takes_vowel_widths() {
    // Regression: the sample's 17 px ring opened 10 px. A mouth well short
    // of 0.3 hh opens at least 0.08 hh and widens more; ParamMouthWidth
    // narrows it for "u" and widens it for "i", interior and lips together.
    let mut set = full_set();
    set.insert(Role::Mouth, layer(|i| rect(i, 194, 270, 206, 278, [150, 50, 60, 255]))).unwrap();
    let Rigged { model, report } = rigged(&set);
    let hh = report.measurements["hh"];
    let rig = Rig::new(model).unwrap();
    let span = |f: &Frame, id: &str, k: usize| {
        let p = part_points(&rig, f, id);
        let lo = p.iter().map(|q| q[k]).fold(f32::INFINITY, f32::min);
        let hi = p.iter().map(|q| q[k]).fold(f32::NEG_INFINITY, f32::max);
        hi - lo
    };
    let open = pose(&rig, &[(param::MOUTH_OPEN, 1.0)]);
    assert!(span(&open, "mouth_inner", 1) > 0.079 * hh, "opens {} px", span(&open, "mouth_inner", 1));
    let rest_w = span(&pose(&rig, &[]), "mouth", 0);
    assert!(span(&open, "mouth", 0) > 1.2 * rest_w, "a small mouth widens as it opens");
    let w = crate::profile::MOUTH_WIDTH;
    let narrow = pose(&rig, &[(param::MOUTH_OPEN, 0.4), (w, -1.0)]);
    let wide = pose(&rig, &[(param::MOUTH_OPEN, 0.4), (w, 1.0)]);
    assert!(span(&narrow, "mouth", 0) < span(&wide, "mouth", 0) * 0.65);
    assert!((span(&narrow, "mouth", 0) - span(&narrow, "mouth_inner", 0)).abs() < 1.0);
}

#[test]
fn a_set_without_a_blush_gets_one_painted_and_hidden_at_rest() {
    // Regression: See-through gives no blush layer, so its models had no
    // ParamCheek, a smile and a laugh without their flush, and no "shy".
    let mut set = LayerSet::new(W, H);
    let full = full_set();
    for (role, img) in full.iter().filter(|(role, _)| !matches!(role, Role::Blush(_))) {
        set.insert(role, img.clone()).unwrap();
    }
    let Rigged { model, report } = rigged(&set);
    assert_eq!(report.added.len(), 1, "{:?}", report.added);
    assert!(report.added[0].starts_with("blush_L, blush_R: the layer set has no blush"), "{:?}", report.added);
    assert!(!report.dropped.iter().any(|d| d.contains("blush") || d.contains("Cheek")), "{:?}", report.dropped);
    let shy = model.expressions.iter().find(|e| e.id == "shy").expect("shy");
    assert!(shy.params.iter().any(|p| p.param == param::CHEEK));
    let smile = model.expressions.iter().find(|e| e.id == "smile").unwrap();
    assert!(smile.params.iter().any(|p| p.param == param::CHEEK), "a smile flushes again");
    // Under the eyes (y 180..200), on the face, clear of the mouth (y 270).
    for (id, eye_cx) in [("blush_L", 245.0), ("blush_R", 155.0)] {
        let part = model.part(id).unwrap_or_else(|| panic!("no {id}"));
        let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
        for p in &part.mesh.positions {
            for i in 0..2 {
                lo[i] = lo[i].min(p[i]);
                hi[i] = hi[i].max(p[i]);
            }
        }
        assert!(lo[1] >= 195.0 && hi[1] <= 240.0, "{id} spans y {}..{}", lo[1], hi[1]);
        let cx = (lo[0] + hi[0]) / 2.0;
        assert!((cx - eye_cx).abs() <= 8.0, "{id} is centred at x {cx}, its eye at {eye_cx}");
    }
    // Hidden at rest, so the model looks as the picture does; shown by Cheek.
    let rig = Rig::new(model).unwrap();
    for id in ["blush_L", "blush_R"] {
        let blush = rig.part_index(id).unwrap();
        assert_eq!(rig.evaluate(&rig.params()).opacities()[blush], 0.0);
        assert_eq!(pose(&rig, &[(param::CHEEK, 1.0)]).opacities()[blush], 1.0);
    }
    // A set that has a blush keeps its own.
    assert!(rigged(&full).report.added.is_empty());
}

#[test]
fn blush_fades_with_cheek_and_hair_sways_from_its_root() {
    let Rigged { model, report } = rigged(&full_set());
    let rig = Rig::new(model).unwrap();
    let blush = rig.part_index("blush_L").unwrap();
    assert!((rig.evaluate(&rig.params()).opacities()[blush] - 0.4).abs() < 1e-6);
    assert_eq!(pose(&rig, &[(param::CHEEK, 1.0)]).opacities()[blush], 1.0);
    let rest = pose(&rig, &[]);
    let sway = pose(&rig, &[(param::HAIR_FRONT, 1.0)]);
    let (r, s) = (part_points(&rig, &rest, "hair_front"), part_points(&rig, &sway, "hair_front"));
    let hh = report.measurements["hh"];
    // Bangs without long locks: they sway whole, from their top to their
    // tips, `SWAY_BANGS` hh at full sway.
    for (a, b) in r.iter().zip(s) {
        let share = ((a[1] - 60.0) / 80.0).clamp(0.0, 1.0).powf(1.4);
        assert!((b[0] - a[0] - crate::profile::SWAY_BANGS * hh * share).abs() < 0.05, "{a:?} -> {b:?}");
    }
}

#[test]
fn locks_split_from_the_bangs_swing_on_their_own_chains() {
    // Regression: hair_front was one piece, so its side locks could only
    // sway with the bangs. Bangs over the face with a lock on each side
    // falling to y 420: each lock answers its own two parameters, its tip
    // the lower link's too, and the bangs' sway leaves the locks.
    let full = full_set();
    let mut set = LayerSet::new(W, H);
    for (role, img) in full.iter().filter(|(r, _)| !matches!(r, Role::HairSide(_))) {
        set.insert(role, img.clone()).unwrap();
    }
    let bangs = layer(|i| {
        rect(i, 120, 60, 280, 200, [70, 50, 40, 255]);
        rect(i, 90, 60, 120, 420, [70, 50, 40, 255]);
        rect(i, 280, 60, 310, 420, [70, 50, 40, 255]);
    });
    set.insert(Role::HairFront, bangs).unwrap();
    let Rigged { model, report } = rigged(&set);
    assert!(report.folds.is_empty(), "{:?}", report.folds);
    use crate::profile::{HAIR_SIDE_L, HAIR_SIDE_L2, HAIR_SIDE_R, SWAY_LOCK, SWAY_LOCK_TIP};
    for id in [HAIR_SIDE_L, HAIR_SIDE_L2, HAIR_SIDE_R] {
        assert!(model.parameter(id).is_some(), "{id} is declared");
    }
    let chains: Vec<(&str, Vec<&str>)> = model
        .physics
        .iter()
        .map(|r| (r.output.param.as_str(), r.inputs.iter().map(|i| i.param.as_str()).collect()))
        .collect();
    assert!(chains.iter().any(|(out, ins)| *out == HAIR_SIDE_L2 && ins.contains(&HAIR_SIDE_L)), "{chains:?}");
    let rig = Rig::new(model).unwrap();
    let hh = report.measurements["hh"];
    let rest = pose(&rig, &[]);
    let points = |f: &Frame| part_points(&rig, f, "hair_front").to_vec();
    let base = points(&rest);
    let tip = (0..base.len()).find(|&i| base[i] == [295.0, 420.0] || (base[i][0] > 285.0 && base[i][1] >= 419.0));
    let tip = tip.expect("a vertex at the left lock's tip");
    let swung = points(&pose(&rig, &[(HAIR_SIDE_L, 1.0)]));
    assert!((swung[tip][0] - base[tip][0] - SWAY_LOCK * hh).abs() < 0.5, "{:?}", swung[tip]);
    let whipped = points(&pose(&rig, &[(HAIR_SIDE_L, 1.0), (HAIR_SIDE_L2, 1.0)]));
    assert!((whipped[tip][0] - base[tip][0] - (SWAY_LOCK + SWAY_LOCK_TIP) * hh).abs() < 0.5);
    // The bangs' sway moves the bangs' tips, not the lock's.
    let bangs = points(&pose(&rig, &[(param::HAIR_FRONT, 1.0)]));
    assert!((bangs[tip][0] - base[tip][0]).abs() < 0.01);
    let mid = (0..base.len())
        .filter(|&i| base[i][1] <= 201.0 && (base[i][0] - 200.0).abs() < 30.0)
        .max_by(|&a, &b| base[a][1].total_cmp(&base[b][1]))
        .unwrap();
    assert!(bangs[mid][0] - base[mid][0] > 0.5 * crate::profile::SWAY_BANGS * hh, "{:?}", base[mid]);
    // The other lock stays.
    let other = (0..base.len()).find(|&i| base[i][0] < 110.0 && base[i][1] >= 419.0).unwrap();
    assert!((swung[other][0] - base[other][0]).abs() < 0.01);
}

/// The smallest share of its rest area any triangle of `part` keeps at a
/// pose (negative: flipped).
fn worst_ratio(rig: &Rig, part: &str, values: &[(&str, f32)]) -> f32 {
    let i = rig.part_index(part).unwrap();
    let rest = rig.mesh(i).positions.clone();
    let (frame, base) = (pose(rig, values), pose(rig, &[]));
    let (p, r) = (frame.part(i).positions, base.part(i).positions);
    assert_eq!(rest.len(), r.len());
    let (tris, _) = rig.mesh(i).indices.as_chunks::<3>();
    tris.iter()
        .map(|t| t.map(usize::from))
        .filter_map(|[a, b, c]| {
            let rest = geom::doubled_area(r[a], r[b], r[c]);
            (rest.abs() >= 0.01).then(|| geom::doubled_area(p[a], p[b], p[c]) / rest)
        })
        .fold(f32::INFINITY, f32::min)
}

#[test]
fn a_lock_swinging_against_the_bangs_folds_no_strand_beside_it() {
    // Regression: the lock's band was a fixed 0.35 hh, too narrow for its
    // two links' swing, so a strand beside a short lock flipped (to -0.31
    // of its area) when the lock swung one way and the bangs the other.
    // Bangs, a short lock (x 250..275, to y 270) and an 8 px strand 10 px
    // right of it.
    let full = full_set();
    let mut set = LayerSet::new(W, H);
    for (role, img) in full.iter().filter(|(r, _)| !matches!(r, Role::HairSide(_))) {
        set.insert(role, img.clone()).unwrap();
    }
    let bangs = layer(|i| {
        rect(i, 110, 60, 290, 150, [70, 50, 40, 255]);
        rect(i, 250, 60, 275, 270, [70, 50, 40, 255]);
        rect(i, 285, 60, 293, 230, [70, 50, 40, 255]);
    });
    set.insert(Role::HairFront, bangs).unwrap();
    let Rigged { model, report } = rigged(&set);
    assert!(model.parameter(crate::profile::HAIR_SIDE_L).is_some(), "the short lock is split");
    assert!(report.folds.is_empty(), "{:?}", report.folds);
    use crate::profile::{HAIR_SIDE_L, HAIR_SIDE_L2};
    let rig = Rig::new(model).unwrap();
    for v in [-1.0, 1.0] {
        for z in [-30.0, 0.0, 30.0] {
            let values = [(HAIR_SIDE_L, v), (HAIR_SIDE_L2, v), (param::HAIR_FRONT, -v), (param::ANGLE_Z, z)];
            let ratio = worst_ratio(&rig, "hair_front", &values);
            assert!(ratio >= 0.1, "{values:?}: a triangle keeps {ratio} of its area");
        }
    }
}

#[test]
fn physics_drives_the_hair_from_the_head() {
    let Rigged { model, .. } = rigged(&full_set());
    let rigs: Vec<(&str, &str)> = model.physics.iter().map(|r| (r.id.as_str(), r.output.param.as_str())).collect();
    assert_eq!(
        rigs,
        [("hair_front", param::HAIR_FRONT), ("hair_side", param::HAIR_SIDE), ("hair_back", param::HAIR_BACK)]
    );
    let mut puppet = Puppet::new(model, 7).unwrap();
    puppet.set_idle_enabled(false);
    puppet.update(1.0 / 60.0);
    puppet.set_param(param::ANGLE_X, 30.0);
    // Every hair spring lags the turn: the head turns toward the viewer's
    // right, the tips first swing left (negative), then settle back.
    let springs = [param::HAIR_FRONT, param::HAIR_SIDE, param::HAIR_BACK];
    let mut low = [0.0f32; 3];
    for _ in 0..30 {
        puppet.update(1.0 / 60.0);
        for (l, id) in low.iter_mut().zip(springs) {
            *l = l.min(puppet.params().get_id(id).unwrap());
        }
    }
    for (l, id) in low.iter().zip(springs) {
        assert!(*l < -0.05, "{id} swings against the turn: {l}");
    }
    for _ in 0..600 {
        puppet.update(1.0 / 60.0);
    }
    for id in springs {
        assert!(puppet.params().get_id(id).unwrap().abs() < 0.02, "{id} settles once the head holds");
    }
}

#[test]
fn side_locks_sway_from_their_root_and_hang_from_the_face_without_bangs() {
    let Rigged { model, report } = rigged(&full_set());
    let (hh, root) = (report.measurements["hh"], report.measurements["root_y_L"]);
    let rig = Rig::new(model).unwrap();
    let (rest, sway) = (pose(&rig, &[]), pose(&rig, &[(param::HAIR_SIDE, 1.0)]));
    for (a, b) in part_points(&rig, &rest, "hair_side_L").iter().zip(part_points(&rig, &sway, "hair_side_L")) {
        let share = ((a[1] - root) / (380.0 - root)).clamp(0.0, 1.0).powf(1.4);
        assert!((b[0] - a[0] - 0.24 * hh * share).abs() < 0.05, "{a:?} -> {b:?}");
    }
    let mut set = LayerSet::new(W, H);
    for (role, img) in full_set().iter().filter(|(r, _)| *r != Role::HairFront) {
        set.insert(role, img.clone()).unwrap();
    }
    let Rigged { model, .. } = rigged(&set);
    assert_eq!(model.part("hair_side_L").unwrap().parent.as_deref(), Some("face_turn"));
}

#[test]
fn arms_ride_the_body_warp() {
    let mut set = full_set();
    set.insert(Role::Arm(Side::Left), layer(|i| rect(i, 300, 380, 360, H, SKIN))).unwrap();
    let Rigged { model, .. } = rigged(&set);
    assert_eq!(model.part("arm_L").unwrap().parent.as_deref(), Some("body_warp"));
    let rig = Rig::new(model).unwrap();
    let (rest, slid) = (pose(&rig, &[]), pose(&rig, &[(param::BODY_ANGLE_X, 10.0)]));
    let dx = centroid(part_points(&rig, &slid, "arm_L"))[0] - centroid(part_points(&rig, &rest, "arm_L"))[0];
    assert!(dx > 1.0, "{dx}");
}

/// The extremes vertex `i` can reach through `morphs`: per axis, the sum of
/// each morph's least and greatest key offset. Blended offsets are convex
/// combinations of keys and morphs add, so no parameter combination goes
/// past them, and some combination of keys reaches each.
fn extremes(morphs: &[Morph], i: usize) -> ([f32; 2], [f32; 2]) {
    let (mut lo, mut hi) = ([0.0f32; 2], [0.0f32; 2]);
    for m in morphs {
        for k in 0..2 {
            let values = m.keys.iter().map(|key| key.offsets.get(i).map_or(0.0, |o| o[k]));
            lo[k] += values.clone().fold(f32::INFINITY, f32::min);
            hi[k] += values.fold(f32::NEG_INFINITY, f32::max);
        }
    }
    (lo, hi)
}

#[test]
fn every_child_point_lies_inside_its_warp_at_every_key() {
    let mut set = full_set();
    // Cut the back hair at the canvas bottom, so the frame pin's morphs count too.
    set.insert(Role::HairBack, layer(|i| rect(i, 80, 70, 320, H, [60, 40, 30, 255]))).unwrap();
    for set in [set, minimal_set()] {
        let Rigged { model, .. } = rigged(&set);
        for part in &model.parts {
            let Some(Deformer::Warp(w)) = part.parent.as_deref().and_then(|id| model.deformer(id)) else {
                continue;
            };
            let r = w.rect;
            for (i, p) in part.mesh.positions.iter().enumerate() {
                let (lo, hi) = extremes(&part.morphs, i);
                for q in [[p[0] + lo[0], p[1] + lo[1]], [p[0] + hi[0], p[1] + hi[1]]] {
                    let inside = q[0] >= r.x && q[0] <= r.x + r.width && q[1] >= r.y && q[1] <= r.y + r.height;
                    assert!(inside, "{} vertex {i} can reach {q:?}, outside {} {r:?}", part.id, w.id);
                }
            }
        }
    }
}

#[test]
fn the_body_warp_top_rows_move_with_the_upper_body() {
    // On the axis at or above the shoulders (w = 1) the body's field is the
    // neck's motion, which upper_body (the head) takes rigidly: the neck and
    // the chin move together. Off the axis the twist turns the torso on its
    // cylinder, so the rows are not rigid there.
    let Rigged { model, report } = rigged(&full_set());
    let Some(Deformer::Warp(body)) = model.deformer("body_warp") else { panic!("no body_warp") };
    let Some(Deformer::Rotation(upper)) = model.deformer("upper_body") else { panic!("no upper_body") };
    let (shoulder, axis_x) = (report.measurements["shoulder_y"], report.measurements["axis_x"]);
    let cols = usize::from(body.cols) + 1;
    let top: Vec<usize> = (0..body.point_count())
        .filter(|&i| {
            let p = body.rest_point((i % cols) as u16, (i / cols) as u16);
            p[1] <= shoulder && (p[0] - axis_x).abs() < 1e-3
        })
        .collect();
    assert!(top.len() >= 2, "the lattice has a column on the axis");
    // One morph per motion, then the neck's follow of the head.
    assert_eq!(body.morphs.len(), BODY_MOTIONS.len() + 1);
    assert_eq!(upper.morphs.len(), BODY_MOTIONS.len());
    for (bm, um) in body.morphs.iter().zip(&upper.morphs) {
        assert_eq!(bm.axes, um.axes);
        let share = if bm.axes[0].param == param::BREATH { BREATH_HEAD_SHARE } else { 1.0 };
        for (bk, uk) in bm.keys.iter().zip(&um.keys) {
            for &i in &top {
                let p = body.rest_point((i % cols) as u16, (i / cols) as u16);
                let affine = vts_engine::Affine::about(upper.pivot, uk.angle, uk.offset, uk.scale);
                let q = affine.apply(p);
                let head = [q[0] - p[0], q[1] - p[1]];
                let warp = bk.offsets.get(i).copied().unwrap_or([0.0, 0.0]);
                for k in 0..2 {
                    assert!((head[k] - warp[k] * share).abs() < 0.02, "{}: {head:?} vs {warp:?}", bm.axes[0].param);
                }
            }
        }
    }
}

#[test]
fn the_body_twists_leans_and_breathes_visibly_and_its_cut_bottom_stays() {
    // Regression: the body barely moved (a 0.10 hh slide at BodyAngleX 10,
    // 6 px of breath). Now the chest turns on a cylinder, the lean rolls it
    // about the canvas bottom, and the cut bottom stays on the frame.
    let Rigged { model, report } = rigged(&full_set());
    let rig = Rig::new(model).unwrap();
    let hh = report.measurements["hh"];
    let rest = pose(&rig, &[]);
    let body = |f: &Frame| part_points(&rig, f, "body").to_vec();
    let base = body(&rest);
    let top = base.iter().enumerate().min_by(|a, b| a.1[1].total_cmp(&b.1[1])).unwrap().0;
    for (id, v, least) in
        [(param::BODY_ANGLE_X, 10.0, 0.1), (param::BODY_ANGLE_Z, -10.0, 0.1), (param::BODY_ANGLE_Y, -10.0, 0.07)]
    {
        let moved = body(&pose(&rig, &[(id, v)]));
        let d = [moved[top][0] - base[top][0], moved[top][1] - base[top][1]];
        assert!(d[0].hypot(d[1]) > least * hh, "{id} {v}: the neck moved {d:?}");
        for (r, q) in base.iter().zip(&moved) {
            if r[1] >= H as f32 - 0.01 {
                assert!((q[1] - r[1]).abs() < 0.01 && (q[0] - r[0]).abs() < 0.01, "{id}: cut bottom {r:?} -> {q:?}");
            }
        }
    }
    // The twist turns the chest more than the shoulders' ends move.
    let twisted = body(&pose(&rig, &[(param::BODY_ANGLE_X, 10.0)]));
    let dx = |i: usize| twisted[i][0] - base[i][0];
    let row: Vec<usize> = (0..base.len()).filter(|&i| (base[i][1] - base[top][1]).abs() < 1.0).collect();
    let middle = row.iter().copied().min_by(|&a, &b| (base[a][0] - 200.0).abs().total_cmp(&(base[b][0] - 200.0).abs()));
    assert!(dx(middle.unwrap()) > 0.0);
    let breath = body(&pose(&rig, &[(param::BREATH, 1.0)]));
    assert!(base[top][1] - breath[top][1] > 0.025 * hh, "the breath lifts the neck");
}

#[test]
fn a_body_cut_by_a_side_of_the_frame_stays_on_it() {
    // Regression (rig.md 6 had it deferred): silver's hand and lantern, cut
    // by the right edge, moved in from it on a lean or a twist.
    let mut set = full_set();
    set.insert(
        Role::Body,
        layer(|i| {
            rect(i, 175, 290, 225, 370, SKIN);
            rect(i, 40, 360, W, H, [40, 40, 60, 255]);
        }),
    )
    .unwrap();
    let Rigged { model, .. } = rigged(&set);
    let rig = Rig::new(model).unwrap();
    let rest = pose(&rig, &[]);
    let edge: Vec<usize> = (0..part_points(&rig, &rest, "body").len())
        .filter(|&i| part_points(&rig, &rest, "body")[i][0] >= W as f32 - 0.01)
        .collect();
    assert!(!edge.is_empty());
    for values in [
        vec![(param::BODY_ANGLE_Z, 10.0)],
        vec![(param::BODY_ANGLE_Z, -10.0)],
        vec![(param::BODY_ANGLE_X, -10.0), (param::ANGLE_X, -30.0)],
        vec![(param::BODY_ANGLE_X, 10.0), (param::BODY_ANGLE_Z, 10.0), (param::BREATH, 1.0)],
    ] {
        let moved = pose(&rig, &values);
        // Never in from the edge (out past it shows no gap and is free).
        for &i in &edge {
            let (r, q) = (part_points(&rig, &rest, "body")[i], part_points(&rig, &moved, "body")[i]);
            assert!(q[0] - r[0] > -0.02, "{values:?}: {r:?} -> {q:?}");
        }
    }
}

#[test]
fn a_small_head_on_a_big_canvas_keeps_its_neck_on_a_body_cut_by_a_side() {
    // Regression: the body's lattice cell (twice the canvas over 160 cells,
    // 30 px here) was wider than its side hold's band (0.5 hh, 26 px), which
    // turned the hold's step over: the whole torso froze against moves in
    // from the cut left edge while the head moved on, 39 px off the neck.
    let (w, h) = (2400u32, 2400u32);
    let mut set = LayerSet::new(w, h);
    let paint = |f: &dyn Fn(u32, u32) -> Option<[u8; 4]>| {
        RgbaImage::from_fn(w, h, |x, y| Rgba(f(x, y).unwrap_or([0, 0, 0, 0])))
    };
    let inside =
        |x0: u32, y0: u32, x1: u32, y1: u32| move |x: u32, y: u32| (x0..x1).contains(&x) && (y0..y1).contains(&y);
    set.insert(
        Role::Face,
        paint(&|x, y| {
            let (u, v) = ((x as f32 + 0.5 - 1200.0) / 40.0, (y as f32 + 0.5 - 1000.0) / 40.0);
            (u * u + v * v <= 1.0).then_some(SKIN)
        }),
    )
    .unwrap();
    for (role, x0) in [(Role::Eye(Side::Left), 1210), (Role::Eye(Side::Right), 1174)] {
        let r = inside(x0, 984, x0 + 16, 992);
        set.insert(role, paint(&|x, y| r(x, y).then_some([255; 4]))).unwrap();
    }
    let mouth = inside(1194, 1022, 1206, 1026);
    set.insert(Role::Mouth, paint(&|x, y| mouth(x, y).then_some([150, 50, 60, 255]))).unwrap();
    let (neck, torso) = (inside(1188, 1030, 1212, 1100), inside(0, 1100, 1500, h));
    set.insert(Role::Body, paint(&|x, y| (neck(x, y) || torso(x, y)).then_some(SKIN))).unwrap();
    let Rigged { model, report } = rigged(&set);
    let (axis_x, chin_y, hh) =
        (report.measurements["axis_x"], report.measurements["chin_y"], report.measurements["hh"]);
    assert!(0.5 * hh < 30.0, "the band must be narrower than a cell: hh {hh}");
    let rig = Rig::new(model).unwrap();
    let rest = pose(&rig, &[]);
    let near = |pts: &[[f32; 2]], at: [f32; 2]| {
        (0..pts.len()).min_by(|&a, &b| {
            let d = |p: [f32; 2]| (p[0] - at[0]).hypot(p[1] - at[1]);
            d(pts[a]).total_cmp(&d(pts[b]))
        })
    };
    let neck_v = near(part_points(&rig, &rest, "body"), [axis_x, 1100.0]).unwrap();
    let chin_v = near(part_points(&rig, &rest, "face"), [axis_x, chin_y]).unwrap();
    for values in [[(param::BODY_ANGLE_Z, 10.0)], [(param::BODY_ANGLE_X, 10.0)], [(param::BODY_ANGLE_Z, -10.0)]] {
        let moved = pose(&rig, &values);
        let dx = |id: &str, v: usize| part_points(&rig, &moved, id)[v][0] - part_points(&rig, &rest, id)[v][0];
        let (body, chin) = (dx("body", neck_v), dx("face", chin_v));
        assert!(chin.abs() > 10.0, "{values:?}: the head moves ({chin})");
        assert!((body - chin).abs() < 0.15 * chin.abs(), "{values:?}: the neck moved {body}, the chin {chin}");
    }
}

#[test]
fn shoulders_at_the_cut_bottom_fold_nothing() {
    // Regression: a shoulders' row measured in the body's last cell took the
    // whole motion up in that one lattice cell, and the body folded at a
    // corner of the parameter box. The body is wide only over its last
    // 6 px.
    let mut set = full_set();
    set.insert(
        Role::Body,
        layer(|i| {
            rect(i, 175, 290, 225, H, SKIN);
            rect(i, 40, H - 6, 360, H, [40, 40, 60, 255]);
        }),
    )
    .unwrap();
    let Rigged { model, report } = rigged(&set);
    assert_eq!(report.measurements["shoulder_y"], (H - 6) as f32);
    assert!(report.folds.is_empty(), "{:?}", report.folds);
    // The cut bottom still stays put, and the neck still moves.
    let rig = Rig::new(model).unwrap();
    let rest = pose(&rig, &[]);
    let moved = pose(&rig, &[(param::BODY_ANGLE_X, 10.0), (param::BODY_ANGLE_Z, 10.0)]);
    let (r, q) = (part_points(&rig, &rest, "body"), part_points(&rig, &moved, "body"));
    let top = (0..r.len()).min_by(|&a, &b| r[a][1].total_cmp(&r[b][1])).unwrap();
    assert!((q[top][0] - r[top][0]).abs() > 5.0, "{:?} -> {:?}", r[top], q[top]);
    for (a, b) in r.iter().zip(q) {
        if a[1] >= H as f32 - 0.01 {
            assert!((a[0] - b[0]).abs() < 0.01 && (a[1] - b[1]).abs() < 0.01, "{a:?} -> {b:?}");
        }
    }
}

/// The head, body, breath and sway parameters a frame-cut part answers.
const PIN_PARAMS: [&str; 10] = [
    param::ANGLE_X,
    param::ANGLE_Y,
    param::ANGLE_Z,
    param::BODY_ANGLE_X,
    param::BODY_ANGLE_Y,
    param::BODY_ANGLE_Z,
    param::BREATH,
    param::HAIR_BACK,
    param::HAIR_SIDE,
    param::HAIR_FRONT,
];

/// Poses that stress a frame pin: every pin parameter alone at its ends, the
/// rolls between their keys, and every pair of them at their ends.
fn pin_poses(rig: &Rig) -> Vec<Vec<(&'static str, f32)>> {
    let params = rig.params();
    let ids: Vec<&'static str> = PIN_PARAMS.iter().copied().filter(|id| params.index(id).is_some()).collect();
    let ends = |id: &str| {
        let info = params.info(params.index(id).unwrap());
        [info.min, info.max]
    };
    let mut out = Vec::new();
    for &a in &ids {
        out.extend(ends(a).map(|v| vec![(a, v)]));
    }
    for v in [-22.5, -15.0, -7.5, -3.0, 4.0, 11.25, 18.75, 26.25] {
        out.push(vec![(param::ANGLE_Z, v)]);
    }
    if params.index(param::BODY_ANGLE_Z).is_some() {
        out.extend([-7.5, -2.5, 2.5, 7.5].map(|v| vec![(param::BODY_ANGLE_Z, v)]));
    }
    for (n, &a) in ids.iter().enumerate() {
        for &b in &ids[n + 1..] {
            for va in ends(a) {
                for vb in ends(b) {
                    out.push(vec![(a, va), (b, vb)]);
                }
            }
        }
    }
    out
}

/// How far a part's edges stray from the frame at worst over some poses:
/// how far its vertices on the canvas bottom rise above it (`rise`) and its
/// vertices on the left or right edge move in from it (`inward`), each with
/// the pose where it was worst, and how many such vertices there are.
#[derive(Debug)]
struct Drift {
    rise: (f32, String),
    inward: (f32, String),
    bottom: usize,
    sides: usize,
}

fn edge_drift(rig: &Rig, part: &str, poses: &[Vec<(&'static str, f32)>]) -> Drift {
    let i = rig.part_index(part).unwrap();
    let rest = rig.mesh(i).positions.clone();
    let (w, h) = (rig.model().canvas.width as f32, rig.model().canvas.height as f32);
    let bottom: Vec<usize> = (0..rest.len()).filter(|&k| rest[k][1] >= h - 0.01).collect();
    let left: Vec<usize> = (0..rest.len()).filter(|&k| rest[k][0] <= 0.01).collect();
    let right: Vec<usize> = (0..rest.len()).filter(|&k| rest[k][0] >= w - 0.01).collect();
    let mut drift = Drift {
        rise: (0.0, String::new()),
        inward: (0.0, String::new()),
        bottom: bottom.len(),
        sides: left.len() + right.len(),
    };
    for values in poses {
        let frame = pose(rig, values);
        let p = frame.part(i).positions;
        let rise = bottom.iter().map(|&k| h - p[k][1]).fold(0.0f32, f32::max);
        let inward = left.iter().map(|&k| p[k][0]).chain(right.iter().map(|&k| w - p[k][0])).fold(0.0f32, f32::max);
        if rise > drift.rise.0 {
            drift.rise = (rise, format!("{values:?}"));
        }
        if inward > drift.inward.0 {
            drift.inward = (inward, format!("{values:?}"));
        }
    }
    drift
}

#[test]
fn hair_cut_by_the_frame_stays_on_it() {
    // Back hair, bangs and a side lock cut by the canvas bottom, with and
    // without a body (without one the cut edge stays where it is drawn).
    let mut set = full_set();
    set.insert(Role::HairBack, layer(|i| rect(i, 80, 70, 320, H, [60, 40, 30, 255]))).unwrap();
    set.insert(Role::HairSide(Side::Left), layer(|i| rect(i, 285, 110, 310, H, [60, 40, 30, 255]))).unwrap();
    set.insert(
        Role::HairFront,
        layer(|i| {
            rect(i, 90, 60, 310, 140, [70, 50, 40, 255]);
            rect(i, 90, 140, 110, H, [70, 50, 40, 255]);
        }),
    )
    .unwrap();
    let mut bodiless = LayerSet::new(W, H);
    for (role, img) in set.iter().filter(|(role, _)| *role != Role::Body) {
        bodiless.insert(role, img.clone()).unwrap();
    }
    for set in [set, bodiless] {
        let Rigged { model, report } = rigged(&set);
        assert!(report.folds.is_empty(), "{:?}", report.folds);
        let rig = Rig::new(model).unwrap();
        let poses = pin_poses(&rig);
        for part in ["hair_back", "hair_side_L", "hair_front"] {
            let drift = edge_drift(&rig, part, &poses);
            assert!(drift.bottom > 0, "{part} reaches the bottom");
            // Within half a pixel at every key, between the rolls' keys and
            // at every pair of motions (2.7 px between keys and 11 px for a
            // roll with a sway before the pin had finer stops and pairs).
            assert!(drift.rise.0 < 0.5, "{part}: {drift:?}");
        }
    }
}

#[test]
fn hair_cut_by_a_side_of_the_frame_stays_on_it() {
    // Back hair running off the canvas's left edge and its bottom, as the
    // silver set's does, and a side lock off the right edge only.
    let mut set = full_set();
    set.insert(Role::HairBack, layer(|i| rect(i, 0, 70, 320, H, [60, 40, 30, 255]))).unwrap();
    set.insert(Role::HairSide(Side::Left), layer(|i| rect(i, 285, 110, W, 380, [60, 40, 30, 255]))).unwrap();
    let Rigged { model, report } = rigged(&set);
    assert!(report.folds.is_empty(), "{:?}", report.folds);
    let rig = Rig::new(model).unwrap();
    let poses = pin_poses(&rig);
    // The cut edge never moves in from the frame (moving out shows no gap),
    // and the bottom stays on it.
    let drift = edge_drift(&rig, "hair_back", &poses);
    assert!(drift.sides > 3 && drift.rise.0 < 0.5 && drift.inward.0 < 1.0, "{drift:?}");
    let drift = edge_drift(&rig, "hair_side_L", &poses);
    assert!(drift.sides > 3 && drift.inward.0 < 1.0, "{drift:?}");
    // Away from the edge the hair still sways.
    let rest = pose(&rig, &[]);
    let sway = pose(&rig, &[(param::HAIR_BACK, 1.0)]);
    let (r, s) = (part_points(&rig, &rest, "hair_back"), part_points(&rig, &sway, "hair_back"));
    let moved = r.iter().zip(s).filter(|(a, _)| a[0] > 200.0 && a[1] > 400.0).map(|(a, b)| b[0] - a[0]);
    assert!(moved.fold(0.0f32, f32::max) > 10.0);
}

#[test]
fn a_side_lock_cut_by_the_frame_still_hangs_from_its_root() {
    // A lock cut by the right edge only: away from the edge its roll is its
    // own hang, a turn back by 0.45 of the roll about (its crop's centre,
    // its root), not a turn about the chin (whose long lever squashed the
    // lock under the bangs).
    let mut set = full_set();
    set.insert(Role::HairSide(Side::Left), layer(|i| rect(i, 285, 110, W, 380, [60, 40, 30, 255]))).unwrap();
    let Rigged { model, report } = rigged(&set);
    let root = report.measurements["root_y_L"];
    let hh = report.measurements["hh"];
    let lock = model.part("hair_side_L").unwrap();
    let roll =
        lock.morphs.iter().find(|m| m.axes.len() == 1 && m.axes[0].param == param::ANGLE_Z).expect("a roll morph");
    let k = roll.axes[0].stops.iter().position(|&v| v == 30.0).unwrap();
    let band = W as f32 - 0.5 * hh;
    let mut checked = 0;
    for (p, o) in lock.mesh.positions.iter().zip(&roll.keys[k].offsets) {
        if p[0] > band {
            continue;
        }
        let g = 0.45 * geom::smoothstep(root, root + 0.2 * hh, p[1]);
        let want = geom::rotation_offset(*p, [(285.0 + W as f32) / 2.0, root], -14.0 * g);
        assert!((o[0] - want[0]).abs() < 0.02 && (o[1] - want[1]).abs() < 0.02, "{p:?}: {o:?}, want {want:?}");
        checked += 1;
    }
    assert!(checked > 10);
}

#[test]
fn a_side_lock_rooted_near_the_bottom_still_follows_the_head_above() {
    // The bangs cover the lock down to 10 px above the canvas bottom, so
    // its hang band ends past the bottom: the pin's ramp must not turn over
    // and pin the whole lock to the body.
    let mut set = full_set();
    set.insert(Role::HairSide(Side::Left), layer(|i| rect(i, 285, 110, 310, H, [60, 40, 30, 255]))).unwrap();
    set.insert(Role::HairFront, layer(|i| rect(i, 90, 60, 312, H - 10, [70, 50, 40, 255]))).unwrap();
    let Rigged { model, report } = rigged(&set);
    // The ramp down to the pinned bottom row spans rows of the mesh: kept a
    // pixel above the bottom, the row above it swung past it and flipped.
    assert!(report.folds.is_empty(), "{:?}", report.folds);
    let rig = Rig::new(model).unwrap();
    let (rest, rolled) = (pose(&rig, &[]), pose(&rig, &[(param::ANGLE_Z, 30.0)]));
    let (r, s) = (part_points(&rig, &rest, "hair_side_L"), part_points(&rig, &rolled, "hair_side_L"));
    let top = (0..r.len()).min_by(|&a, &b| r[a][1].total_cmp(&r[b][1])).unwrap();
    // Above the chin a clockwise roll carries the lock's top to the right.
    assert!(s[top][0] - r[top][0] > 10.0, "the top of the lock stayed: {:?} -> {:?}", r[top], s[top]);
}

#[test]
fn a_short_body_keeps_its_cut_bottom_planted() {
    // A tight crop: no body row is 1.5 face widths wide, and the fallback
    // shoulder row (chin + 0.5 hh) lies below the canvas, so the weight
    // must still fall to 0 at the body's cut bottom.
    let (w, h) = (W, 360);
    let full = full_set();
    let mut set = LayerSet::new(w, h);
    for (role, img) in full.iter() {
        let img = if role == Role::Body {
            layer(|i| rect(i, 175, 290, 225, h, SKIN))
        } else {
            image::imageops::crop_imm(img, 0, 0, w, h).to_image()
        };
        set.insert(role, image::imageops::crop_imm(&img, 0, 0, w, h).to_image()).unwrap();
    }
    let Rigged { model, report } = rigged(&set);
    assert!(report.measurements["shoulder_y"] < h as f32, "{}", report.measurements["shoulder_y"]);
    let rig = Rig::new(model).unwrap();
    let body = rig.part_index("body").unwrap();
    let bottom: Vec<usize> =
        (0..rig.mesh(body).positions.len()).filter(|&k| rig.mesh(body).positions[k][1] == h as f32).collect();
    assert!(!bottom.is_empty());
    for values in [&[(param::BREATH, 1.0)][..], &[(param::BODY_ANGLE_Y, 10.0)], &[(param::BODY_ANGLE_X, -10.0)]] {
        let frame = pose(&rig, values);
        for &k in &bottom {
            let p = frame.part(body).positions[k];
            assert!((p[1] - h as f32).abs() < 0.01, "{values:?}: body bottom at {p:?}");
        }
    }
    // The back hair, cut there too, stays on it.
    let drift = edge_drift(&rig, "hair_back", &pin_poses(&rig));
    assert!(drift.rise.0 < 0.5, "{drift:?}");
}

#[test]
fn a_face_much_wider_than_tall_nods_without_folding() {
    // Regression: the head's depth followed its width alone, so on a face
    // 300 px wide and 90 px tall the surface's slope down the face reached
    // 3.4 and a nod folded the face and the bangs (and the frame pin's
    // inversion, which needs the field's gradient under 1, would not
    // converge).
    let mut set = LayerSet::new(W, H);
    set.insert(Role::Face, layer(|i| ellipse(i, 200.0, 200.0, 150.0, 45.0, SKIN))).unwrap();
    for (side, x0) in [(Side::Left, 225), (Side::Right, 135)] {
        set.insert(Role::Eye(side), layer(|i| rect(i, x0, 185, x0 + 40, 200, [255, 255, 255, 255]))).unwrap();
    }
    set.insert(Role::Mouth, layer(|i| rect(i, 190, 225, 210, 230, [150, 50, 60, 255]))).unwrap();
    set.insert(Role::HairFront, layer(|i| rect(i, 70, 150, 330, 185, [70, 50, 40, 255]))).unwrap();
    let Rigged { report, .. } = rigged(&set);
    assert!(report.folds.is_empty(), "{:?}", report.folds);
    let (depth, ry) = (report.measurements["head_depth"], report.measurements["head_ry"]);
    assert!(depth <= 1.2 * ry + 1e-3, "depth {depth}, half-height {ry}");
}

#[test]
fn a_forehead_showing_a_sliver_keeps_the_head_its_width() {
    // Regression: the head's width is the face's widest row above the ears;
    // a face layer left unpainted under the bangs, its forehead a 20 px
    // sliver there, shrank the head (and its turn) to that sliver.
    let mut set = full_set();
    set.insert(
        Role::Face,
        layer(|i| {
            ellipse(i, 200.0, 200.0, 100.0, 120.0, SKIN);
            for y in 0..175 {
                for x in 0..W {
                    if !(190..210).contains(&x) {
                        i.put_pixel(x, y, Rgba([0, 0, 0, 0]));
                    }
                }
            }
        }),
    )
    .unwrap();
    let Rigged { report, .. } = rigged(&set);
    let (half, face_w) = (report.measurements["head_half_w"], report.measurements["face_w"]);
    assert!(half >= 0.25 * face_w, "half-width {half} of a {face_w} px face");
    assert!(report.folds.is_empty(), "{:?}", report.folds);
}

#[test]
fn missing_and_empty_optional_layers_are_dropped_with_a_reason() {
    let mut set = minimal_set();
    set.insert(Role::Nose, blank()).unwrap();
    let Rigged { model, report } = rigged(&set);
    assert!(report.dropped.iter().any(|d| d == "nose: no pixel with alpha >= 8"), "{:?}", report.dropped);
    assert!(report.dropped.iter().any(|d| d == "brow_L: absent"));
    assert!(report.dropped.iter().any(|d| d.starts_with("ParamEyeBallX")));
    assert!(model.part("nose").is_none() && model.deformer("nose_turn").is_none());
    assert!(model.deformer("body_warp").is_none());
    assert!(model.parameter(param::BODY_ANGLE_X).is_none() && model.parameter(param::HAIR_FRONT).is_none());
    assert!(model.physics.is_empty());
    // Without brows, the expressions whose look rests on them go (an
    // "angry" with no brows to lower would be a plain frown); "shy" stays,
    // on the blush the rigger paints for a set without one.
    let ids: Vec<&str> = model.expressions.iter().map(|e| e.id.as_str()).collect();
    assert_eq!(ids, ["smile", "laugh", "surprised", "shy", "eyes_closed"]);
    for id in ["sad", "angry"] {
        assert!(report.dropped.iter().any(|d| d.starts_with(&format!("expression {id}: its look rests on"))));
    }
    assert!(model.expressions.iter().all(|e| e.params.iter().all(|p| model.parameter(&p.param).is_some())));
    // Without a body the head still breathes.
    let Some(Deformer::Rotation(upper)) = model.deformer("upper_body") else { panic!() };
    assert_eq!(upper.morphs.len(), 1);
    assert_eq!(upper.morphs[0].axes[0].param, param::BREATH);
    assert!(report.folds.is_empty(), "{:?}", report.folds);
}

#[test]
fn arms_without_a_body_are_dropped() {
    let mut set = minimal_set();
    set.insert(Role::Arm(Side::Left), layer(|i| rect(i, 300, 300, 340, 400, SKIN))).unwrap();
    let Rigged { model, report } = rigged(&set);
    assert!(model.part("arm_L").is_none());
    assert!(report.dropped.iter().any(|d| d.starts_with("arm_L: arms ride the body")));
}

#[test]
fn rejects_layers_it_cannot_rig() {
    let mut narrow = minimal_set();
    narrow.insert(Role::Face, layer(|i| rect(i, 190, 100, 210, 300, SKIN))).unwrap();
    assert!(matches!(rig(&narrow, &Options::default()), Err(RigError::FaceTooNarrow { .. })));

    // A face too short (Iki's check too): its ellipsoid would have no height.
    let mut short = minimal_set();
    short.insert(Role::Face, layer(|i| rect(i, 100, 185, 300, 205, SKIN))).unwrap();
    assert!(matches!(rig(&short, &Options::default()), Err(RigError::FaceTooShort { .. })));

    let full = full_set();
    let mut swapped = minimal_set();
    swapped.insert(Role::Eye(Side::Left), full.get(Role::Eye(Side::Right)).unwrap().clone()).unwrap();
    swapped.insert(Role::Eye(Side::Right), full.get(Role::Eye(Side::Left)).unwrap().clone()).unwrap();
    assert!(matches!(rig(&swapped, &Options::default()), Err(RigError::EyesSwapped { .. })));

    let mut high = minimal_set();
    high.insert(Role::Mouth, layer(|i| rect(i, 185, 120, 215, 128, SKIN))).unwrap();
    assert!(matches!(rig(&high, &Options::default()), Err(RigError::MouthAboveEyes { .. })));

    let mut empty = minimal_set();
    empty.insert(Role::Mouth, blank()).unwrap();
    assert!(matches!(rig(&empty, &Options::default()), Err(RigError::EmptyLayer(Role::Mouth))));

    let bad = Options { texture_scale: 0.0, ..Options::default() };
    assert!(matches!(rig(&minimal_set(), &bad), Err(RigError::InvalidOption(_))));
}

#[test]
fn warns_about_a_nose_patch_and_a_stray_island() {
    let mut set = full_set();
    set.insert(Role::Nose, layer(|i| ellipse(i, 200.0, 238.0, 22.0, 22.0, SKIN))).unwrap();
    set.insert(
        Role::HairFront,
        layer(|i| {
            rect(i, 90, 60, 310, 140, [70, 50, 40, 255]);
            rect(i, 20, 40, 60, 200, [220, 220, 220, 255]);
        }),
    )
    .unwrap();
    let Rigged { report, .. } = rigged(&set);
    assert!(report.warnings.iter().any(|w| w.starts_with("nose: its box is 44 x 44 px")), "{:?}", report.warnings);
    assert!(
        report.warnings.iter().any(|w| w.starts_with("hair_front: a separate island at x 20..60, y 40..200")),
        "{:?}",
        report.warnings
    );
    assert!(report.to_string().contains("warning: nose:"));
}

#[test]
fn warns_about_each_odd_layer() {
    let warned = |set: &LayerSet, start: &str| {
        let Rigged { report, .. } = rigged(set);
        assert!(report.warnings.iter().any(|w| w.starts_with(start)), "no {start:?} in {:?}", report.warnings);
    };
    let with = |role: Role, img: RgbaImage| {
        let mut set = full_set();
        set.insert(role, img).unwrap();
        set
    };
    let white = [255, 255, 255, 255];
    warned(&with(Role::Eye(Side::Right), layer(|i| rect(i, 135, 205, 175, 225, white))), "eyes: their centres differ");
    warned(&with(Role::Mouth, layer(|i| rect(i, 140, 270, 260, 278, [150, 50, 60, 255]))), "mouth: 120 px wide");
    warned(
        &with(Role::Iris(Side::Left), layer(|i| ellipse(i, 245.0, 190.0, 25.0, 9.0, [40, 80, 200, 255]))),
        "iris_L: 50 px wide",
    );
    warned(
        &with(Role::Brow(Side::Left), layer(|i| rect(i, 225, 204, 265, 210, [70, 50, 40, 255]))),
        "brow_L: sits below",
    );
    warned(
        &with(Role::Nose, layer(|i| rect(i, 340, 235, 346, 241, [200, 150, 140, 255]))),
        "nose: its centre lies outside",
    );
    warned(
        &with(Role::Brow(Side::Right), layer(|i| rect(i, 135, 158, 175, 164, [70, 50, 40, 100]))),
        "brow_R: no pixel reaches",
    );
    // Glasses pushed up onto the bangs: their centre lies inside the face's
    // box (painted up to the hairline), which never warned, but far above
    // the eye row, and the bangs drawn over them hide them all.
    let glasses_at = |cy: f32| {
        layer(|i| {
            for cx in [155.0f32, 245.0] {
                ellipse(i, cx, cy, 26.0, 26.0, [40, 30, 35, 255]);
                ellipse(i, cx, cy, 23.0, 23.0, [200, 225, 255, 50]);
            }
            rect(i, 179, cy as u32 - 4, 222, cy as u32 - 1, [40, 30, 35, 255]);
        })
    };
    let pushed_up = with(Role::Eyewear, glasses_at(100.0));
    warned(&pushed_up, "eyewear: its centre lies 0.69 hh above the eye row");
    let Rigged { report, .. } = rigged(&pushed_up);
    assert!(
        report.warnings.iter().any(|w| w.starts_with("eyewear: 100 % of its opaque pixels lie under hair_front")),
        "{:?}",
        report.warnings
    );
    assert!(
        !report.warnings.iter().any(|w| w.starts_with("eyewear: its centre lies outside")),
        "{:?}",
        report.warnings
    );
    // Slid down onto the cheeks, out from under the bangs.
    let slid = with(Role::Eyewear, glasses_at(255.0));
    warned(&slid, "eyewear: its centre lies 0.50 hh below the eye row");
    let Rigged { report, .. } = rigged(&slid);
    assert!(!report.warnings.iter().any(|w| w.contains("under hair_front")), "{:?}", report.warnings);
    // The chin closer than 20 % of the face's height to the eye row.
    let mut set = full_set();
    set.insert(Role::Face, layer(|i| ellipse(i, 200.0, 120.0, 100.0, 120.0, SKIN))).unwrap();
    for (side, x0) in [(Side::Left, 225), (Side::Right, 135)] {
        set.insert(Role::Eye(side), layer(|i| rect(i, x0, 210, x0 + 40, 226, white))).unwrap();
        set.insert(Role::Iris(side), layer(|i| ellipse(i, x0 as f32 + 20.0, 218.0, 7.0, 7.0, [40, 80, 200, 255])))
            .unwrap();
    }
    set.insert(Role::Mouth, layer(|i| rect(i, 190, 232, 210, 236, [150, 50, 60, 255]))).unwrap();
    warned(&set, "face: the chin is only");
}

#[test]
fn texture_scale_shrinks_only_the_atlas() {
    let full = rigged(&full_set());
    let half = rig(&full_set(), &Options { texture_scale: 0.5, ..Options::default() }).unwrap();
    let area = |m: &Model| m.textures.iter().map(|t| u64::from(t.width) * u64::from(t.height)).sum::<u64>();
    assert!(area(&half.model) * 3 < area(&full.model), "{} vs {}", area(&half.model), area(&full.model));
    for (a, b) in full.model.parts.iter().zip(&half.model.parts) {
        assert_eq!(a.mesh.positions, b.mesh.positions);
    }
}

#[test]
fn the_fold_check_finds_a_planted_fold() {
    let Rigged { mut model, .. } = rigged(&full_set());
    // Mirror the face about its axis at AngleX +30: every triangle flips.
    let face = model.parts.iter_mut().find(|p| p.id == "face").unwrap();
    let offsets: Vec<[f32; 2]> = face.mesh.positions.iter().map(|p| [2.0 * (200.0 - p[0]), 0.0]).collect();
    face.morphs.push(Morph {
        axes: vec![motions::axis(param::ANGLE_X, &[0.0, 30.0])],
        keys: vec![vts_model::MorphKey::default(), vts_model::MorphKey { offsets, opacity: None }],
    });
    let rig = Rig::new(model).unwrap();
    let closes: Vec<parts::Closes> = rig
        .model()
        .parts
        .iter()
        .map(|p| match p.id.as_str() {
            "eye_L" | "lash_lower_L" => parts::Closes::WithEye(Side::Left),
            "eye_R" | "lash_lower_R" => parts::Closes::WithEye(Side::Right),
            "mouth_inner" => parts::Closes::Always,
            _ => parts::Closes::Never,
        })
        .collect();
    let found = checks::fold_check(&rig, &closes);
    assert_eq!(found.folds.len(), 1, "{:?}", found.folds);
    assert!(found.folds[0].starts_with("face: ") && found.folds[0].contains("flips"), "{}", found.folds[0]);
}

/// When each part of a model closes by design, as `rig` decides it.
fn closes_of(model: &Model) -> Vec<parts::Closes> {
    model
        .parts
        .iter()
        .map(|p| match p.id.as_str() {
            "eye_L" | "lash_lower_L" => parts::Closes::WithEye(Side::Left),
            "eye_R" | "lash_lower_R" => parts::Closes::WithEye(Side::Right),
            "mouth_inner" => parts::Closes::Always,
            _ => parts::Closes::Never,
        })
        .collect()
}

/// A morph squeezing `part` sideways about x 200 by `share` of its width at
/// `param`'s max (`share` -0.6 leaves 0.4 of each triangle's area).
fn squeeze(model: &mut Model, part: &str, param: &str, share: f32) {
    let part = model.parts.iter_mut().find(|p| p.id == part).unwrap();
    let max = vts_model::param::standard(param).unwrap().max;
    let offsets: Vec<[f32; 2]> = part.mesh.positions.iter().map(|p| [share * (p[0] - 200.0), 0.0]).collect();
    part.morphs.push(Morph {
        axes: vec![motions::axis(param, &[0.0, max])],
        keys: vec![vts_model::MorphKey::default(), vts_model::MorphKey { offsets, opacity: None }],
    });
}

#[test]
fn the_fold_check_takes_in_the_glasses() {
    // Squeezed past flat at a nod, the glasses' triangles flip, and the
    // check says so (they close by design at no pose).
    let Rigged { mut model, .. } = rigged(&full_set());
    squeeze(&mut model, "eyewear", param::ANGLE_Y, -1.6);
    let closes = closes_of(&model);
    assert_eq!(closes[model.parts.iter().position(|p| p.id == "eyewear").unwrap()], parts::Closes::Never);
    let rig = Rig::new(model).unwrap();
    let found = checks::fold_check(&rig, &closes);
    assert!(found.folds.iter().any(|f| f.starts_with("eyewear: ") && f.contains("flips")), "{:?}", found.folds);
}

#[test]
fn the_fold_check_crosses_the_mouth_form_and_the_breath_with_the_corners() {
    // Each squeeze alone leaves 0.4 of the area; two together flip it. The
    // smile with the open mouth (lip-sync over an expression) and the
    // breath with a bowing body are poses a puppet takes.
    let Rigged { mut model, .. } = rigged(&full_set());
    squeeze(&mut model, "face", param::MOUTH_FORM, -0.6);
    squeeze(&mut model, "face", param::MOUTH_OPEN, -0.6);
    squeeze(&mut model, "body", param::BREATH, -0.6);
    squeeze(&mut model, "body", param::BODY_ANGLE_Y, -0.6);
    let closes = closes_of(&model);
    let rig = Rig::new(model).unwrap();
    let found = checks::fold_check(&rig, &closes);
    assert!(found.folds.iter().any(|f| f.starts_with("face: ") && f.contains("flips")), "{:?}", found.folds);
    assert!(found.folds.iter().any(|f| f.starts_with("body: ") && f.contains("flips")), "{:?}", found.folds);
}

#[test]
fn the_fold_check_swings_the_sways_against_each_other() {
    // Regression: every sway went to its min, then its max, together, so a
    // fold only the bangs swinging one way and a lock the other make (the
    // springs drift out of phase all the time) went unseen. A squeeze of
    // the face at HairFront -1 and another at HairSideL +1: each alone
    // leaves 0.4 of the area, together they flip it.
    let full = full_set();
    let mut set = LayerSet::new(W, H);
    for (role, img) in full.iter().filter(|(r, _)| !matches!(r, Role::HairSide(_))) {
        set.insert(role, img.clone()).unwrap();
    }
    set.insert(
        Role::HairFront,
        layer(|i| {
            rect(i, 110, 60, 290, 150, [70, 50, 40, 255]);
            rect(i, 250, 60, 275, 270, [70, 50, 40, 255]);
        }),
    )
    .unwrap();
    let Rigged { mut model, .. } = rigged(&set);
    let face = model.parts.iter_mut().find(|p| p.id == "face").unwrap();
    let squeeze: Vec<[f32; 2]> = face.mesh.positions.iter().map(|p| [-0.6 * (p[0] - 200.0), 0.0]).collect();
    for (id, stops, at) in [(param::HAIR_FRONT, [-1.0, 0.0], 0), (crate::profile::HAIR_SIDE_L, [0.0, 1.0], 1)] {
        let mut keys = vec![vts_model::MorphKey::default(); 2];
        keys[at] = vts_model::MorphKey { offsets: squeeze.clone(), opacity: None };
        face.morphs.push(Morph { axes: vec![motions::axis(id, &stops)], keys });
    }
    let closes = closes_of(&model);
    let rig = Rig::new(model).unwrap();
    let found = checks::fold_check(&rig, &closes);
    assert!(found.folds.iter().any(|f| f.starts_with("face: ") && f.contains("flips")), "{:?}", found.folds);
}

#[test]
fn the_fold_check_swings_the_sways_against_each_other_on_a_nod() {
    // The sways' patterns were crossed with the head's turn and roll only:
    // a fold the bangs and a lock swinging opposite ways make only on a nod
    // went unseen. Three squeezes of the face, at HairFront -1, HairSideL +1
    // and AngleY 30: one leaves 0.65 of the area, two 0.3, all three flip it.
    let full = full_set();
    let mut set = LayerSet::new(W, H);
    for (role, img) in full.iter().filter(|(r, _)| !matches!(r, Role::HairSide(_))) {
        set.insert(role, img.clone()).unwrap();
    }
    set.insert(
        Role::HairFront,
        layer(|i| {
            rect(i, 110, 60, 290, 150, [70, 50, 40, 255]);
            rect(i, 250, 60, 275, 270, [70, 50, 40, 255]);
        }),
    )
    .unwrap();
    let Rigged { mut model, .. } = rigged(&set);
    let face = model.parts.iter_mut().find(|p| p.id == "face").unwrap();
    let squeeze: Vec<[f32; 2]> = face.mesh.positions.iter().map(|p| [-0.35 * (p[0] - 200.0), 0.0]).collect();
    for (id, stops, at) in [
        (param::HAIR_FRONT, [-1.0, 0.0], 0),
        (crate::profile::HAIR_SIDE_L, [0.0, 1.0], 1),
        (param::ANGLE_Y, [0.0, 30.0], 1),
    ] {
        let mut keys = vec![vts_model::MorphKey::default(); 2];
        keys[at] = vts_model::MorphKey { offsets: squeeze.clone(), opacity: None };
        face.morphs.push(Morph { axes: vec![motions::axis(id, &stops)], keys });
    }
    let closes = closes_of(&model);
    let rig = Rig::new(model).unwrap();
    let found = checks::fold_check(&rig, &closes);
    assert!(found.folds.iter().any(|f| f.starts_with("face: ") && f.contains("flips")), "{:?}", found.folds);
}

#[test]
fn the_fold_check_samples_between_the_corners() {
    // Physics and the idle move every parameter through its whole range,
    // so the check also takes seeded random poses: a squeeze that flips the
    // face only around AngleZ 15, between the roll's corners and rest.
    let Rigged { mut model, .. } = rigged(&full_set());
    let face = model.parts.iter_mut().find(|p| p.id == "face").unwrap();
    let squeeze: Vec<[f32; 2]> = face.mesh.positions.iter().map(|p| [-1.2 * (p[0] - 200.0), 0.0]).collect();
    face.morphs.push(Morph {
        axes: vec![motions::axis(param::ANGLE_Z, &[0.0, 15.0, 30.0])],
        keys: vec![
            vts_model::MorphKey::default(),
            vts_model::MorphKey { offsets: squeeze, opacity: None },
            vts_model::MorphKey::default(),
        ],
    });
    let closes = closes_of(&model);
    let rig = Rig::new(model).unwrap();
    let found = checks::fold_check(&rig, &closes);
    assert!(found.folds.iter().any(|f| f.starts_with("face: ") && f.contains("flips")), "{:?}", found.folds);
}

#[test]
fn the_fold_check_reports_collapse_and_skips_intended_closures() {
    let Rigged { mut model, .. } = rigged(&full_set());
    // Squeezed to 0.05 of its area at a turn: collapsed, not flipped.
    squeeze(&mut model, "nose", param::ANGLE_X, -0.95);
    squeeze(&mut model, "eye_R", param::ANGLE_Y, -2.0);
    let closes = closes_of(&model);
    let rig = Rig::new(model).unwrap();
    let found = checks::fold_check(&rig, &closes);
    let line = |id: &str| found.folds.iter().find(|f| f.starts_with(&format!("{id}: "))).cloned();
    let nose = line("nose").expect("the nose collapses");
    // 0.05 by the squeeze, less where the turn's projection narrows it too.
    assert!(nose.contains("collapses to 0.0"), "{nose}");
    // A flip in an open eye is reported; the whites, lower lashes and the
    // mouth interior closing by design are not, though they would be.
    assert!(line("eye_R").is_some_and(|l| l.contains("flips")), "{:?}", found.folds);
    for id in ["eye_L", "lash_lower_L", "lash_lower_R", "mouth_inner"] {
        assert!(line(id).is_none(), "{:?}", found.folds);
    }
    let all = checks::fold_check(&rig, &vec![parts::Closes::Never; rig.part_count()]);
    for id in ["eye_L", "lash_lower_L"] {
        assert!(all.folds.iter().any(|f| f.starts_with(&format!("{id}: "))), "{id}: {:?}", all.folds);
    }
    // Without the check: no poses, no folds.
    let Rigged { report, .. } = rig_with(&full_set(), Options { check_folds: false, ..Options::default() });
    assert_eq!((report.fold_poses, report.folds.len()), (0, 0));
}

fn rig_with(set: &LayerSet, options: Options) -> Rigged {
    rig(set, &options).unwrap_or_else(|e| panic!("rig failed: {e}"))
}

#[test]
fn a_puppet_runs_the_rigged_model() {
    let Rigged { model, .. } = rigged(&full_set());
    let mut puppet = Puppet::new(model, 3).unwrap();
    puppet.play_expression("smile");
    for i in 0..600 {
        puppet.set_lip_sync(Some((i as f32 * 0.2).sin().abs()));
        let frame = puppet.update(1.0 / 60.0);
        assert!(frame.positions().iter().all(|p| p[0].is_finite() && p[1].is_finite()));
    }
}

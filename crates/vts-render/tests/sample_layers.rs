//! Renders hand-built models of the real See-through layer sets
//! (`workspace/sample-layers`, `workspace/silver-layers`; gitignored) until
//! the auto-rigger produces real models. At rest the render must match the
//! layer set's own composite; a few poses are written to
//! `workspace/out/render-tests/` for looking at, and each model to
//! `workspace/out/hand-<set>.vts.json` for `vts render`. Skipped when a set
//! is absent.

mod common;

use std::path::PathBuf;

use image::{RgbaImage, imageops};
use vts_engine::Rig;
use vts_layers::{LayerSet, Role, Side};
use vts_model::{
    Axis, Deformer, Mesh, Model, Morph, MorphKey, Part, Rect, RotationDeformer, RotationKey, RotationMorph,
};
use vts_model::{Texture, WarpDeformer, param};
use vts_render::{Image, RenderOptions};

fn workspace() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../workspace")
}

/// The tight box `(x0, y0, x1, y1)` of pixels with alpha of at least `a`.
fn alpha_box(img: &RgbaImage, a: u8) -> Option<[u32; 4]> {
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
    for (x, y, p) in img.enumerate_pixels() {
        if p[3] >= a {
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
        }
    }
    (x0 < x1).then_some([x0, y0, x1, y1])
}

fn axis(id: &str, stops: &[f32]) -> Axis {
    Axis { param: id.to_owned(), stops: stops.to_vec() }
}

fn offsets(positions: &[[f32; 2]], f: impl Fn([f32; 2]) -> [f32; 2]) -> MorphKey {
    MorphKey { offsets: positions.iter().map(|&p| f(p)).collect(), opacity: None }
}

/// A rough rig of a layer set, enough to see the renderer move real art:
/// one page and one grid mesh per layer, a head roll and a turn lattice, a
/// fold-shut blink, gaze with the irises clipped to the eye whites, an
/// opening mouth and raised brows.
fn hand_rig(set: &LayerSet, name: &str) -> Model {
    let (w, h) = (set.width(), set.height());
    let mut model = Model::new(name, w, h);
    model.generator = Some("vts-render tests (hand rig)".to_owned());
    for id in [
        param::ANGLE_X,
        param::ANGLE_Y,
        param::ANGLE_Z,
        param::EYE_L_OPEN,
        param::EYE_R_OPEN,
        param::EYE_BALL_X,
        param::EYE_BALL_Y,
        param::MOUTH_OPEN,
        param::MOUTH_FORM,
        param::BROW_L_Y,
        param::BROW_R_Y,
    ] {
        model.parameters.push(param::standard(id).unwrap().to_parameter());
    }
    let face = alpha_box(set.get(Role::Face).expect("face"), 128).expect("face pixels");
    let eye_l = alpha_box(set.get(Role::Eye(Side::Left)).expect("eye_L"), 128).expect("eye_L pixels");
    let eye_r = alpha_box(set.get(Role::Eye(Side::Right)).expect("eye_R"), 128).expect("eye_R pixels");
    let axis_x = (eye_l[0] + eye_l[2] + eye_r[0] + eye_r[2]) as f32 / 4.0;
    let eye_y = (eye_l[1] + eye_l[3]) as f32 / 2.0;
    let chin = face[3] as f32;
    let hh = chin - eye_y;

    model.deformers.push(Deformer::Rotation(RotationDeformer {
        id: "head".to_owned(),
        parent: None,
        pivot: [axis_x, chin],
        morphs: vec![RotationMorph {
            axes: vec![axis(param::ANGLE_Z, &[-30.0, 0.0, 30.0])],
            keys: vec![
                RotationKey { angle: -12.0, ..RotationKey::default() },
                RotationKey::default(),
                RotationKey { angle: 12.0, ..RotationKey::default() },
            ],
        }],
    }));
    // The turn lattice covers the whole canvas, so no child leaves it.
    let mut turn = WarpDeformer {
        id: "turn".to_owned(),
        parent: Some("head".to_owned()),
        rect: Rect { x: -64.0, y: -64.0, width: w as f32 + 128.0, height: h as f32 + 128.0 },
        cols: 6,
        rows: 6,
        morphs: Vec::new(),
    };
    let lattice: Vec<[f32; 2]> = (0..=turn.rows)
        .flat_map(|r| (0..=turn.cols).map(move |c| (c, r)))
        .map(|(c, r)| turn.rest_point(c, r))
        .collect();
    let mut keys = Vec::new();
    for b in [-1.0f32, 0.0, 1.0] {
        for a in [-1.0f32, 0.0, 1.0] {
            // Points near the face slide most; the lattice fades to rest
            // towards the canvas edges.
            keys.push(offsets(&lattice, |p| {
                let near = (1.0 - ((p[0] - axis_x).abs() / (0.9 * w as f32)).min(1.0)).powi(2);
                let high = (1.0 - ((p[1] - eye_y).abs() / (0.9 * h as f32)).min(1.0)).powi(2);
                let k = near * high;
                [a * 0.12 * hh * k, -b * 0.10 * hh * k]
            }));
        }
    }
    turn.morphs.push(Morph {
        axes: vec![axis(param::ANGLE_X, &[-30.0, 0.0, 30.0]), axis(param::ANGLE_Y, &[-30.0, 0.0, 30.0])],
        keys,
    });
    model.deformers.push(Deformer::Warp(turn));

    for (role, img) in set.iter() {
        let Some(b) = alpha_box(img, 8) else { continue };
        let (bw, bh) = (b[2] - b[0], b[3] - b[1]);
        let crop = imageops::crop_imm(img, b[0], b[1], bw, bh).to_image();
        let page = model.textures.len() as u32;
        model.textures.push(Texture::from_image(&crop).unwrap());
        let cell = (hh / 10.0).max(8.0);
        let cols = ((bw as f32 / cell).ceil() as u16).clamp(1, 24);
        let rows = ((bh as f32 / cell).ceil() as u16).clamp(1, 24);
        let mut mesh: Mesh =
            common::grid(b[0] as f32, b[1] as f32, bw as f32, bh as f32, cols, rows, [0.0, 0.0, 1.0, 1.0]);
        mesh.texture = page;
        let pos = mesh.positions.clone();
        let (cx, cy) = ((b[0] + b[2]) as f32 / 2.0, (b[1] + b[3]) as f32 / 2.0);
        let mut part = Part {
            id: role.to_string(),
            parent: (role != Role::Body).then(|| "turn".to_owned()),
            mesh,
            opacity: 1.0,
            morphs: Vec::new(),
            clip: Vec::new(),
        };
        let open = |s: Side| if s == Side::Left { param::EYE_L_OPEN } else { param::EYE_R_OPEN };
        let eye_box = |s: Side| if s == Side::Left { eye_l } else { eye_r };
        let crease = |s: Side| eye_box(s)[1] as f32 + 0.6 * (eye_box(s)[3] - eye_box(s)[1]) as f32;
        let parallax = |depth: f32| Morph {
            axes: vec![axis(param::ANGLE_X, &[-30.0, 0.0, 30.0])],
            keys: vec![
                offsets(&pos, |_| [-depth * hh, 0.0]),
                MorphKey::default(),
                offsets(&pos, |_| [depth * hh, 0.0]),
            ],
        };
        match role {
            Role::Eye(s) | Role::LashLower(s) | Role::Lash(s) => {
                let line = crease(s);
                part.morphs.push(Morph {
                    axes: vec![axis(open(s), &[0.0, 1.0])],
                    keys: vec![offsets(&pos, |p| [0.0, line - p[1]]), MorphKey::default()],
                });
                part.morphs.push(parallax(0.09));
            }
            Role::Iris(s) => {
                let iw = bw as f32;
                part.clip = vec![Role::Eye(s).to_string()];
                part.morphs.push(Morph {
                    axes: vec![axis(param::EYE_BALL_X, &[-1.0, 1.0])],
                    keys: vec![offsets(&pos, |_| [-0.25 * iw, 0.0]), offsets(&pos, |_| [0.25 * iw, 0.0])],
                });
                part.morphs.push(Morph {
                    axes: vec![axis(param::EYE_BALL_Y, &[-1.0, 1.0])],
                    keys: vec![offsets(&pos, |_| [0.0, 0.12 * iw]), offsets(&pos, |_| [0.0, -0.12 * iw])],
                });
                part.morphs.push(parallax(0.09));
            }
            Role::Brow(s) => {
                let id = if s == Side::Left { param::BROW_L_Y } else { param::BROW_R_Y };
                part.morphs.push(Morph {
                    axes: vec![axis(id, &[-1.0, 1.0])],
                    keys: vec![offsets(&pos, |_| [0.0, 0.1 * hh]), offsets(&pos, |_| [0.0, -0.1 * hh])],
                });
                part.morphs.push(parallax(0.09));
            }
            Role::Mouth => {
                part.morphs.push(Morph {
                    axes: vec![axis(param::MOUTH_OPEN, &[0.0, 1.0])],
                    keys: vec![MorphKey::default(), offsets(&pos, |p| [0.1 * (p[0] - cx), 1.5 * (p[1] - cy)])],
                });
                let half = bw as f32 / 2.0;
                part.morphs.push(Morph {
                    axes: vec![axis(param::MOUTH_FORM, &[-1.0, 0.0, 1.0])],
                    keys: [-1.0f32, 0.0, 1.0]
                        .map(|v| offsets(&pos, |p| [0.0, -v * 0.4 * bh as f32 * (((p[0] - cx) / half).powi(2) - 0.3)]))
                        .to_vec(),
                });
                part.morphs.push(parallax(0.1));
            }
            Role::Nose => part.morphs.push(parallax(0.15)),
            Role::HairBack => part.morphs.push(parallax(-0.06)),
            _ => {}
        }
        model.parts.push(part);
    }
    model.validate().expect("the hand rig validates");
    model
}

/// Straight-alpha RGBA8 of `image` as an `RgbaImage`.
fn to_image(image: &Image) -> RgbaImage {
    RgbaImage::from_raw(image.width, image.height, image.rgba.clone()).unwrap()
}

#[test]
fn real_layer_sets_render_like_their_composite_and_move() {
    for set_name in ["sample-layers", "silver-layers"] {
        let dir = workspace().join(set_name);
        if !dir.join("face.png").is_file() {
            eprintln!("skipped {set_name}: no layers at {}", dir.display());
            continue;
        }
        let set = LayerSet::load_dir(&dir).expect("layers load");
        let name = set_name.trim_end_matches("-layers");
        let model = hand_rig(&set, name);
        model.save(&workspace().join(format!("out/hand-{name}.vts.json"))).expect("save model");
        let rig = Rig::new(model).unwrap();
        let Some(mut gpu) = common::offscreen(&rig) else { return };

        // At rest, at one pixel per canvas pixel, the render is the layers'
        // own straight-alpha composite (up to rounding, and the faint pixels
        // outside each layer's alpha-8 crop) once the irises are unclipped.
        let flat = set.flatten();
        let reference: Vec<u8> = flat
            .pixels()
            .flat_map(|p| {
                let a = u32::from(p[3]);
                let pm = |c: u8| ((u32::from(c) * a + 127) / 255) as u8;
                [pm(p[0]), pm(p[1]), pm(p[2]), p[3]]
            })
            .collect();
        let total = (flat.width() * flat.height()) as usize;
        let mut unclipped = rig.model().clone();
        unclipped.parts.iter_mut().for_each(|p| p.clip.clear());
        let unclipped = Rig::new(unclipped).unwrap();
        let Some(mut plain) = common::offscreen(&unclipped) else { return };
        let rest = plain.render(&unclipped.new_frame(), &RenderOptions::default()).unwrap();
        let d = common::diff(&rest, &reference, 3);
        eprintln!("{name}: unclipped rest vs composite {d:?} of {total} px");
        assert!(d.max <= 8, "{name}: {d:?}");

        // Clipped, the only other differences are iris pixels outside the
        // eye whites' coverage.
        let rest = gpu.render(&rig.new_frame(), &RenderOptions::default()).unwrap();
        common::save(&format!("{name}-rest"), &rest);
        let d = common::diff(&rest, &reference, 8);
        eprintln!("{name}: clipped rest vs composite {d:?}");
        let irises: Vec<[u32; 4]> = [Side::Left, Side::Right]
            .iter()
            .filter_map(|&s| set.get(Role::Iris(s)).and_then(|img| alpha_box(img, 8)))
            .collect();
        let got = common::premultiplied(&rest);
        for (i, (g, r)) in got.as_chunks::<4>().0.iter().zip(reference.as_chunks::<4>().0).enumerate() {
            if g.iter().zip(r).any(|(a, b)| a.abs_diff(*b) > 8) {
                let (x, y) = ((i % flat.width() as usize) as u32, (i / flat.width() as usize) as u32);
                let in_iris = irises.iter().any(|b| (b[0]..b[2]).contains(&x) && (b[1]..b[3]).contains(&y));
                assert!(in_iris, "{name}: ({x}, {y}) differs outside the irises: {g:?} vs {r:?}");
            }
        }

        // Poses, white background, half size.
        let options = RenderOptions {
            size: Some((flat.width() / 2, flat.height() / 2)),
            background: [1.0, 1.0, 1.0, 1.0],
            ..RenderOptions::default()
        };
        let poses: [(&str, &[(&str, f32)]); 4] = [
            ("turn-right", &[(param::ANGLE_X, 30.0), (param::EYE_BALL_X, 1.0)]),
            ("tilt-blink", &[(param::ANGLE_Z, 30.0), (param::EYE_L_OPEN, 0.0), (param::EYE_R_OPEN, 0.0)]),
            ("look-up-talk", &[(param::ANGLE_Y, 30.0), (param::EYE_BALL_Y, 1.0), (param::MOUTH_OPEN, 1.0)]),
            ("gaze-left-smile", &[(param::EYE_BALL_X, -1.0), (param::MOUTH_FORM, 1.0), (param::BROW_L_Y, 1.0)]),
        ];
        let mut images = Vec::new();
        for (pose, values) in poses {
            let mut params = rig.params();
            for &(id, v) in values {
                assert!(params.set_id(id, v), "{id}");
            }
            let image = gpu.render(&rig.evaluate(&params), &options).unwrap();
            assert!(image.rgba.as_chunks::<4>().0.iter().all(|p| p[3] == 255), "an opaque background stays opaque");
            images.push(to_image(&image));
            common::save(&format!("{name}-{pose}"), &image);
        }
        // One strip of the four poses for a quick look.
        let (cw, ch) = (images[0].width(), images[0].height());
        let mut strip = RgbaImage::new(cw * images.len() as u32, ch);
        for (i, img) in images.iter().enumerate() {
            imageops::replace(&mut strip, img, i64::from(cw) * i as i64, 0);
        }
        let path = workspace().join(format!("out/render-tests/{name}-poses.png"));
        strip.save(&path).unwrap();
        eprintln!("{name}: poses → {}", path.display());
    }
}

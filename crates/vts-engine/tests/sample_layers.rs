//! Builds a tiny model by hand from two layers of the real See-through sample
//! (`workspace/sample-layers`, gitignored) and runs it through the format and
//! the engine. Skipped when the sample is absent.

use std::path::PathBuf;

use image::{RgbaImage, imageops};
use vts_engine::{Puppet, Rig};
use vts_layers::{LayerSet, Role, Side};
use vts_model::{Axis, Deformer, Mesh, Model, Morph, MorphKey, Part, Rect, Texture, WarpDeformer, param};

fn sample_dir() -> Option<PathBuf> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../workspace/sample-layers");
    dir.join("face.png").is_file().then_some(dir)
}

/// The tight box `(x0, y0, x1, y1)` of pixels with alpha of at least 8.
fn alpha_box(img: &RgbaImage) -> (u32, u32, u32, u32) {
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
    for (x, y, p) in img.enumerate_pixels() {
        if p[3] >= 8 {
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x + 1);
            y1 = y1.max(y + 1);
        }
    }
    assert!(x0 < x1, "empty layer");
    (x0, y0, x1, y1)
}

/// A `cols x rows` grid mesh over canvas box `b`, sampling atlas rect
/// `(u0, v0)`.. of size `(us, vs)` (normalized).
fn grid(b: (u32, u32, u32, u32), cols: u16, rows: u16, uv: [f32; 4]) -> Mesh {
    let (x0, y0, x1, y1) = (b.0 as f32, b.1 as f32, b.2 as f32, b.3 as f32);
    let mut positions = Vec::new();
    let mut uvs = Vec::new();
    for r in 0..=rows {
        for c in 0..=cols {
            let (s, t) = (f32::from(c) / f32::from(cols), f32::from(r) / f32::from(rows));
            positions.push([x0 + (x1 - x0) * s, y0 + (y1 - y0) * t]);
            uvs.push([uv[0] + uv[2] * s, uv[1] + uv[3] * t]);
        }
    }
    let stride = cols + 1;
    let mut indices = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            let i = r * stride + c;
            indices.extend([i, i + 1, i + stride, i + stride, i + 1, i + stride + 1]);
        }
    }
    Mesh { texture: 0, positions, uvs, indices }
}

#[test]
fn a_hand_built_model_from_real_layers_validates_round_trips_and_evaluates() {
    let Some(dir) = sample_dir() else {
        eprintln!("skipped: no sample layers at workspace/sample-layers");
        return;
    };
    let layers = LayerSet::load_dir(&dir).expect("sample layers load");
    let face = layers.get(Role::Face).expect("face layer");
    let eye = layers.get(Role::Eye(Side::Left)).expect("eye_L layer");
    let fb = alpha_box(face);
    let eb = alpha_box(eye);
    eprintln!("canvas {}x{}, face box {fb:?}, eye_L box {eb:?}", layers.width(), layers.height());
    // The character's left eye is on the viewer's right half of the face.
    assert!(eb.0 > (fb.0 + fb.2) / 2);

    // Atlas: the two crops side by side on one page.
    let (fw, fh) = (fb.2 - fb.0, fb.3 - fb.1);
    let (ew, eh) = (eb.2 - eb.0, eb.3 - eb.1);
    let mut page = RgbaImage::new(fw + ew, fh.max(eh));
    imageops::replace(&mut page, &imageops::crop_imm(face, fb.0, fb.1, fw, fh).to_image(), 0, 0);
    imageops::replace(&mut page, &imageops::crop_imm(eye, eb.0, eb.1, ew, eh).to_image(), i64::from(fw), 0);
    let (pw, ph) = (page.width() as f32, page.height() as f32);

    let mut model = Model::new("sample", layers.width(), layers.height());
    for id in [param::ANGLE_X, param::ANGLE_Y, param::EYE_L_OPEN] {
        model.parameters.push(param::standard(id).unwrap().to_parameter());
    }
    model.textures.push(Texture::from_image(&page).unwrap());

    // The turn: a 4x4 warp over the face, padded, that slides 0.12 of the
    // face height on AngleX and 0.1 on AngleY (a 3 x 3 grid of keys).
    let pad = 16.0;
    let mut warp = WarpDeformer {
        id: "face_turn".to_owned(),
        parent: None,
        rect: Rect {
            x: fb.0 as f32 - pad,
            y: fb.1 as f32 - pad,
            width: fw as f32 + 2.0 * pad,
            height: fh as f32 + 2.0 * pad,
        },
        cols: 4,
        rows: 4,
        morphs: Vec::new(),
    };
    let slide = 0.12 * fh as f32;
    let mut keys = Vec::new();
    for ay in [-30.0f32, 0.0, 30.0] {
        for ax in [-30.0f32, 0.0, 30.0] {
            keys.push(MorphKey {
                offsets: vec![[ax / 30.0 * slide, -ay / 30.0 * slide]; warp.point_count()],
                opacity: None,
            });
        }
    }
    let stops = vec![-30.0, 0.0, 30.0];
    warp.morphs.push(Morph {
        axes: vec![
            Axis { param: param::ANGLE_X.to_owned(), stops: stops.clone() },
            Axis { param: param::ANGLE_Y.to_owned(), stops },
        ],
        keys,
    });
    model.deformers.push(Deformer::Warp(warp));

    let face_mesh = grid(fb, 6, 6, [0.0, 0.0, fw as f32 / pw, fh as f32 / ph]);
    let mut eye_mesh = grid(eb, 4, 2, [fw as f32 / pw, 0.0, ew as f32 / pw, eh as f32 / ph]);
    // The eye's crop ends at the page's right edge; keep rounding inside 0..=1.
    eye_mesh.uvs.iter_mut().for_each(|uv| *uv = [uv[0].min(1.0), uv[1].min(1.0)]);
    // Blink: fold every vertex onto the crease, 0.6 of the way down the eye.
    let crease = eb.1 as f32 + 0.6 * eh as f32;
    let shut: Vec<[f32; 2]> = eye_mesh.positions.iter().map(|p| [0.0, crease - p[1]]).collect();
    let eye_part = Part {
        id: "eye_L".to_owned(),
        parent: Some("face_turn".to_owned()),
        mesh: eye_mesh,
        opacity: 1.0,
        morphs: vec![Morph {
            axes: vec![Axis { param: param::EYE_L_OPEN.to_owned(), stops: vec![0.0, 1.0] }],
            keys: vec![MorphKey { offsets: shut, opacity: None }, MorphKey::default()],
        }],
        clip: Vec::new(),
    };
    model.parts.push(Part {
        id: "face".to_owned(),
        parent: Some("face_turn".to_owned()),
        mesh: face_mesh,
        opacity: 1.0,
        morphs: Vec::new(),
        clip: Vec::new(),
    });
    model.parts.push(eye_part);

    model.validate().expect("valid model");
    let json = model.to_json().unwrap();
    eprintln!("model JSON: {} KiB", json.len() / 1024);
    let back = Model::from_json(&json).unwrap();
    assert_eq!(back, model);
    assert_eq!(back.textures[0].decode().unwrap(), page);

    let rig = Rig::new(back).unwrap();
    let mut params = rig.params();
    params.set_id(param::EYE_L_OPEN, 0.0);
    params.set_id(param::ANGLE_X, 30.0);
    let frame = rig.evaluate(&params);
    let eye_pose = &frame.part(1).positions;
    // Shut: one line at the crease, slid right by the turn.
    for p in eye_pose {
        assert!((p[1] - crease).abs() < 1e-2, "{p:?}");
    }
    let x_rest = rig.mesh(1).positions[0][0];
    assert!((eye_pose[0][0] - (x_rest + slide)).abs() < 1e-2);

    // The puppet runs a few seconds of idle on it without trouble.
    let mut puppet = Puppet::new(model, 1).unwrap();
    for _ in 0..300 {
        let frame = puppet.update(1.0 / 60.0);
        assert!(frame.parts().iter().all(|p| { p.positions.iter().all(|v| v[0].is_finite() && v[1].is_finite()) }));
    }
}

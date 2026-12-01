//! Format tests: JSON round trips, parse errors and every validation rule.

use image::{Rgba, RgbaImage};
use vts_model::{
    Axis, Blend, Deformer, Expression, ExpressionParam, InputMode, Mesh, Model, ModelError, Morph, MorphKey, Part,
    PhysicsInput, PhysicsOutput, PhysicsRig, Rect, RotationDeformer, RotationKey, RotationMorph, Texture, WarpDeformer,
    param,
};

fn quad(x: f32, y: f32, w: f32, h: f32) -> Mesh {
    Mesh {
        texture: 0,
        positions: vec![[x, y], [x + w, y], [x, y + h], [x + w, y + h]],
        uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        indices: vec![0, 1, 2, 2, 1, 3],
    }
}

fn part(id: &str, mesh: Mesh) -> Part {
    Part { id: id.to_owned(), parent: None, mesh, opacity: 1.0, morphs: Vec::new(), clip: Vec::new() }
}

fn axis(param: &str, stops: &[f32]) -> Axis {
    Axis { param: param.to_owned(), stops: stops.to_vec() }
}

fn offsets(n: usize, d: [f32; 2]) -> MorphKey {
    MorphKey { offsets: vec![d; n], opacity: None }
}

/// A small model that uses every feature of the format.
fn sample() -> Model {
    let mut m = Model::new("sample", 64, 48);
    m.generator = Some("vts-model tests".to_owned());
    for id in [param::ANGLE_X, param::ANGLE_Z, param::EYE_L_OPEN, param::MOUTH_OPEN, param::HAIR_FRONT, param::CHEEK] {
        m.parameters.push(param::standard(id).unwrap().to_parameter());
    }
    let mut page = RgbaImage::new(4, 4);
    page.put_pixel(1, 1, Rgba([255, 200, 180, 255]));
    m.textures.push(Texture::from_image(&page).unwrap());

    m.deformers.push(Deformer::Rotation(RotationDeformer {
        id: "head".to_owned(),
        parent: None,
        pivot: [32.0, 40.0],
        morphs: vec![RotationMorph {
            axes: vec![axis(param::ANGLE_Z, &[-30.0, 30.0])],
            keys: vec![
                RotationKey { angle: -10.0, ..RotationKey::default() },
                RotationKey { angle: 10.0, offset: [1.0, 0.0], scale: 1.0 },
            ],
        }],
    }));
    m.deformers.push(Deformer::Warp(WarpDeformer {
        id: "face_turn".to_owned(),
        parent: Some("head".to_owned()),
        rect: Rect { x: 8.0, y: 4.0, width: 48.0, height: 40.0 },
        cols: 2,
        rows: 1,
        morphs: vec![Morph {
            axes: vec![axis(param::ANGLE_X, &[-30.0, 0.0, 30.0])],
            keys: vec![offsets(6, [-3.0, 0.0]), MorphKey::default(), offsets(6, [3.0, 0.0])],
        }],
    }));

    let mut face = part("face", quad(16.0, 8.0, 32.0, 32.0));
    face.parent = Some("face_turn".to_owned());
    let mut eye = part("eye_L", quad(34.0, 20.0, 8.0, 4.0));
    eye.parent = Some("face_turn".to_owned());
    eye.morphs.push(Morph {
        axes: vec![axis(param::EYE_L_OPEN, &[0.0, 1.0])],
        keys: vec![
            MorphKey { offsets: vec![[0.0, 2.0], [0.0, 2.0], [0.0, -2.0], [0.0, -2.0]], opacity: None },
            MorphKey::default(),
        ],
    });
    let mut iris = part("iris_L", quad(36.0, 20.0, 4.0, 4.0));
    iris.parent = Some("face_turn".to_owned());
    iris.clip = vec!["eye_L".to_owned()];
    let mut blush = part("blush_L", quad(36.0, 28.0, 6.0, 3.0));
    blush.morphs.push(Morph {
        axes: vec![axis(param::CHEEK, &[0.0, 1.0])],
        keys: vec![
            MorphKey { offsets: Vec::new(), opacity: Some(0.0) },
            MorphKey { offsets: Vec::new(), opacity: Some(1.0) },
        ],
    });
    blush.opacity = 0.9;
    let mut hair = part("hair_front", quad(12.0, 2.0, 40.0, 14.0));
    hair.morphs.push(Morph {
        axes: vec![axis(param::HAIR_FRONT, &[-1.0, 1.0]), axis(param::ANGLE_X, &[-30.0, 30.0])],
        keys: vec![offsets(4, [-2.0, 0.0]), offsets(4, [2.0, 0.0]), offsets(4, [-1.0, 0.0]), offsets(4, [1.0, 0.0])],
    });
    m.parts = vec![face, blush, eye, iris, hair];

    m.physics.push(PhysicsRig {
        id: "hair_front".to_owned(),
        inputs: vec![
            PhysicsInput { param: param::ANGLE_X.to_owned(), weight: 1.0, mode: InputMode::Lag },
            PhysicsInput { param: param::ANGLE_Z.to_owned(), weight: 0.5, mode: InputMode::Follow },
        ],
        output: PhysicsOutput { param: param::HAIR_FRONT.to_owned(), scale: 0.7 },
        mass: 1.0,
        stiffness: 77.0,
        damping: 7.0,
    });
    m.expressions.push(Expression {
        id: "smile".to_owned(),
        description: "a soft smile".to_owned(),
        fade_in: 0.3,
        fade_out: 0.5,
        params: vec![
            ExpressionParam { param: param::CHEEK.to_owned(), value: 0.6, blend: Blend::Overwrite },
            ExpressionParam { param: param::EYE_L_OPEN.to_owned(), value: 0.8, blend: Blend::Multiply },
        ],
    });
    m
}

/// The issues `model` raises, as `path: message` strings.
fn issues(model: &Model) -> Vec<String> {
    match model.validate() {
        Ok(()) => Vec::new(),
        Err(e) => e.issues().iter().map(ToString::to_string).collect(),
    }
}

#[track_caller]
fn assert_issue(model: &Model, expected: &str) {
    let found = issues(model);
    assert!(found.iter().any(|i| i == expected), "expected {expected:?} in {found:#?}");
}

#[test]
fn sample_is_valid_and_round_trips_through_json() {
    let m = sample();
    assert_eq!(issues(&m), Vec::<String>::new());
    let json = m.to_json().unwrap();
    let back = Model::from_json(&json).unwrap();
    assert_eq!(back, m);
    assert_eq!(Model::from_slice(json.as_bytes()).unwrap(), m);
}

#[test]
fn defaults_are_omitted_and_restored() {
    let json = sample().to_json().unwrap();
    // Defaults are not written: follow mode, add blend, opacity 1, scale 1.
    assert!(!json.contains("\"follow\""));
    assert!(!json.contains("\"add\""));
    assert!(!json.contains("\"scale\":1.0"));
    let back = Model::from_json(&json).unwrap();
    assert_eq!(back.parts[0].opacity, 1.0);
    assert_eq!(back.parts[1].opacity, 0.9);
}

#[test]
fn saves_and_loads_a_file() {
    let path = std::env::temp_dir().join(format!("vts-model-{}.vts.json", std::process::id()));
    let m = sample();
    m.save(&path).unwrap();
    let back = Model::load(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(back, m);
    let missing = Model::load(&path).unwrap_err();
    assert!(matches!(missing, ModelError::Io { .. }), "{missing}");
}

#[test]
fn refuses_to_save_an_invalid_model() {
    let mut m = sample();
    m.parts[0].mesh.indices[0] = 9;
    assert!(matches!(m.to_json(), Err(ModelError::Invalid(_))));
}

fn parse_error(json: &str) -> String {
    match Model::from_json(json) {
        Err(ModelError::Parse(msg)) => msg,
        other => panic!("expected a parse error, got {other:?}"),
    }
}

#[test]
fn parse_errors_name_the_path() {
    let mut v: serde_json::Value = serde_json::from_str(&sample().to_json().unwrap()).unwrap();
    v["parts"][2]["mesh"]["indices"][1] = serde_json::json!("seven");
    let msg = parse_error(&v.to_string());
    assert!(msg.starts_with("parts[2].mesh.indices[1]: invalid type"), "{msg}");

    let mut v: serde_json::Value = serde_json::from_str(&sample().to_json().unwrap()).unwrap();
    v["deformers"][1]["warp"]["colz"] = serde_json::json!(3);
    let msg = parse_error(&v.to_string());
    assert!(msg.starts_with("deformers[1].warp.colz: unknown field `colz`"), "{msg}");

    let mut v: serde_json::Value = serde_json::from_str(&sample().to_json().unwrap()).unwrap();
    v["deformers"][0] = serde_json::json!({"bend": {}});
    let msg = parse_error(&v.to_string());
    assert!(msg.starts_with("deformers[0]: unknown variant `bend`"), "{msg}");

    let msg = parse_error("{\"format\": \"vts-model\"");
    assert!(msg.contains("EOF"), "{msg}");
    let msg = parse_error(&format!("{} trailing", sample().to_json().unwrap()));
    assert!(msg.contains("trailing"), "{msg}");
}

#[test]
fn rejects_another_format_or_version() {
    let mut m = sample();
    m.format = "iki".to_owned();
    m.version = 2;
    assert_issue(&m, "format: expected \"vts-model\", found \"iki\"");
    assert_issue(&m, "version: unsupported version 2 (this build reads version 1)");
}

#[test]
fn a_newer_version_or_a_foreign_file_says_so_before_any_unknown_field() {
    let value = || -> serde_json::Value { serde_json::from_str(&sample().to_json().unwrap()).unwrap() };
    let error = |v: &serde_json::Value| {
        let text = v.to_string();
        let err = Model::from_json(&text).unwrap_err();
        assert!(matches!(err, ModelError::Invalid(_)), "{err:?}");
        assert_eq!(Model::from_slice(text.as_bytes()).unwrap_err().to_string(), err.to_string());
        err.to_string()
    };
    // Version 2 adds fields: report the version, not the first new field.
    let mut v = value();
    v["version"] = serde_json::json!(2);
    v["parts"][0]["tint"] = serde_json::json!([1, 0, 0]);
    v["blend_shapes"] = serde_json::json!([]);
    assert_eq!(error(&v), "invalid model: version: unsupported version 2 (this build reads version 1)");
    // Another format: report the format, whatever its version and fields.
    v["format"] = serde_json::json!("iki");
    assert_eq!(error(&v), "invalid model: format: expected \"vts-model\", found \"iki\"");
    v["format"] = serde_json::json!(7);
    assert_eq!(error(&v), "invalid model: format: expected \"vts-model\", found 7");
    // A file with no format at all, such as a Live2D model3.json.
    let live2d = serde_json::json!({"Version": 3, "FileReferences": {"Moc": "mika.moc3", "Textures": ["mika.png"]}});
    assert_eq!(error(&live2d), "invalid model: format: missing; expected \"vts-model\" (not a vts-model file)");

    // Version 1 with an unknown field still names the field.
    let mut v = value();
    v["parts"][0]["tint"] = serde_json::json!([1, 0, 0]);
    assert!(parse_error(&v.to_string()).starts_with("parts[0].tint: unknown field `tint`"));
    // A version that is not an integer is a type error at its path.
    let mut v = value();
    v["version"] = serde_json::json!("2");
    assert!(parse_error(&v.to_string()).starts_with("version: invalid type: string"));
    // Malformed JSON keeps its syntax error.
    assert!(parse_error("{\"format\": \"iki\",").contains("EOF"));
}

#[test]
fn rejects_an_empty_canvas() {
    let mut m = sample();
    m.canvas.width = 0;
    assert_issue(&m, "canvas.width: 0 is outside 1..=16384");
}

#[test]
fn rejects_bad_parameters() {
    let mut m = sample();
    m.parameters[1].id = m.parameters[0].id.clone();
    m.parameters[2].default = 2.0;
    m.parameters[3].min = 1.0;
    m.parameters[4].id = " ".to_owned();
    m.parameters[5].max = f32::NAN;
    assert_issue(&m, "parameters[1].id: duplicate parameter id \"ParamAngleX\" (first at parameters[0])");
    assert_issue(&m, "parameters[2].default: 2 is outside 0..=1");
    assert_issue(&m, "parameters[3]: min 1 is not below max 1");
    assert_issue(&m, "parameters[4].id: must not be blank");
    assert_issue(&m, "parameters[5]: min, max and default must be finite and within ±1e6");
}

#[test]
fn rejects_textures_that_do_not_match_their_png() {
    let mut m = sample();
    m.textures[0].width = 8;
    m.textures.push(Texture { width: 1, height: 1, png: b"nope".to_vec() });
    assert_issue(&m, "textures[0].png: the PNG is 4x4 px, but the texture says 8x4 px");
    assert_issue(&m, "textures[1].png: not a PNG file");

    // A header claiming a page no GPU allocates, consistent with the texture.
    let mut m = sample();
    let side = 1u32 << 20;
    let mut png = m.textures[0].png.clone();
    png[16..20].copy_from_slice(&side.to_be_bytes());
    png[20..24].copy_from_slice(&side.to_be_bytes());
    m.textures.push(Texture { width: side, height: side, png });
    assert_eq!(issues(&m), vec!["textures[1]: 1048576x1048576 px; each side needs 1..=16384"]);
    m.textures[1].width = 16_384;
    m.textures[1].height = 16_384;
    let png = &mut m.textures[1].png;
    png[16..20].copy_from_slice(&16_384u32.to_be_bytes());
    png[20..24].copy_from_slice(&16_384u32.to_be_bytes());
    assert_eq!(issues(&m), Vec::<String>::new());
}

/// The model the task's example error comes from: part 3 has 14 vertices.
#[test]
fn reports_an_index_out_of_range_with_its_path() {
    let mut m = sample();
    let mesh = &mut m.parts[3].mesh;
    mesh.positions = (0..14).map(|i| [i as f32, (i % 2) as f32]).collect();
    mesh.uvs = vec![[0.5, 0.5]; 14];
    mesh.indices = (0..12).map(|i| i as u16).chain([40, 1, 2]).collect();
    m.parts[3].morphs.clear();
    assert_eq!(issues(&m), vec!["parts[3].mesh.indices[12]: index 40 out of range (14 vertices)"]);
    let err = m.validate().unwrap_err();
    assert_eq!(err.to_string(), "invalid model: parts[3].mesh.indices[12]: index 40 out of range (14 vertices)");
}

#[test]
fn rejects_malformed_meshes() {
    let mut m = sample();
    m.parts[0].mesh.texture = 2;
    m.parts[1].mesh.uvs.pop();
    m.parts[2].mesh.indices.pop();
    m.parts[3].mesh.positions[1] = [f32::INFINITY, 0.0];
    m.parts[4].mesh.uvs[2] = [1.5, 0.0];
    assert_issue(&m, "parts[0].mesh.texture: texture 2 out of range (1 textures)");
    assert_issue(&m, "parts[1].mesh.uvs: 3 UVs for 4 vertices");
    assert_issue(&m, "parts[2].mesh.indices: length 5 is not a multiple of 3");
    assert_issue(&m, "parts[3].mesh.positions[1]: not finite");
    assert_issue(&m, "parts[4].mesh.uvs[2]: [1.5, 0.0] is outside 0..=1");

    let mut m = sample();
    m.parts[0].mesh.positions.truncate(2);
    m.parts[0].mesh.uvs.truncate(2);
    m.parts[1].mesh.indices.clear();
    assert_issue(&m, "parts[0].mesh.positions: a mesh needs at least 3 vertices, found 2");
    assert_issue(&m, "parts[1].mesh.indices: a mesh needs at least one triangle");
}

#[test]
fn rejects_bad_part_references_and_opacity() {
    let mut m = sample();
    m.parts[0].id = "eye_L".to_owned();
    m.parts[1].parent = Some("neck".to_owned());
    m.parts[1].opacity = 1.5;
    assert_issue(&m, "parts[2].id: duplicate part id \"eye_L\" (first at parts[0])");
    assert_issue(&m, "parts[1].parent: unknown deformer \"neck\"");
    assert_issue(&m, "parts[1].opacity: 1.5 is outside 0..=1");
}

#[test]
fn rejects_bad_clip_masks() {
    let mut m = sample();
    m.parts[0].clip = vec!["face".to_owned()];
    m.parts[1].clip = vec!["iris_L".to_owned()];
    m.parts[3].clip = vec!["eye_L".to_owned(), "nose".to_owned(), "eye_L".to_owned()];
    assert_issue(&m, "parts[0].clip[0]: a part cannot clip itself");
    assert_issue(&m, "parts[1].clip[0]: mask \"iris_L\" is itself clipped; masks do not nest");
    assert_issue(&m, "parts[3].clip[1]: unknown part \"nose\"");
    assert_issue(&m, "parts[3].clip[2]: duplicate mask \"eye_L\"");
}

#[test]
fn rejects_bad_morph_axes() {
    let mut m = sample();
    m.parts[2].morphs[0].axes[0].param = "ParamNope".to_owned();
    m.parts[4].morphs[0].axes[1].param = param::HAIR_FRONT.to_owned();
    m.parts[1].morphs[0].axes[0].stops = vec![1.0, 1.0];
    assert_issue(&m, "parts[2].morphs[0].axes[0].param: unknown parameter \"ParamNope\"");
    assert_issue(&m, "parts[4].morphs[0].axes[1].param: parameter \"ParamHairFront\" drives two axes");
    assert_issue(&m, "parts[1].morphs[0].axes[0].stops[1]: 1 is not above the previous stop 1");

    let mut m = sample();
    m.parts[2].morphs[0].axes.clear();
    m.parts[1].morphs[0].axes[0].stops = vec![0.0];
    m.parts[4].morphs[0].axes.push(axis(param::ANGLE_Z, &[0.0, 1.0]));
    assert_issue(&m, "parts[2].morphs[0].axes: a morph has 1 to 2 axes, found 0");
    assert_issue(&m, "parts[1].morphs[0].axes[0].stops: an axis needs 2..=64 stops, found 1");
    assert_issue(&m, "parts[4].morphs[0].axes: a morph has 1 to 2 axes, found 3");
}

#[test]
fn rejects_bad_morph_keys() {
    let mut m = sample();
    m.parts[4].morphs[0].keys.pop();
    m.parts[2].morphs[0].keys[0].offsets.pop();
    m.parts[2].morphs[0].keys[0].offsets[1] = [0.0, f32::NAN];
    m.parts[1].morphs[0].keys[1].opacity = Some(-0.1);
    assert_issue(&m, "parts[4].morphs[0].keys: expected 4 keys (one per combination of stops), found 3");
    assert_issue(&m, "parts[2].morphs[0].keys[0].offsets: 3 offsets, but the mesh has 4 vertices");
    assert_issue(&m, "parts[2].morphs[0].keys[0].offsets[1]: not finite");
    assert_issue(&m, "parts[1].morphs[0].keys[1].opacity: -0.1 is outside 0..=1");
}

#[test]
fn rejects_bad_deformers() {
    let mut m = sample();
    // The warp's parent after it, and a warp key with opacity and too few offsets.
    m.deformers.swap(0, 1);
    let Deformer::Warp(w) = &mut m.deformers[0] else { unreachable!() };
    w.morphs[0].keys[0].opacity = Some(0.5);
    w.morphs[0].keys[2].offsets.pop();
    w.rect.width = 0.0;
    assert_issue(&m, "deformers[0].warp.parent: \"head\" must come before this deformer");
    assert_issue(&m, "deformers[0].warp.morphs[0].keys[0].opacity: only part morphs carry opacity");
    assert_issue(&m, "deformers[0].warp.morphs[0].keys[2].offsets: 5 offsets, but the lattice has 6 control points");
    assert_issue(&m, "deformers[0].warp.rect: must be finite, within ±1e6 and at least 1 px wide and high");

    let mut m = sample();
    let Deformer::Rotation(r) = &mut m.deformers[0] else { unreachable!() };
    r.parent = Some("head".to_owned());
    r.pivot[1] = f32::NAN;
    r.morphs[0].keys[1].scale = 0.0;
    let Deformer::Warp(w) = &mut m.deformers[1] else { unreachable!() };
    w.id = "head".to_owned();
    w.cols = 0;
    assert_issue(&m, "deformers[0].rotation.parent: \"head\" must come before this deformer");
    assert_issue(&m, "deformers[0].rotation.pivot: not finite");
    assert_issue(&m, "deformers[0].rotation.morphs[0].keys[1].scale: 0 is not a positive number");
    assert_issue(&m, "deformers[1].warp.id: duplicate deformer id \"head\" (first at deformers[0])");
    assert_issue(&m, "deformers[1].warp: 0 x 1 cells; each side needs 1..=256");
}

#[test]
fn rejects_bad_physics() {
    let mut m = sample();
    let mut second = m.physics[0].clone();
    second.id = "hair_front".to_owned();
    second.inputs[1].param = param::ANGLE_X.to_owned();
    second.inputs[0].weight = f32::INFINITY;
    second.mass = 0.0;
    m.physics.push(second);
    assert_issue(&m, "physics[1].id: duplicate physics rig id \"hair_front\" (first at physics[0])");
    assert_issue(&m, "physics[1].inputs[1].param: parameter \"ParamAngleX\" is already an input");
    assert_issue(&m, "physics[1].inputs[0].weight: not finite");
    assert_issue(&m, "physics[1].output.param: \"ParamHairFront\" is already driven by physics[0]");
    assert_issue(&m, "physics[1].mass: 0 is not a positive number");

    let mut m = sample();
    m.physics[0].output.param = param::ANGLE_Z.to_owned();
    m.physics[0].stiffness = 10_000.0;
    m.physics[0].damping = 100.0;
    assert_issue(&m, "physics[0].output.param: \"ParamAngleZ\" is also an input of this rig");
    assert_issue(&m, "physics[0].stiffness: natural frequency 100.0/s exceeds 60/s; lower stiffness or raise mass");
    assert_issue(&m, "physics[0].damping: damping rate 100.0/s exceeds 60/s; lower damping or raise mass");

    let mut m = sample();
    m.physics[0].inputs.clear();
    m.physics[0].damping = -1.0;
    assert_issue(&m, "physics[0].inputs: a rig needs at least one input");
    assert_issue(&m, "physics[0].damping: -1 is negative, not finite or beyond ±1e6");
}

#[test]
fn rejects_bad_expressions() {
    let mut m = sample();
    let mut copy = m.expressions[0].clone();
    copy.fade_in = -1.0;
    copy.params[1].param = param::CHEEK.to_owned();
    copy.params[0].value = f32::NAN;
    m.expressions.push(copy);
    m.expressions.push(Expression {
        id: String::new(),
        description: String::new(),
        fade_in: 0.0,
        fade_out: 0.0,
        params: vec![ExpressionParam { param: "ParamNope".to_owned(), value: 1.0, blend: Blend::Add }],
    });
    m.expressions[0].params.clear();
    assert_issue(&m, "expressions[0].params: an expression sets at least one parameter");
    assert_issue(&m, "expressions[1].id: duplicate expression id \"smile\" (first at expressions[0])");
    assert_issue(&m, "expressions[1].fade_in: -1 is negative, not finite or beyond ±1e6");
    assert_issue(&m, "expressions[1].params[1].param: parameter \"ParamCheek\" is set twice");
    assert_issue(&m, "expressions[1].params[0].value: not finite");
    assert_issue(&m, "expressions[2].id: must not be blank");
    assert_issue(&m, "expressions[2].params[0].param: unknown parameter \"ParamNope\"");
}

#[test]
fn counts_further_issues_in_the_message_and_caps_them() {
    let mut m = sample();
    m.parts[0].opacity = 2.0;
    m.parts[1].opacity = 2.0;
    m.parts[2].opacity = 2.0;
    let err = m.validate().unwrap_err();
    assert_eq!(err.issues().len(), 3);
    assert_eq!(err.to_string(), "invalid model: parts[0].opacity: 2 is outside 0..=1 (and 2 more issues)");

    let mut m = sample();
    for i in 0..200 {
        let mut p = m.parts[0].clone();
        p.mesh.texture = 7;
        p.id = format!("extra{i}");
        m.parts.push(p);
    }
    assert_eq!(m.validate().unwrap_err().issues().len(), 64);
}

#[test]
fn rejects_numbers_too_large_to_compute_with() {
    let mut m = sample();
    m.parameters[0].max = 1e30;
    m.parts[0].mesh.positions[0] = [2e6, 0.0];
    m.parts[2].morphs[0].keys[0].offsets[0] = [0.0, -5e6];
    m.parts[2].morphs[0].axes[0].stops = (0..65).map(|i| i as f32).collect();
    let Deformer::Warp(w) = &mut m.deformers[1] else { unreachable!() };
    w.cols = 300;
    w.rect.height = 0.5;
    m.physics[0].output.scale = 1e9;
    m.expressions[0].params[0].value = -1e7;
    assert_issue(&m, "parameters[0]: min, max and default must be finite and within ±1e6");
    assert_issue(&m, "parts[0].mesh.positions[0]: beyond ±1e6");
    assert_issue(&m, "parts[2].morphs[0].keys[0].offsets[0]: beyond ±1e6");
    assert_issue(&m, "parts[2].morphs[0].axes[0].stops: an axis needs 2..=64 stops, found 65");
    assert_issue(&m, "deformers[1].warp: 300 x 1 cells; each side needs 1..=256");
    assert_issue(&m, "deformers[1].warp.rect: must be finite, within ±1e6 and at least 1 px wide and high");
    assert_issue(&m, "physics[0].output.scale: beyond ±1e6");
    assert_issue(&m, "expressions[0].params[0].value: beyond ±1e6");
}

#[test]
fn model_lookups_find_by_id() {
    let m = sample();
    assert_eq!(m.part("iris_L").map(|p| p.clip.len()), Some(1));
    assert_eq!(m.deformer("face_turn").and_then(Deformer::parent), Some("head"));
    assert_eq!(m.parameter(param::EYE_L_OPEN).map(|p| p.default), Some(1.0));
    assert!(m.part("nose").is_none());
}

#[test]
fn warp_rest_points_tile_the_rect() {
    let Deformer::Warp(w) = &sample().deformers[1] else { unreachable!() };
    assert_eq!(w.point_count(), 6);
    assert_eq!(w.rest_point(0, 0), [8.0, 4.0]);
    assert_eq!(w.rest_point(1, 0), [32.0, 4.0]);
    assert_eq!(w.rest_point(2, 1), [56.0, 44.0]);
}

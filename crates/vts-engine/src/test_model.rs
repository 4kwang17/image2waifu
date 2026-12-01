//! Small models for the engine's unit tests.

use image::RgbaImage;
use vts_model::{
    Axis, Blend, Expression, ExpressionParam, InputMode, Mesh, Model, Morph, MorphKey, Part, PhysicsInput,
    PhysicsOutput, PhysicsRig, Texture, param,
};

use crate::{ParamStore, Rig};

pub fn axis(param: &str, stops: &[f32]) -> Axis {
    Axis { param: param.to_owned(), stops: stops.to_vec() }
}

pub fn quad(x: f32, y: f32, w: f32, h: f32) -> Mesh {
    Mesh {
        texture: 0,
        positions: vec![[x, y], [x + w, y], [x, y + h], [x + w, y + h]],
        uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        indices: vec![0, 1, 2, 2, 1, 3],
    }
}

pub fn part(id: &str, mesh: Mesh) -> Part {
    Part { id: id.to_owned(), parent: None, mesh, opacity: 1.0, morphs: Vec::new(), clip: Vec::new() }
}

/// A uniform offset for each of `n` points.
pub fn shift(n: usize, d: [f32; 2]) -> MorphKey {
    MorphKey { offsets: vec![d; n], opacity: None }
}

/// A model with the given standard parameters and one 2x2 texture page.
pub fn base_model(params: &[&str]) -> Model {
    let mut m = Model::new("test", 100, 100);
    m.parameters = params.iter().map(|id| param::standard(id).expect("standard id").to_parameter()).collect();
    m.textures.push(Texture::from_image(&RgbaImage::new(2, 2)).expect("encode"));
    m
}

pub fn standard_params() -> ParamStore {
    let params: Vec<_> = param::STANDARD.iter().map(|s| s.to_parameter()).collect();
    ParamStore::new(&params)
}

pub fn param_index(rig: &Rig, id: &str) -> usize {
    rig.params().index(id).expect("parameter")
}

fn hair_physics(mode: InputMode) -> PhysicsRig {
    PhysicsRig {
        id: "hair".to_owned(),
        inputs: vec![PhysicsInput { param: param::ANGLE_X.to_owned(), weight: 1.0, mode }],
        output: PhysicsOutput { param: param::HAIR_FRONT.to_owned(), scale: 0.5 },
        mass: 1.0,
        stiffness: 77.0,
        damping: 7.0,
    }
}

/// One quad swayed by `HairFront`, which a spring drives from `AngleX`.
pub fn hair_model(mode: InputMode) -> Rig {
    let mut m = base_model(&[param::ANGLE_X, param::HAIR_FRONT]);
    let mut hair = part("hair", quad(10.0, 10.0, 20.0, 40.0));
    hair.morphs.push(Morph {
        axes: vec![axis(param::HAIR_FRONT, &[-1.0, 1.0])],
        keys: vec![shift(4, [-8.0, 0.0]), shift(4, [8.0, 0.0])],
    });
    m.parts.push(hair);
    m.physics.push(hair_physics(mode));
    Rig::new(m).expect("valid hair model")
}

pub fn expression_rig() -> Rig {
    let mut m = base_model(&[param::MOUTH_FORM, param::EYE_L_OPEN, param::CHEEK, param::ANGLE_Y]);
    m.parts.push(part("face", quad(0.0, 0.0, 10.0, 10.0)));
    let p = |id: &str, value, blend| ExpressionParam { param: id.to_owned(), value, blend };
    m.expressions = vec![
        Expression {
            id: "smile".to_owned(),
            description: "smiles".to_owned(),
            fade_in: 0.5,
            fade_out: 0.2,
            params: vec![p(param::MOUTH_FORM, 1.0, Blend::Overwrite), p(param::EYE_L_OPEN, 0.5, Blend::Multiply)],
        },
        Expression {
            id: "blush".to_owned(),
            description: String::new(),
            fade_in: 0.0,
            fade_out: 0.0,
            params: vec![p(param::CHEEK, 1.0, Blend::Overwrite)],
        },
        Expression {
            id: "look_up".to_owned(),
            description: String::new(),
            fade_in: 0.1,
            fade_out: 0.1,
            params: vec![p(param::ANGLE_Y, 10.0, Blend::Add)],
        },
    ];
    Rig::new(m).expect("valid expression model")
}

/// A hair quad on physics, every idle parameter, and an expression.
pub fn puppet_model() -> Model {
    let mut m = base_model(&[
        param::ANGLE_X,
        param::ANGLE_Y,
        param::ANGLE_Z,
        param::EYE_L_OPEN,
        param::EYE_R_OPEN,
        param::EYE_BALL_X,
        param::EYE_BALL_Y,
        param::BREATH,
        param::MOUTH_OPEN,
        param::MOUTH_FORM,
        param::HAIR_FRONT,
        param::AMBIENT_SWAY,
    ]);
    let mut hair = part("hair", quad(10.0, 10.0, 20.0, 40.0));
    hair.morphs.push(Morph {
        axes: vec![axis(param::HAIR_FRONT, &[-1.0, 1.0])],
        keys: vec![shift(4, [-8.0, 0.0]), shift(4, [8.0, 0.0])],
    });
    hair.morphs.push(Morph {
        axes: vec![axis(param::ANGLE_X, &[-30.0, 30.0]), axis(param::ANGLE_Y, &[-30.0, 30.0])],
        keys: vec![shift(4, [-3.0, 2.0]), shift(4, [3.0, 2.0]), shift(4, [-3.0, -2.0]), shift(4, [3.0, -2.0])],
    });
    m.parts.push(hair);
    let mut physics = hair_physics(InputMode::Lag);
    physics.inputs.push(PhysicsInput { param: param::AMBIENT_SWAY.to_owned(), weight: 0.25, mode: InputMode::Follow });
    m.physics.push(physics);
    m.expressions.push(Expression {
        id: "open_mouth".to_owned(),
        description: String::new(),
        fade_in: 0.1,
        fade_out: 0.1,
        params: vec![ExpressionParam { param: param::MOUTH_OPEN.to_owned(), value: 1.0, blend: Blend::Overwrite }],
    });
    m
}

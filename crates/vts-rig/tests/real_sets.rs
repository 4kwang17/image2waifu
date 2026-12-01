//! Rigs the real layer sets (`workspace/sample-layers`, `workspace/silver-layers`,
//! gitignored) and checks the model at every corner of its parameter box.
//! Each set is skipped with a message when absent.

use std::path::PathBuf;

use vts_engine::{Puppet, Rig};
use vts_layers::LayerSet;
use vts_model::{Model, param};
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

/// Rigs the set and checks it; `expected` are the starts of the warnings it
/// must give, and it may give no others.
fn check(name: &str, expected: &[&str]) {
    let Some(set) = layers(name) else { return };
    let Rigged { model, report } = vts_rig::rig(&set, &Options::default()).expect("the set rigs");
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
        }
    }
    eprintln!("{name}: {poses} corner poses evaluated");

    // A puppet runs idle, expressions and lip-sync on it.
    let mut puppet = Puppet::new(model, 11).unwrap();
    for (i, id) in ["smile", "sad", "angry", "surprised", "shy", "eyes_closed"].iter().cycle().take(6).enumerate() {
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
    // beside the hair, so nothing is left to warn about.
    check("sample-layers", &[]);
}

#[test]
fn the_silver_set_rigs_cleanly() {
    // The mapper turned See-through's skin disc back into the picture's soft
    // nose shading, which still spans 0.16 hh at alpha 128.
    check("silver-layers", &["nose: its box is"]);
}

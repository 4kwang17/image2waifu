//! Hair physics rigs (`docs/design/rig.md` 3.7): one spring per hair
//! family, driven by the head's turn and roll and the body's twist and lean
//! (lagging) and the idle's ambient sway; a split lock's lower link is a
//! second spring following the first (a two-link pendulum on the engine's
//! one-dimensional springs, which step in model order).
//!
//! Ported from Iki's `packages/editor/src/auto-rig/generate.ts` (the
//! `hairSway` / `hairBackSway` physics rigs and their springs).

use std::collections::BTreeSet;

use vts_model::{InputMode, PhysicsInput, PhysicsOutput, PhysicsRig};

use crate::profile::SPRINGS;

/// The rigs whose output the model declares, with the inputs it declares
/// (a rig left with none is dropped).
pub(crate) fn rigs(declared: &BTreeSet<&str>) -> Vec<PhysicsRig> {
    SPRINGS
        .iter()
        .filter(|s| declared.contains(s.output) && s.inputs.iter().any(|(p, ..)| declared.contains(p)))
        .map(|s| PhysicsRig {
            id: s.id.to_owned(),
            inputs: s
                .inputs
                .iter()
                .filter(|(p, ..)| declared.contains(p))
                .map(|&(param, weight, lag)| PhysicsInput {
                    param: param.to_owned(),
                    weight,
                    mode: if lag { InputMode::Lag } else { InputMode::Follow },
                })
                .collect(),
            output: PhysicsOutput { param: s.output.to_owned(), scale: s.scale },
            mass: s.mass,
            stiffness: s.stiffness,
            damping: s.damping,
        })
        .collect()
}

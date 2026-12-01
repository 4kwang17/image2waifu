//! The fold check (`docs/design/rig.md` 3.9): evaluate the model at the
//! corners of its parameter box, the hair's sways out of phase and seeded
//! random poses inside it, and report triangles whose signed area flips or
//! collapses below `FOLD_COLLAPSE` of rest. Diagnostic only.
//!
//! Ported from Iki's `packages/engine/src/folds.ts` (`foldPoses`,
//! `checkFolds`): the same poses (rest, each parameter alone at its ends,
//! the angle corners crossed with the eyes and the mouth) and the same
//! area-ratio test, on our engine's evaluated frames.

use std::collections::{BTreeMap, BTreeSet};

use vts_engine::{ParamStore, Rig};
use vts_layers::Side;
use vts_model::param;

use crate::geom::doubled_area;
use crate::motions::eye_open_param;
use crate::parts::Closes;
use crate::profile::{FOLD_COLLAPSE, FOLD_MIN_AREA};

/// What the fold check found.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct FoldCheck {
    pub poses: usize,
    /// One line per part with unexpected folds.
    pub folds: Vec<String>,
}

/// A pose: parameter indices and values; every other parameter rests.
type Pose = Vec<(usize, f32)>;

/// Crossed corner by corner: the head and body angles, the eyes, the mouth
/// (open, and its form: a smile while lip-syncing) and the breath (which
/// stacks on the body's motions).
const CORNER_GROUPS: [&str; 11] = [
    param::ANGLE_X,
    param::ANGLE_Y,
    param::ANGLE_Z,
    param::BODY_ANGLE_X,
    param::BODY_ANGLE_Y,
    param::BODY_ANGLE_Z,
    param::EYE_L_OPEN,
    param::EYE_R_OPEN,
    param::MOUTH_OPEN,
    param::MOUTH_FORM,
    param::BREATH,
];
/// The faces a puppet makes while it turns: the eyes' opening and smile with
/// the mouth's opening, form and width (a laugh, a vowel over a smile).
const FACE_CORNERS: [&str; 9] = [
    param::ANGLE_X,
    param::ANGLE_Y,
    param::EYE_L_OPEN,
    param::EYE_R_OPEN,
    crate::profile::EYE_L_SMILE,
    crate::profile::EYE_R_SMILE,
    param::MOUTH_OPEN,
    param::MOUTH_FORM,
    crate::profile::MOUTH_WIDTH,
];
/// The features' own motions crossed with the head's turn and nod: the
/// brows' rise and tilt and the gaze.
const FEATURE_CORNERS: [&str; 8] = [
    param::ANGLE_X,
    param::ANGLE_Y,
    param::BROW_L_Y,
    param::BROW_R_Y,
    param::BROW_L_ANGLE,
    param::BROW_R_ANGLE,
    param::EYE_BALL_X,
    param::EYE_BALL_Y,
];
/// The hair's sways as physics drives them: each spring on its own, so any
/// two can swing opposite ways (the bangs at 1.4 Hz against a lock at
/// 1 Hz), and a split lock's two links as one group whose lower link lags
/// the upper and can whip past it, so each link takes its min, rest and max
/// independently.
const SWAY_GROUPS: [&[&str]; 5] = [
    &[param::HAIR_FRONT],
    &[param::HAIR_SIDE],
    &[param::HAIR_BACK],
    &[crate::profile::HAIR_SIDE_L, crate::profile::HAIR_SIDE_L2],
    &[crate::profile::HAIR_SIDE_R, crate::profile::HAIR_SIDE_R2],
];
/// Random poses over the whole parameter box, from a fixed seed (so a
/// re-rig reports the same).
const RANDOM_POSES: usize = 512;
const RANDOM_SEED: u64 = 0x5eed_f01d;
/// What every sign pattern of the sway groups is crossed with: the head's
/// turn and roll at their min, rest and max (the springs' main inputs).
const SWAY_PATTERN_AXES: [&str; 2] = [param::ANGLE_X, param::ANGLE_Z];
/// What the hair's sways stack on, on hair cut by the frame above all.
const SWAY_CORNERS: [&str; 7] = [
    param::ANGLE_X,
    param::ANGLE_Y,
    param::ANGLE_Z,
    param::BODY_ANGLE_X,
    param::BODY_ANGLE_Y,
    param::BODY_ANGLE_Z,
    param::BREATH,
];

/// The poses checked: rest; each parameter alone at its min and max; every
/// min/max corner of the head angles, body angles, eyes, mouth (open and
/// form) and breath; every corner of the head's turn and nod with the eyes'
/// opening and smile and the mouth's opening, form and width, and with the
/// brows and the gaze; the corners of the head and body angles and the
/// breath with every hair sway at its min, then its max; every pattern of
/// the sway groups (each link at its min, rest or max), crossed with the
/// head's turn and roll at their min, rest and max; and `RANDOM_POSES`
/// seeded random poses over the whole box.
pub(crate) fn poses(params: &ParamStore) -> Vec<Pose> {
    let infos = params.infos();
    let ends = |i: usize| [infos[i].min, infos[i].max];
    let declared = |ids: &[&str]| -> Vec<usize> { ids.iter().filter_map(|id| params.index(id)).collect() };
    let expand = |corners: Vec<Pose>, group: &[usize]| -> Vec<Pose> {
        corners
            .into_iter()
            .flat_map(|pose| {
                [0, 1].map(|end| {
                    let mut next = pose.clone();
                    next.extend(group.iter().map(|&i| (i, ends(i)[end])));
                    next
                })
            })
            .collect()
    };
    let mut out: Vec<Pose> = vec![Vec::new()];
    for i in 0..infos.len() {
        out.extend(ends(i).map(|v| vec![(i, v)]));
    }
    let mut corners = vec![Vec::new()];
    for i in declared(&CORNER_GROUPS) {
        corners = expand(corners, &[i]);
    }
    out.extend(corners);
    let mut faces = vec![Vec::new()];
    for i in declared(&FACE_CORNERS) {
        faces = expand(faces, &[i]);
    }
    out.extend(faces);
    let mut features = vec![Vec::new()];
    for i in declared(&FEATURE_CORNERS) {
        features = expand(features, &[i]);
    }
    out.extend(features);
    // Every hair sway: the standard ones and the split locks' links.
    let sways: Vec<usize> = (0..infos.len()).filter(|&i| infos[i].id.starts_with("ParamHair")).collect();
    if !sways.is_empty() {
        let mut stacked = vec![Vec::new()];
        for i in declared(&SWAY_CORNERS) {
            stacked = expand(stacked, &[i]);
        }
        out.extend(expand(stacked, &sways));
    }
    // The sway groups' patterns: each declared link at its min, rest or max,
    // independently, on the head's turn and roll at theirs.
    let mut patterns: Vec<Pose> = vec![Vec::new()];
    for i in SWAY_GROUPS.iter().flat_map(|group| declared(group)).chain(declared(&SWAY_PATTERN_AXES)) {
        let info = &infos[i];
        patterns = patterns
            .into_iter()
            .flat_map(|pose| {
                [info.min, info.default, info.max].map(|v| {
                    let mut next = pose.clone();
                    if v != info.default {
                        next.push((i, v));
                    }
                    next
                })
            })
            .collect();
    }
    out.extend(patterns);
    // Seeded random poses over the whole box: physics and the idle drive
    // every parameter continuously and independently, so any gap in the
    // corners above would ship as a fold.
    let mut seed = RANDOM_SEED;
    for _ in 0..RANDOM_POSES {
        out.push(
            (0..infos.len())
                .map(|i| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let u = (seed >> 40) as f32 / (1u64 << 24) as f32;
                    (i, infos[i].min + u * (infos[i].max - infos[i].min))
                })
                .collect(),
        );
    }
    // Deduplicate by content, keeping the first.
    let mut seen = BTreeSet::new();
    out.retain(|pose| {
        let mut key: Vec<(usize, u32)> = pose.iter().map(|&(i, v)| (i, v.to_bits())).collect();
        key.sort_unstable();
        seen.insert(key)
    });
    out
}

fn pose_name(params: &ParamStore, pose: &Pose) -> String {
    if pose.is_empty() {
        return "rest".to_owned();
    }
    let mut parts: Vec<(usize, f32)> = pose.clone();
    parts.sort_by_key(|&(i, _)| i);
    parts.iter().map(|&(i, v)| format!("{}={v}", params.info(i).id)).collect::<Vec<_>>().join(" ")
}

/// The worst unexpected fold of one part so far.
struct Worst {
    ratio: f32,
    triangle: usize,
    pose: usize,
}

/// Runs the check. `closes[i]` says when part `i` closes by design.
pub(crate) fn fold_check(rig: &Rig, closes: &[Closes]) -> FoldCheck {
    let poses = poses(&rig.params());
    let defaults = rig.params();
    let rest = rig.evaluate(&defaults);
    let parts = rig.part_count();
    let triangles = |frame: &vts_engine::Frame, i: usize| -> Vec<f32> {
        let pos = frame.part(i).positions;
        let (tris, _) = rig.mesh(i).indices.as_chunks::<3>();
        tris.iter()
            .map(|t| doubled_area(pos[usize::from(t[0])], pos[usize::from(t[1])], pos[usize::from(t[2])]))
            .collect()
    };
    let rest_areas: Vec<Vec<f32>> = (0..parts).map(|i| triangles(&rest, i)).collect();
    let eye_index = |s: Side| defaults.index(eye_open_param(s));
    let mut flagged: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); parts];
    let mut worst: BTreeMap<usize, Worst> = BTreeMap::new();
    let mut frame = rig.new_frame();
    let mut store = rig.params();
    for (k, pose) in poses.iter().enumerate() {
        store.copy_from(&defaults);
        for &(i, v) in pose {
            store.set(i, v);
        }
        rig.evaluate_into(&store, &mut frame);
        for i in 0..parts {
            let expected = match closes[i] {
                Closes::Never => false,
                Closes::Always => true,
                Closes::WithEye(s) => eye_index(s).is_some_and(|e| store.get(e) < 1.0),
            };
            if expected {
                continue;
            }
            for (t, area) in triangles(&frame, i).into_iter().enumerate() {
                let r = rest_areas[i][t];
                if r.abs() < FOLD_MIN_AREA {
                    continue;
                }
                // A NaN ratio (the engine's frames are finite, so it cannot
                // arise; were it to) counts as the worst fold, not a pass.
                let ratio = match area / r {
                    r if r.is_nan() => f32::NEG_INFINITY,
                    r => r,
                };
                if ratio < FOLD_COLLAPSE {
                    flagged[i].insert(t);
                    if worst.get(&i).is_none_or(|w| ratio < w.ratio) {
                        worst.insert(i, Worst { ratio, triangle: t, pose: k });
                    }
                }
            }
        }
    }
    let folds = worst
        .iter()
        .map(|(&i, w)| {
            let kind = if w.ratio <= 0.0 { "flips" } else { "collapses" };
            format!(
                "{}: {} of {} triangles fold or collapse; worst, triangle {}, {kind} to {:.2} of its rest area at {}",
                rig.model().parts[i].id,
                flagged[i].len(),
                rest_areas[i].len(),
                w.triangle,
                w.ratio,
                pose_name(&defaults, &poses[w.pose])
            )
        })
        .collect();
    FoldCheck { poses: poses.len(), folds }
}

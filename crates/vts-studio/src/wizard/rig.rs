//! The rig step: rig the layers on a job, watch the puppet cycle the check
//! poses, read the report, adjust the rigger's options and redo.

use eframe::egui;
use vts_engine::Puppet;
use vts_model::param;
use vts_project::{Stage, Status};

use super::picture::empty_hint;
use super::{Intent, Open, common};
use crate::state::Studio;

/// A named set of parameter values; "left" and "right" are the viewer's.
pub type Pose = (&'static str, &'static [(&'static str, f32)]);

/// The check poses, in the order `vts render --sheet` draws them.
pub const POSES: [Pose; 14] = [
    ("neutral", &[]),
    ("eyes closed", &[(param::EYE_L_OPEN, 0.0), (param::EYE_R_OPEN, 0.0)]),
    ("mouth open", &[(param::MOUTH_OPEN, 1.0)]),
    ("smile", &[(param::MOUTH_FORM, 1.0)]),
    ("head turn left", &[(param::ANGLE_X, -30.0)]),
    ("head turn right", &[(param::ANGLE_X, 30.0)]),
    ("head down", &[(param::ANGLE_Y, -30.0)]),
    ("head up", &[(param::ANGLE_Y, 30.0)]),
    ("head tilt left", &[(param::ANGLE_Z, -30.0)]),
    ("head tilt right", &[(param::ANGLE_Z, 30.0)]),
    ("look left", &[(param::EYE_BALL_X, -1.0)]),
    ("look right", &[(param::EYE_BALL_X, 1.0)]),
    ("look up", &[(param::EYE_BALL_Y, 1.0)]),
    ("look down", &[(param::EYE_BALL_Y, -1.0)]),
];

/// Seconds each pose shows while cycling, easing in and out.
const POSE_SECONDS: f32 = 1.6;
const EASE_SECONDS: f32 = 0.35;

/// How the rig step moves the puppet.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Mode {
    /// Through every check pose the model has, one after another.
    #[default]
    Poses,
    /// Idle motion, as the viewer shows it.
    Idle,
    /// One check pose (an index into [`POSES`]), held.
    Hold(usize),
}

#[derive(Debug, Default)]
pub struct Preview {
    pub mode: Mode,
    clock: f32,
}

impl Preview {
    /// Starts the cycle from the first pose (a new model).
    pub fn restart(&mut self) {
        self.clock = 0.0;
    }

    /// Poses `puppet` for the frame `dt` seconds after the last, as `mode`
    /// says; returns the index of the check pose shown.
    pub fn apply(&mut self, puppet: &mut Puppet, mode: Mode, dt: f32) -> Option<usize> {
        let available: Vec<usize> =
            (0..POSES.len()).filter(|&i| POSES[i].1.iter().all(|(id, _)| puppet.base().index(id).is_some())).collect();
        puppet.set_idle_enabled(mode == Mode::Idle);
        let (index, weight) = match mode {
            Mode::Idle => {
                puppet.base_mut().reset();
                return None;
            }
            Mode::Hold(index) => (index, 1.0),
            Mode::Poses => {
                if dt.is_finite() {
                    self.clock += dt.clamp(0.0, 0.25);
                }
                let cycle = POSE_SECONDS * available.len().max(1) as f32;
                let t = self.clock.rem_euclid(cycle);
                let slot = ((t / POSE_SECONDS) as usize).min(available.len().saturating_sub(1));
                let local = t - slot as f32 * POSE_SECONDS;
                let ramp = (local.min(POSE_SECONDS - local) / EASE_SECONDS).clamp(0.0, 1.0);
                (available.get(slot).copied().unwrap_or(0), ramp * ramp * (3.0 - 2.0 * ramp))
            }
        };
        pose(puppet, index, weight);
        Some(index)
    }
}

/// Sets the puppet's base values to check pose `index`, `weight` of the
/// way from rest.
fn pose(puppet: &mut Puppet, index: usize, weight: f32) {
    let base = puppet.base_mut();
    base.reset();
    for &(id, value) in POSES.get(index).map_or(&[][..], |p| p.1) {
        if let Some(i) = base.index(id) {
            let rest = base.info(i).default;
            base.set(i, rest + (value - rest) * weight);
        }
    }
}

impl Open {
    pub(super) fn rig_side(&mut self, ui: &mut egui::Ui, intents: &mut Vec<Intent>) {
        common::stage_header(
            ui,
            self,
            Stage::Rig,
            "The layers rigged into a model: blink, gaze, lip-sync, head turn, breathing and hair physics, \
             measured from the layers' shapes.",
        );
        let can_run = self.project().can_run(Stage::Rig);
        if let Err(blocked) = &can_run {
            ui.colored_label(common::status_color(Status::Stale), blocked.to_string());
        }
        let idle = self.job.is_none() && can_run.is_ok();
        let rigged = self.project().record(Stage::Rig).output.is_some();

        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.strong("Adjust");
            let project_name = self.project().name.clone();
            let draft = &mut self.drafts.rig;
            egui::Grid::new("rig-options").num_columns(2).show(ui, |ui| {
                ui.label("Model name");
                let mut name = draft.name.clone().unwrap_or_default();
                if ui.add(egui::TextEdit::singleline(&mut name).hint_text(&project_name)).changed() {
                    draft.name = (!name.trim().is_empty()).then_some(name);
                }
                ui.end_row();
                ui.label("Texture scale");
                ui.add(egui::Slider::new(&mut draft.texture_scale, 0.25..=1.0).step_by(0.05).fixed_decimals(2))
                    .on_hover_text(
                        "The atlas's resolution relative to the layers: lower makes a lighter model for the web.",
                    );
                ui.end_row();
                ui.label("Fold check");
                ui.checkbox(&mut draft.check_folds, "look for folding triangles")
                    .on_hover_text("Poses the model through extreme angles and reports triangles that turn over.");
                ui.end_row();
            });
            let label = if rigged { "Redo the rig" } else { "Rig the layers" };
            if ui.add_enabled(idle, egui::Button::new(egui::RichText::new(label).strong())).clicked() {
                intents.push(Intent::Rig);
            }
            let mut applied = self.project().settings.rig.clone();
            applied.name = applied.name.filter(|n| !n.trim().is_empty());
            if rigged && applied != self.drafts.rig {
                ui.colored_label(common::status_color(Status::Ready), "Changed: redo the rig to apply.");
            }
        });

        if self.shown_model.is_some() {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.strong("Preview");
                ui.horizontal(|ui| {
                    let cycling = self.preview.mode != Mode::Idle;
                    if ui.radio(cycling, "Check poses").clicked() {
                        self.preview.mode = Mode::Poses;
                    }
                    if ui.radio(!cycling, "Idle motion").clicked() {
                        self.preview.mode = Mode::Idle;
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    for (i, (name, _)) in POSES.iter().enumerate() {
                        let held = self.preview.mode == Mode::Hold(i);
                        if ui.selectable_label(held, *name).on_hover_text("Click to hold this pose").clicked() {
                            self.preview.mode = if held { Mode::Poses } else { Mode::Hold(i) };
                        }
                    }
                });
            });
        }

        if let Some(report) = &self.rig {
            ui.add_space(4.0);
            ui.strong("Report");
            ui.weak(format!("{} parts on atlas pages {}", report.parts, report.pages.join(", ")));
            let stale = common::status_color(Status::Stale);
            common::notes(ui, "Warnings", &report.warnings, true, Some(stale));
            if report.fold_poses > 0 && report.folds.is_empty() {
                ui.label(format!("Fold check: nothing folds in {} poses.", report.fold_poses));
            }
            common::notes(ui, "Folds", &report.folds, true, Some(stale));
            common::notes(ui, "Added by the rigger", &report.added, true, None);
            common::notes(ui, "Left out", &report.dropped, false, None);
            let measured: Vec<String> = report.measurements.iter().map(|(k, v)| format!("{k}: {v:.1} px")).collect();
            common::notes(ui, "Measurements", &measured, false, None);
        }
        ui.separator();
        common::approve(ui, self, Stage::Rig, intents);
        common::feedback(ui, self, Stage::Rig, rigged.then_some("Save and rig again"), intents);
        common::history(ui, self, Stage::Rig);
    }

    /// The puppet, cycling the check poses (the rig step) or in idle motion
    /// (the finish step).
    pub(super) fn rig_central(&mut self, ui: &mut egui::Ui, studio: &mut Studio) {
        if !self.model_shown(studio) {
            let text = if self.project().can_run(Stage::Rig).is_ok() {
                "Rig the layers to see the puppet move."
            } else {
                "Approve the layers, then rig them."
            };
            return empty_hint(ui, self.job.is_some(), text);
        }
        let mode = if self.step == super::Step::Finish { Mode::Idle } else { self.preview.mode };
        let dt = ui.input(|i| i.stable_dt);
        let shown = studio.loaded.as_mut().and_then(|loaded| self.preview.apply(&mut loaded.puppet, mode, dt));
        let response = crate::app::puppet_view(studio, ui, egui::Sense::hover());
        if let Some(index) = shown {
            let at = response.rect.center_bottom() - egui::vec2(0.0, 24.0);
            let galley = ui.painter().layout_no_wrap(
                POSES[index].0.to_owned(),
                egui::FontId::proportional(18.0),
                egui::Color32::WHITE,
            );
            let rect = egui::Align2::CENTER_CENTER.anchor_size(at, galley.size()).expand2(egui::vec2(10.0, 4.0));
            ui.painter().rect_filled(rect, 6.0, egui::Color32::from_black_alpha(150));
            ui.painter().galley(rect.min + egui::vec2(10.0, 4.0), galley, egui::Color32::WHITE);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::tests::small_model;

    #[test]
    fn the_poses_match_the_check_sheet_and_cycle_with_easing() {
        let mut puppet = Puppet::new(small_model(), 1).unwrap();
        let mut preview = Preview::default();
        let mut seen = Vec::new();
        for _ in 0..200 {
            if let Some(i) = preview.apply(&mut puppet, Mode::Poses, 0.1)
                && seen.last() != Some(&i)
            {
                seen.push(i);
            }
        }
        assert!(!puppet.idle_enabled(), "cycling poses turns idle motion off");
        let names: Vec<&str> = seen.iter().map(|&i| POSES[i].0).collect();
        // The small model has one eye parameter and no AngleY or AngleZ:
        // the poses that need them are left out.
        assert_eq!(names[..5], ["neutral", "mouth open", "smile", "head turn left", "head turn right"], "{names:?}");
        assert!(!names.contains(&"eyes closed") && !names.contains(&"head down"), "{names:?}");

        preview.restart();
        // Frames are at most 0.25 s apart; halfway into the second pose's ease.
        for _ in 0..71 {
            preview.apply(&mut puppet, Mode::Poses, 0.025);
        }
        let half = puppet.base().get_id(param::MOUTH_OPEN).unwrap();
        assert!((0.3..0.7).contains(&half), "easing in: {half}");
        preview.apply(&mut puppet, Mode::Hold(4), 0.0);
        assert_eq!(puppet.base().get_id(param::ANGLE_X), Some(-30.0));
        assert_eq!(puppet.base().get_id(param::MOUTH_OPEN), Some(0.0), "a held pose starts from rest");
        assert_eq!(preview.apply(&mut puppet, Mode::Idle, 0.1), None);
        assert!(puppet.idle_enabled());
        assert_eq!(puppet.base().get_id(param::ANGLE_X), Some(0.0));
    }
}

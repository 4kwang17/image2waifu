//! The rig step: rig the layers on a job, watch the puppet cycle the check
//! poses, read the report, adjust the rigger's options and redo.

use eframe::egui;
use vts_project::{Stage, Status};

use super::picture::empty_hint;
use super::{Intent, Open, common};
use crate::poses::{Mode, POSES};
use crate::state::Studio;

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

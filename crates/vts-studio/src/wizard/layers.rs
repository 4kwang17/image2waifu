//! The layers step: import See-through output or a layer set (or run the
//! layer split command), then check the composite and each layer.

use eframe::egui;
use vts_project::{Stage, Status};

use super::images::{self, FULL_UV};
use super::picture::empty_hint;
use super::{Intent, Open, common};

/// An example layer split command, for See-through checked out next to the
/// user's projects with its own Python environment.
const EXAMPLE_COMMAND: &str = "cd ~/see-through && .venv/bin/python inference/scripts/inference_psd_quantized.py \
                               --srcp {picture} --save_dir {out}";

impl Open {
    pub(super) fn layers_side(&mut self, ui: &mut egui::Ui, intents: &mut Vec<Intent>) {
        common::stage_header(
            ui,
            self,
            Stage::Layers,
            "The picture split into role-named layers (face, eyes, mouth, hair, …), each painted in where the \
             others hide it, on a bust-cropped canvas.",
        );
        let can_run = self.project().can_run(Stage::Layers);
        if let Err(blocked) = &can_run {
            ui.colored_label(common::status_color(Status::Stale), blocked.to_string());
        }
        let idle = self.job.is_none() && can_run.is_ok();

        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.strong("Import");
            if ui
                .add_enabled(idle, egui::Button::new("Import See-through output or a layer folder…"))
                .on_hover_text(
                    "See-through output (face.png, eyewhite.png, …) is mapped onto roles as `vts layers \
                     from-seethrough` does; a folder of <role>.png layers is taken as it is.",
                )
                .clicked()
            {
                intents.push(Intent::ChooseLayerFolder);
            }
            ui.horizontal(|ui| {
                ui.label("Canvas width");
                ui.add(egui::DragValue::new(&mut self.drafts.layer_width).range(256..=4096).suffix(" px"))
                    .on_hover_text("The width See-through output is scaled to; a layer set keeps its own size.");
            });
            if let Some(source) = self.project().settings.layers.source.clone() {
                ui.horizontal_wrapped(|ui| {
                    ui.weak(format!("Last import: {source}"));
                    if ui.add_enabled(idle, egui::Button::new("Import again")).clicked() {
                        intents.push(Intent::ImportAgain);
                    }
                });
            }
            ui.weak("Or drop the folder onto the window.");
        });

        egui::CollapsingHeader::new("Run the layer split (external command)").show(ui, |ui| {
            ui.label(
                "A temporary bridge until the layer split runs inside the app: a command you set up runs the \
                 See-through layer split on the picture. Nothing runs until you set it up and press Run.",
            );
            ui.add(
                egui::TextEdit::multiline(&mut self.drafts.command)
                    .code_editor()
                    .desired_rows(3)
                    .desired_width(f32::INFINITY)
                    .hint_text(EXAMPLE_COMMAND),
            );
            ui.weak(format!(
                "{{picture}} becomes the picture's path and {{out}} the output folder ({}); the command runs in \
                 the project folder through the system shell. It is kept in your settings, not in the project.",
                self.dir.layout().seethrough_dir().display()
            ));
            ui.horizontal(|ui| {
                let has_command = !self.drafts.command.trim().is_empty();
                // Saving an empty command removes it from the settings.
                let changed = self.drafts.command.trim() != self.drafts.saved_command;
                if ui.add_enabled(changed, egui::Button::new("Save")).clicked() {
                    intents.push(Intent::SaveCommand);
                }
                if ui.add_enabled(has_command && idle, egui::Button::new("Run")).clicked() {
                    intents.push(Intent::SaveCommand);
                    intents.push(Intent::RunLayerCommand);
                }
            });
        });

        if let Some(view) = &mut self.layers {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.strong(format!("Layers ({})", view.layers.len()));
                ui.weak(format!("{} × {} px", view.canvas[0], view.canvas[1]));
                if ui.small_button("All").clicked() {
                    view.layers.iter_mut().for_each(|l| l.visible = true);
                }
                if ui.small_button("None").clicked() {
                    view.layers.iter_mut().for_each(|l| l.visible = false);
                }
            });
            if !view.missing.is_empty() {
                ui.colored_label(
                    ui.visuals().error_fg_color,
                    format!("Missing required layers: {}. The rig needs them.", view.missing.join(", ")),
                );
            }
            egui::Grid::new("layers").num_columns(2).spacing([8.0, 2.0]).striped(true).show(ui, |ui| {
                // Front to back, as layer panels list them.
                for layer in view.layers.iter_mut().rev() {
                    // The part on a light tile, so dark lines show too.
                    let (slot, _) = ui.allocate_exact_size(egui::vec2(40.0, 40.0), egui::Sense::hover());
                    ui.painter().rect_filled(slot, 4.0, egui::Color32::from_gray(176));
                    let rect = images::fit_rect(slot.shrink(3.0), layer.thumb.size_vec2());
                    ui.painter().image(layer.thumb.id(), rect, FULL_UV, egui::Color32::WHITE);
                    ui.checkbox(&mut layer.visible, &layer.role);
                    ui.end_row();
                }
            });
            let notes = &view.notes;
            if notes.mapped {
                ui.add_space(4.0);
                ui.strong("Mapping notes");
                common::notes(ui, "Dropped (not in the picture)", &notes.dropped, true, None);
                common::notes(ui, "Cleaned", &notes.cleaned, false, None);
                common::notes(ui, "Skipped tags", &notes.skipped, false, None);
                common::notes(ui, "Merged", &notes.merged, false, None);
            }
        }
        ui.separator();
        common::approve(ui, self, Stage::Layers, intents);
        let redo = self.project().settings.layers.source.is_some().then_some("Save and import again");
        common::feedback(ui, self, Stage::Layers, redo, intents);
        common::history(ui, self, Stage::Layers);
    }

    pub(super) fn layers_central(&mut self, ui: &mut egui::Ui, checker: &egui::TextureHandle) {
        let Some(view) = &self.layers else {
            let text = "Import the layers (See-through output or a layer folder), or run the layer split.";
            return empty_hint(ui, self.job.is_some(), text);
        };
        let area = ui.available_rect_before_wrap();
        ui.allocate_rect(area, egui::Sense::hover());
        let canvas = egui::vec2(view.canvas[0] as f32, view.canvas[1] as f32);
        let rect = images::fit_rect(area.shrink(8.0), canvas);
        let painter = ui.painter_at(area);
        images::paint_checker(&painter, checker, rect, 10.0);
        // Back to front: the order the layer set paints them in.
        for layer in view.layers.iter().filter(|l| l.visible) {
            painter.image(layer.texture.id(), rect, FULL_UV, egui::Color32::WHITE);
        }
        let shown = view.layers.iter().filter(|l| l.visible).count();
        if shown < view.layers.len() {
            painter.text(
                area.left_top() + egui::vec2(12.0, 10.0),
                egui::Align2::LEFT_TOP,
                format!("{shown} of {} layers shown", view.layers.len()),
                egui::FontId::proportional(14.0),
                ui.visuals().text_color(),
            );
        }
    }
}

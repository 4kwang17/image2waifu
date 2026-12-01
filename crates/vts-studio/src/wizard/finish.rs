//! The finish step: where every stage stands, saving the project, and
//! opening the model in the viewer or as a desktop companion.

use eframe::egui;
use vts_project::{Stage, Status, format_time};

use super::{Intent, Open, Step, common};

impl Open {
    pub(super) fn finish_side(&mut self, ui: &mut egui::Ui, intents: &mut Vec<Intent>) {
        ui.heading("Finish");
        let project = self.project();
        let done = project.next_stage().is_none();
        ui.label(if done {
            "Every step is approved."
        } else {
            "Steps still to check are listed below; the model can be opened as soon as it is rigged."
        });
        ui.add_space(4.0);
        egui::Grid::new("finish-summary").num_columns(3).striped(true).spacing([10.0, 6.0]).show(ui, |ui| {
            for stage in Stage::ALL {
                let status = project.status(stage);
                if ui.link(stage.label()).clicked() {
                    intents.push(Intent::Go(Step::of(stage)));
                }
                common::chip(ui, status);
                match &project.record(stage).output {
                    Some(output) => ui.weak(format_time(output.at)),
                    None => ui.weak("—"),
                };
                ui.end_row();
            }
        });
        ui.add_space(8.0);
        let has_model = project.status(Stage::Rig) != Status::Pending;
        ui.horizontal_wrapped(|ui| {
            if ui.button("Save project").on_hover_text("project.json is also saved after every change").clicked() {
                intents.push(Intent::Save);
            }
            let shown = self.shown_model.is_some();
            if ui.add_enabled(has_model && shown, egui::Button::new("Open in the viewer")).clicked() {
                intents.push(Intent::Viewer);
            }
            if ui.add_enabled(has_model && shown, egui::Button::new("Companion mode")).clicked() {
                intents.push(Intent::Companion);
            }
        });
        if !has_model {
            ui.weak("Rig the layers first: there is no model to open yet.");
        }
        ui.add_space(8.0);
        egui::CollapsingHeader::new("Files").show(ui, |ui| {
            let layout = self.dir.layout();
            for path in [
                layout.project_file(),
                layout.layers_dir(),
                layout.model(),
                layout.persona(),
                layout.voice(),
                layout.voice_clip(),
            ] {
                let present = path.exists();
                let text = path.display().to_string();
                if present {
                    ui.label(text)
                } else {
                    ui.weak(format!("{text} (not yet)"))
                };
            }
        });
    }
}

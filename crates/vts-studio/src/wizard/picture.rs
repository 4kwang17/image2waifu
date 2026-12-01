//! The picture step: choose the character's picture and check it.

use eframe::egui;
use vts_project::{Stage, Status};

use super::images::{self, FULL_UV};
use super::{Intent, Open, common};

impl Open {
    pub(super) fn picture_side(&mut self, ui: &mut egui::Ui, intents: &mut Vec<Intent>) {
        common::stage_header(
            ui,
            self,
            Stage::Picture,
            "One character, facing the front, with the whole head in view. Use only pictures you have the rights to.",
        );
        let has_picture = self.project().picture.is_some();
        let label = if has_picture { "Choose another picture…" } else { "Choose a picture…" };
        if ui.add_enabled(self.job.is_none(), egui::Button::new(label)).clicked() {
            intents.push(Intent::ChoosePicture);
        }
        ui.weak("Or drop a PNG, JPEG or WebP file onto the window.");
        if let (Some(view), Some(name)) = (&self.picture, &self.project().picture) {
            ui.add_space(6.0);
            egui::Grid::new("picture-info").num_columns(2).show(ui, |ui| {
                ui.weak("Size");
                ui.label(format!("{} × {} px", view.size[0], view.size[1]));
                ui.end_row();
                ui.weak("File");
                ui.label(format!("{name}, {:.1} MB", view.bytes as f64 / 1e6));
                ui.end_row();
            });
            if view.size[0].min(view.size[1]) < 512 {
                ui.colored_label(
                    common::status_color(Status::Stale),
                    "This picture is small: the layers will be blurry. 1000 px or more on each side works best.",
                );
            }
        }
        let built: Vec<&str> = Stage::Picture
            .downstream()
            .into_iter()
            .filter(|s| self.project().record(*s).output.is_some())
            .map(|s| s.label())
            .collect();
        if has_picture && !built.is_empty() {
            ui.weak(format!("A new picture makes {} stale.", built.join(", ")));
        }
        ui.separator();
        common::approve(ui, self, Stage::Picture, intents);
        ui.add_space(6.0);
        common::history(ui, self, Stage::Picture);
    }

    pub(super) fn picture_central(&mut self, ui: &mut egui::Ui, checker: &egui::TextureHandle) {
        match &self.picture {
            Some(view) => {
                let size = egui::vec2(view.size[0] as f32, view.size[1] as f32);
                show_image(ui, checker, view.texture.id(), size);
            }
            None => empty_hint(ui, self.job.is_some(), "Choose the character's picture, or drop it here."),
        }
    }
}

/// `texture` fitted into the rest of `ui`, over a checkerboard.
pub fn show_image(ui: &mut egui::Ui, checker: &egui::TextureHandle, texture: egui::TextureId, size: egui::Vec2) {
    let area = ui.available_rect_before_wrap();
    ui.allocate_rect(area, egui::Sense::hover());
    let rect = images::fit_rect(area.shrink(8.0), size);
    let painter = ui.painter_at(area);
    images::paint_checker(&painter, checker, rect, 10.0);
    painter.image(texture, rect, FULL_UV, egui::Color32::WHITE);
}

/// A centred hint where a step's result will be: a spinner while it loads.
pub fn empty_hint(ui: &mut egui::Ui, loading: bool, text: &str) {
    ui.centered_and_justified(|ui| {
        if loading {
            ui.spinner();
        } else {
            ui.label(egui::RichText::new(text).size(18.0).weak());
        }
    });
}

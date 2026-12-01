//! The persona step: the LLM server (kept in the user's settings, the key
//! never in the project), a character card drafted from the picture by a
//! vision model, the card editor, one field rewritten from feedback, and
//! the approval (`docs/design/app.md` 3.2).

use eframe::egui;
use vts_persona::Language;
use vts_persona::card::schema::{SECTIONS, Schema, card_schema};
use vts_persona::llm::Provider;
use vts_project::{Stage, Status};

use super::card::Editor;
use super::images::FULL_UV;
use super::picture::empty_hint;
use super::{Intent, Open, common};

/// Picture width beside the card.
const PICTURE_WIDTH: f32 = 220.0;

impl Open {
    pub(super) fn persona_side(&mut self, ui: &mut egui::Ui, intents: &mut Vec<Intent>) {
        common::stage_header(
            ui,
            self,
            Stage::Persona,
            "A character card drafted from the picture by a vision LLM: name, personality, and how the character \
             speaks Korean (반말 / 존댓말, sentence endings) and Japanese (一人称, 語尾), and what the voice sounds like.",
        );
        let can_run = self.project().can_run(Stage::Persona);
        if let Err(blocked) = &can_run {
            ui.colored_label(common::status_color(Status::Stale), blocked.to_string());
        }
        let idle = self.job.is_none() && can_run.is_ok();
        self.llm_settings(ui, intents);
        ui.add_space(4.0);

        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.strong("Draft");
            let drafts = &mut self.drafts;
            egui::Grid::new("persona-hints").num_columns(2).show(ui, |ui| {
                ui.label("Name");
                ui.add(
                    egui::TextEdit::singleline(&mut drafts.persona.name)
                        .hint_text("any script; empty: the LLM names her"),
                );
                ui.end_row();
                ui.label("Vibe");
                ui.add(
                    egui::TextEdit::multiline(&mut drafts.persona.vibe)
                        .desired_rows(2)
                        .hint_text("in your own words, e.g. calm, a little shy, loves the night sky"),
                );
                ui.end_row();
                ui.label("Usual language");
                ui.horizontal(|ui| {
                    ui.radio_value(&mut drafts.persona.language, Language::Korean, "한국어");
                    ui.radio_value(&mut drafts.persona.language, Language::Japanese, "日本語");
                });
                ui.end_row();
            });
            let pending = self.dir.project().pending_feedback(Stage::Persona).len();
            if pending > 0 {
                ui.weak(format!("The draft takes your {pending} feedback note(s) into account."));
            }
            let drafted = self.project().record(Stage::Persona).output.is_some();
            let label = if drafted { "Draft again" } else { "Draft the card" };
            if ui
                .add_enabled(idle, egui::Button::new(egui::RichText::new(label).strong()))
                .on_hover_text("The model reads the picture; a 2B model on a GPU takes about half a minute.")
                .clicked()
            {
                intents.push(Intent::DraftCard);
            }
        });
        ui.add_space(4.0);

        let saved = self.persona.editor.as_ref().is_some_and(|e| e.fingerprint.is_some() && !e.dirty());
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.strong("Rewrite one part");
            ui.weak("The LLM rewrites only this part from your words; the rest stays as it is.");
            let path = &mut self.drafts.persona.rewrite_path;
            ui.horizontal(|ui| {
                let label = ui.label("Part");
                egui::ComboBox::from_id_salt("rewrite-path")
                    .width(ui.available_width() - 8.0)
                    .selected_text(if path.is_empty() { "choose a part…".to_owned() } else { path.clone() })
                    .show_ui(ui, |ui| {
                        for option in rewrite_paths() {
                            ui.selectable_value(path, option.clone(), option);
                        }
                    })
                    .response
                    .labelled_by(label.id);
            });
            ui.add(
                egui::TextEdit::multiline(&mut self.drafts.persona.rewrite_feedback)
                    .desired_rows(2)
                    .desired_width(f32::INFINITY)
                    .hint_text("what should change, e.g. 더 장난스럽게 / make the voice lower"),
            );
            let ready =
                !self.drafts.persona.rewrite_path.is_empty() && !self.drafts.persona.rewrite_feedback.trim().is_empty();
            if ui.add_enabled(idle && saved && ready, egui::Button::new("Rewrite")).clicked() {
                intents.push(Intent::RewriteCard);
            }
            match &self.persona.editor {
                // The LLM rewrites the saved card (`vts persona refine` also
                // takes an unfinished one).
                Some(editor) if editor.fingerprint.is_none() => {
                    ui.weak("Fix the draft's problems in the editor and save it; then a part can be rewritten.");
                }
                Some(_) if !saved => {
                    ui.weak("Save or discard your edits first.");
                }
                _ => {}
            }
        });
        ui.separator();
        common::approve(ui, self, Stage::Persona, intents);
        if self.persona.editor.as_ref().is_some_and(Editor::dirty) {
            ui.weak("Approving takes the saved card, not unsaved edits.");
        }
        common::feedback(ui, self, Stage::Persona, Some("Draft again with it"), intents);
        common::history(ui, self, Stage::Persona);
    }

    /// The LLM server: a preset, the address, the model, the key.
    fn llm_settings(&mut self, ui: &mut egui::Ui, intents: &mut Vec<Intent>) {
        let configured = !self.drafts.llm.base_url.trim().is_empty() && !self.drafts.llm.model.trim().is_empty();
        egui::CollapsingHeader::new("LLM server").default_open(!configured).show(ui, |ui| {
            let llm = &mut self.drafts.llm;
            ui.horizontal(|ui| {
                ui.weak("Preset");
                for provider in Provider::ALL {
                    if ui.small_button(provider.id()).clicked() {
                        llm.base_url = provider.default_base_url().to_owned();
                        llm.api_key_env = provider.api_key_env().unwrap_or_default().to_owned();
                    }
                }
            });
            egui::Grid::new("llm-settings").num_columns(2).show(ui, |ui| {
                ui.label("Address");
                ui.add(egui::TextEdit::singleline(&mut llm.base_url).hint_text("http://localhost:11434/v1"));
                ui.end_row();
                let label = ui.label("Model");
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut llm.model).hint_text("a vision model").desired_width(150.0))
                        .labelled_by(label.id);
                    if !self.persona.models.is_empty() {
                        egui::ComboBox::from_id_salt("llm-models")
                            .selected_text("▾")
                            .width(30.0)
                            .show_ui(ui, |ui| {
                                for model in &self.persona.models {
                                    ui.selectable_value(&mut llm.model, model.clone(), model);
                                }
                            })
                            .response
                            .labelled_by(label.id);
                    }
                });
                ui.end_row();
                ui.label("Key variable");
                ui.add(egui::TextEdit::singleline(&mut llm.api_key_env).hint_text("e.g. OPENROUTER_API_KEY"))
                    .on_hover_text("The environment variable that holds the API key; empty for a local server.");
                ui.end_row();
                ui.label("or the key");
                ui.add(
                    egui::TextEdit::singleline(&mut self.drafts.api_key)
                        .password(true)
                        .hint_text("kept for this session only"),
                );
                ui.end_row();
            });
            ui.horizontal(|ui| {
                if ui.add_enabled(self.job.is_none(), egui::Button::new("List models")).clicked() {
                    intents.push(Intent::ListModels);
                }
                if ui
                    .button("Save settings")
                    .on_hover_text("In your own settings, never in the project; a typed key is not saved.")
                    .clicked()
                {
                    intents.push(Intent::SaveLlmSettings);
                }
            });
        });
    }

    pub(super) fn persona_central(
        &mut self,
        ui: &mut egui::Ui,
        checker: &egui::TextureHandle,
        intents: &mut Vec<Intent>,
    ) {
        let picture = self.picture.as_ref().map(|p| (p.texture.id(), egui::vec2(p.size[0] as f32, p.size[1] as f32)));
        let Some(editor) = &mut self.persona.editor else {
            match picture {
                Some((texture, size)) => {
                    ui.horizontal_top(|ui| {
                        thumbnail(ui, checker, texture, size);
                        ui.vertical(|ui| {
                            ui.add_space(20.0);
                            ui.label(
                                egui::RichText::new(
                                    "Draft the card from this picture with the LLM server on the right.",
                                )
                                .size(16.0)
                                .weak(),
                            );
                        });
                    });
                }
                None => empty_hint(ui, self.job.is_some(), "The persona step reads the approved picture."),
            }
            return;
        };
        let mut save = false;
        let mut discard = false;
        ui.horizontal(|ui| {
            let name = editor.value["name"]["ko"].as_str().unwrap_or_default().to_owned();
            let ja = editor.value["name"]["ja"].as_str().unwrap_or_default().to_owned();
            ui.heading(if ja.is_empty() { name } else { format!("{name} · {ja}") });
            if editor.issues.is_empty() {
                ui.colored_label(common::status_color(Status::Approved), "✔ follows the card's rules");
            } else {
                ui.colored_label(
                    common::status_color(Status::Stale),
                    format!("⚠ {} problem(s) to fix before it can be saved", editor.issues.len()),
                );
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let dirty = editor.dirty();
                if ui.add_enabled(dirty, egui::Button::new("Discard edits")).clicked() {
                    discard = true;
                }
                let can_save = dirty && editor.issues.is_empty();
                let label = if editor.fingerprint.is_none() { "Save the card" } else { "Save edits" };
                if ui.add_enabled(can_save, egui::Button::new(egui::RichText::new(label).strong())).clicked() {
                    save = true;
                }
                if editor.fingerprint.is_none() {
                    ui.colored_label(ui.visuals().warn_fg_color, "an unsaved draft");
                } else if dirty {
                    ui.colored_label(common::status_color(Status::Ready), "edited");
                }
            });
        });
        ui.separator();
        let mut rewrite = None;
        ui.horizontal_top(|ui| {
            if let Some((texture, size)) = picture {
                thumbnail(ui, checker, texture, size);
            }
            ui.vertical(|ui| {
                egui::ScrollArea::vertical().id_salt("card-editor").auto_shrink([false; 2]).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    editor.show(ui, &mut rewrite);
                });
            });
        });
        if let Some(path) = rewrite {
            self.drafts.persona.rewrite_path = path;
        }
        if save {
            intents.push(Intent::SaveCard);
        }
        if discard {
            intents.push(Intent::DiscardCard);
        }
    }
}

/// The picture, `PICTURE_WIDTH` wide.
fn thumbnail(ui: &mut egui::Ui, checker: &egui::TextureHandle, texture: egui::TextureId, size: egui::Vec2) {
    let height = PICTURE_WIDTH * size.y / size.x.max(1.0);
    let (rect, _) = ui.allocate_exact_size(egui::vec2(PICTURE_WIDTH, height), egui::Sense::hover());
    super::images::paint_checker(ui.painter(), checker, rect, 8.0);
    ui.painter().image(texture, rect, FULL_UV, egui::Color32::WHITE);
}

/// The parts of a card the LLM can rewrite: each section and each field.
pub fn rewrite_paths() -> Vec<String> {
    let schema = card_schema(Language::Korean);
    let Schema::Object { properties, .. } = &schema else { return Vec::new() };
    let mut paths = Vec::new();
    for (key, node) in properties {
        if !SECTIONS.contains(key) {
            continue;
        }
        paths.push((*key).to_owned());
        if let Schema::Object { properties, .. } = node {
            paths.extend(properties.iter().map(|(child, _)| format!("{key}.{child}")));
        }
    }
    paths
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_section_and_field_can_be_rewritten() {
        let paths = rewrite_paths();
        for section in SECTIONS {
            assert!(paths.iter().any(|p| p == section), "{section}");
        }
        assert!(paths.iter().any(|p| p == "voice.pitch"));
        assert!(paths.iter().any(|p| p == "speech_ja.examples"));
        assert!(paths.iter().all(|p| p.parse::<vts_persona::card::schema::FieldPath>().is_ok()));
    }
}

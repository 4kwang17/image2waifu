//! The persona and voice steps. vts-persona (the character card) and
//! vts-voice (Qwen3-TTS) are being built and are wired in by the
//! integration step; until then these panels show the stage's status, what
//! it will read and write (the boundary `vts-project` already implements),
//! and any result found in the project folder, which can be approved.

use eframe::egui;
use vts_project::{Stage, Status};

use super::picture::{empty_hint, show_image};
use super::{Intent, Open, common};

impl Open {
    pub(super) fn later_side(&mut self, ui: &mut egui::Ui, intents: &mut Vec<Intent>) {
        let stage = if self.step == super::Step::Persona { Stage::Persona } else { Stage::Voice };
        let (what, coming, reads, writes): (&str, &str, &[&str], &[&str]) = match stage {
            Stage::Persona => (
                "A character card drafted from the picture by a vision LLM: name, personality, and how the \
                 character speaks Korean (반말 / 존댓말, sentence endings) and Japanese (一人称, 語尾).",
                "vts-persona is being built. Once it is wired in, this step drafts the card from the picture, \
                 lets you edit it, and redrafts it with your feedback.",
                &["the approved picture", "the project's name", "feedback on the last draft"],
                &["persona.json: the character card", "voice-description.txt: what the voice step designs from"],
            ),
            _ => (
                "A voice designed from the persona's voice description (Qwen3-TTS), the same voice in Korean and \
                 Japanese.",
                "vts-voice is being built. Once it is wired in, this step designs voices from the description, \
                 lets you listen and pick one, and redesigns it with your feedback.",
                &["voice-description.txt of the approved persona", "persona.json", "feedback on the last voice"],
                &["voice.json: the voice profile"],
            ),
        };
        common::stage_header(ui, self, stage, what);
        egui::Frame::group(ui.style()).fill(common::status_color(Status::Ready).gamma_multiply(0.12)).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.strong("Coming next");
            ui.label(coming);
        });
        ui.add_space(4.0);
        common::boundary(ui, reads, writes);
        if let Err(blocked) = self.project().can_run(stage) {
            ui.colored_label(common::status_color(Status::Stale), blocked.to_string());
        }
        if let Some(description) = self.voice_description() {
            ui.add_space(4.0);
            ui.weak("Voice description");
            ui.label(egui::RichText::new(description).italics());
        }
        if self.project().record(stage).output.is_some() {
            ui.weak(format!(
                "A result is in the project folder ({}).",
                if stage == Stage::Persona { "persona.json" } else { "voice.json" }
            ));
        }
        ui.separator();
        common::approve(ui, self, stage, intents);
        common::feedback(ui, self, stage, None, intents);
        common::history(ui, self, stage);
    }

    pub(super) fn later_central(&mut self, ui: &mut egui::Ui, checker: &egui::TextureHandle) {
        if self.step == super::Step::Persona {
            return match &self.picture {
                Some(view) => {
                    ui.weak("The persona step reads this picture.");
                    let size = egui::vec2(view.size[0] as f32, view.size[1] as f32);
                    show_image(ui, checker, view.texture.id(), size);
                }
                None => empty_hint(ui, self.job.is_some(), "The persona step reads the approved picture."),
            };
        }
        let text = match self.voice_description() {
            Some(description) => format!("The voice step designs the voice from:\n\n“{description}”"),
            None => "The voice step designs the voice from the persona's voice description.".to_owned(),
        };
        empty_hint(ui, false, &text);
    }

    /// The persona's voice description, when the persona has a result.
    /// Read from the project folder once per result.
    fn voice_description(&mut self) -> Option<String> {
        let fingerprint = self
            .project()
            .record(Stage::Persona)
            .output
            .as_ref()?
            .fingerprints
            .get(vts_project::output::VOICE_DESCRIPTION)
            .copied()?;
        if self.voice_text.as_ref().map(|(fp, _)| *fp) != Some(fingerprint) {
            let text = std::fs::read_to_string(self.dir.layout().voice_description()).unwrap_or_default();
            self.voice_text = Some((fingerprint, text.trim().to_owned()));
        }
        self.voice_text.as_ref().map(|(_, text)| text.clone()).filter(|t| !t.is_empty())
    }
}

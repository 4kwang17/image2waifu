//! The voice step: design the voice from the persona's voice description
//! (Qwen3-TTS 1.7B VoiceDesign speaks a sample sentence; that clip becomes
//! the voice), listen to it, approve it, and hear the voice reused by a
//! Base model saying anything in Korean or Japanese (`docs/design/app.md`
//! 3.2).

use std::sync::{Once, OnceLock};
use std::time::Duration;

use eframe::egui;
use vts_project::{Stage, Status};
use vts_voice::{Checkpoint, DeviceChoice};

use super::audio::clip_row;
use super::picture::empty_hint;
use super::{Intent, Open, Step, common};

/// The clip ids the player knows: the voice's clip, then each take.
pub const REFERENCE: u64 = 0;

/// The GPU [`DeviceChoice::Auto`] runs on, in a few words, or `None`
/// when that is the CPU (no GPU in this build or on this machine, or too
/// little of its memory free). Asking starts a GPU runtime, which takes a
/// moment, so it is asked once on a thread of its own: `None` until the
/// answer is in.
fn auto_gpu() -> Option<Option<String>> {
    static ANSWER: OnceLock<Option<String>> = OnceLock::new();
    static ASKED: Once = Once::new();
    if vts_voice::gpu_backends().is_empty() {
        return Some(None);
    }
    ASKED.call_once(|| {
        std::thread::spawn(|| {
            let device = DeviceChoice::Auto.device().ok();
            let _ = ANSWER.set(device.filter(|d| !d.is_cpu()).map(|d| vts_voice::describe_device(&d)));
        });
    });
    ANSWER.get().cloned()
}

/// What the user can say the voice in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SayLanguage {
    Korean,
    Japanese,
    Auto,
}

impl SayLanguage {
    pub fn voice(self) -> vts_voice::Language {
        match self {
            SayLanguage::Korean => vts_voice::Language::Korean,
            SayLanguage::Japanese => vts_voice::Language::Japanese,
            SayLanguage::Auto => vts_voice::Language::Auto,
        }
    }
}

impl Open {
    pub(super) fn voice_side(&mut self, ui: &mut egui::Ui, intents: &mut Vec<Intent>) {
        common::stage_header(
            ui,
            self,
            Stage::Voice,
            "The character's voice, designed from the persona's voice description: the model speaks a sample \
             sentence in the described voice, and that clip becomes the voice, the same in Korean and Japanese.",
        );
        let can_run = self.project().can_run(Stage::Voice);
        if let Err(blocked) = &can_run {
            ui.colored_label(common::status_color(Status::Stale), blocked.to_string());
        }
        let idle = self.job.is_none() && can_run.is_ok();
        self.ensure_voice_drafts();
        if self.voice.gpu.is_none() {
            self.voice.gpu = auto_gpu();
            if self.voice.gpu.is_none() {
                // Look again shortly for the answer.
                ui.ctx().request_repaint_after(Duration::from_millis(250));
            }
        }
        let checking = self.voice.gpu.is_none();
        let gpu = self.voice.gpu.clone().flatten();
        let description = self.voice_description();

        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.strong("Design");
            match &description {
                Some(description) => {
                    ui.label(egui::RichText::new(format!("“{description}”")).italics());
                }
                None => {
                    ui.weak("The persona has no voice description yet.");
                }
            }
            ui.horizontal(|ui| {
                ui.weak("From the persona's card:");
                if ui.link("change it there").clicked() {
                    intents.push(Intent::Go(Step::Persona));
                }
            });
            let pending = self.dir.project().pending_feedback(Stage::Voice);
            if !pending.is_empty() {
                ui.weak(format!("Your feedback is added to it: {}", pending.join("; ")));
            }
            ui.add_space(4.0);
            let drafts = &mut self.drafts.voice;
            ui.label("Sample sentence");
            ui.add(
                egui::TextEdit::multiline(&mut drafts.sample)
                    .desired_rows(2)
                    .desired_width(f32::INFINITY)
                    .hint_text("what the voice says in its clip"),
            );
            // While a job runs its model and device are fixed: changing them
            // would only show settings it does not use.
            let free = self.job.is_none();
            egui::Grid::new("voice-design").num_columns(2).show(ui, |ui| {
                ui.label("Language");
                ui.horizontal(|ui| {
                    ui.radio_value(&mut drafts.language, vts_persona::Language::Korean, "한국어");
                    ui.radio_value(&mut drafts.language, vts_persona::Language::Japanese, "日本語");
                });
                ui.end_row();
                let seed = ui.label("Seed");
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut drafts.seed).range(0..=999_999)).labelled_by(seed.id);
                    if ui.small_button("another").on_hover_text("Another seed gives another voice").clicked() {
                        drafts.seed = (drafts.seed + 1) % 1_000_000;
                    }
                });
                ui.end_row();
                ui.label("Reused by");
                ui.add_enabled_ui(free, |ui| {
                    ui.horizontal(|ui| {
                        ui.radio_value(&mut drafts.base, Checkpoint::Base0_6B, "0.6B")
                            .on_hover_text("About real time on a CPU, 2.4 GB");
                        ui.radio_value(&mut drafts.base, Checkpoint::Base1_7B, "1.7B")
                            .on_hover_text("Closer to the voice, 4.4 GB, slower");
                    });
                });
                ui.end_row();
                ui.label("Runs on");
                ui.add_enabled_ui(free, |ui| {
                    ui.horizontal(|ui| {
                        let mut device = drafts.device;
                        let auto = match (&gpu, checking) {
                            (Some(name), _) => format!("auto ({name})"),
                            (None, true) => "auto (looking for a GPU…)".to_owned(),
                            (None, false) => "auto (the CPU)".to_owned(),
                        };
                        ui.radio_value(&mut device, DeviceChoice::Auto, auto)
                            .on_hover_text("A GPU when this build has CUDA or Metal and the machine has one");
                        ui.radio_value(&mut device, DeviceChoice::Cpu, "CPU");
                        if let Some(gpu_choice) = DeviceChoice::parse("gpu").filter(|_| gpu.is_some()) {
                            ui.radio_value(&mut device, gpu_choice, "GPU");
                        }
                        if device != drafts.device {
                            intents.push(Intent::SetVoiceDevice(device));
                        }
                    })
                });
                ui.end_row();
            });
            let designed = self.project().record(Stage::Voice).output.is_some();
            let label = if designed { "Design again" } else { "Design the voice" };
            // Designing needs both what the voice says and how it sounds.
            let ready = description.is_some() && !self.drafts.voice.sample.trim().is_empty();
            if ui.add_enabled(idle && ready, egui::Button::new(egui::RichText::new(label).strong())).clicked() {
                intents.push(Intent::DesignVoice);
            }
            let on_gpu = gpu.is_some() && self.drafts.voice.device != DeviceChoice::Cpu;
            let on_cpu = self.drafts.voice.device == DeviceChoice::Cpu || !checking;
            ui.weak(if !on_gpu && !on_cpu {
                "Runs Qwen3-TTS 1.7B VoiceDesign on the GPU it finds, or the CPU (looking for a GPU…)."
            } else if on_gpu {
                "Runs Qwen3-TTS 1.7B VoiceDesign on the GPU in bf16 (about 4.6 GB of its memory): loading and a \
                 sample take seconds."
            } else {
                "Runs Qwen3-TTS 1.7B VoiceDesign on the CPU (about 4.4 GB of memory): loading and a sample take a \
                 minute or two."
            });
            for (checkpoint, found) in &self.voice.checkpoints {
                let needed = *checkpoint == Checkpoint::VoiceDesign1_7B || *checkpoint == self.drafts.voice.base;
                if needed && !found {
                    ui.colored_label(
                        common::status_color(Status::Stale),
                        format!("{} is not downloaded: hf download {}", checkpoint.repo_id(), checkpoint.repo_id()),
                    );
                }
            }
        });
        ui.separator();
        common::approve(ui, self, Stage::Voice, intents);
        common::feedback(ui, self, Stage::Voice, Some("Design again with it"), intents);
        ui.weak("Feedback is added to the voice description, so write it in English for the voice model.");
        common::history(ui, self, Stage::Voice);
    }

    pub(super) fn voice_central(&mut self, ui: &mut egui::Ui, intents: &mut Vec<Intent>) {
        let Some(data) = &self.voice.data else {
            let text = match self.voice_description() {
                Some(description) => format!("Design the voice to hear it. It is designed from:\n\n“{description}”"),
                None => "The voice step designs the voice from the persona's voice description.".to_owned(),
            };
            return empty_hint(ui, self.job.is_some(), &text);
        };
        egui::ScrollArea::vertical().id_salt("voice-central").auto_shrink([false; 2]).show(ui, |ui| {
            ui.heading(format!("{}'s voice", data.name));
            ui.label(egui::RichText::new(&data.description).italics());
            ui.add_space(6.0);
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.strong("The voice's clip");
                match &data.clip {
                    Some(clip) => {
                        if clip_row(ui, clip, self.player.position(REFERENCE)) {
                            intents.push(Intent::Play(REFERENCE));
                        }
                    }
                    None => {
                        ui.weak("This voice has no clip.");
                    }
                }
                ui.label(format!("“{}”", data.text));
                ui.weak(clip_details(&data.language, data.seed, &data.prepared));
            });
            ui.add_space(8.0);
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.strong("Say something in this voice");
                ui.weak(
                    "A Base model speaks it in the voice, as the character will on stream: check it sounds like the \
                     clip in both languages.",
                );
                let drafts = &mut self.drafts.voice;
                ui.add(
                    egui::TextEdit::multiline(&mut drafts.say)
                        .desired_rows(2)
                        .desired_width(f32::INFINITY)
                        .hint_text("Korean or Japanese text"),
                );
                ui.horizontal(|ui| {
                    ui.radio_value(&mut drafts.say_language, SayLanguage::Korean, "한국어");
                    ui.radio_value(&mut drafts.say_language, SayLanguage::Japanese, "日本語");
                    ui.radio_value(&mut drafts.say_language, SayLanguage::Auto, "auto");
                    let ready = !drafts.say.trim().is_empty() && self.job.is_none();
                    if ui.add_enabled(ready, egui::Button::new(egui::RichText::new("Say it").strong())).clicked() {
                        intents.push(Intent::Say);
                    }
                });
                for (i, take) in self.voice.takes.iter().enumerate().rev() {
                    ui.separator();
                    let id = REFERENCE + 1 + i as u64;
                    if clip_row(ui, &take.clip, self.player.position(id)) {
                        intents.push(Intent::Play(id));
                    }
                    ui.label(&take.text);
                    ui.weak(format!(
                        "{}: {:.1} s of audio in {:.1} s",
                        take.model,
                        take.clip.duration().as_secs_f32(),
                        take.seconds
                    ));
                }
            });
        });
    }

    /// Fills the sample sentence and the line to say from the card, once.
    fn ensure_voice_drafts(&mut self) {
        if self.drafts.voice.filled {
            return;
        }
        let Ok(card) = vts_persona::Card::load_unchecked(&self.dir.layout().persona()) else { return };
        let drafts = &mut self.drafts.voice;
        drafts.language = card.default_language;
        let (own, other, other_language) = match card.default_language {
            vts_persona::Language::Korean => {
                (&card.speech_ko.examples, &card.speech_ja.examples, SayLanguage::Japanese)
            }
            vts_persona::Language::Japanese => {
                (&card.speech_ja.examples, &card.speech_ko.examples, SayLanguage::Korean)
            }
        };
        if drafts.sample.trim().is_empty() {
            drafts.sample = own.first().cloned().unwrap_or_default();
        }
        if drafts.say.trim().is_empty() {
            // The other language: the voice should be the same in both.
            drafts.say = other.first().cloned().unwrap_or_default();
            drafts.say_language = other_language;
        }
        drafts.filled = true;
    }

    /// The persona's voice description, when the persona has a result.
    /// Read from the project folder once per result.
    pub(super) fn voice_description(&mut self) -> Option<String> {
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

/// The line under the voice's clip: its language, seed and the Base models
/// it is ready for.
fn clip_details(language: &str, seed: Option<u64>, prepared: &[String]) -> String {
    let seed = seed.map(|s| format!(", seed {s}")).unwrap_or_default();
    if prepared.is_empty() {
        format!("{language}{seed}; not prepared for a Base model yet (each take prepares it first)")
    } else {
        format!("{language}{seed}; ready for {}", prepared.join(", "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_clip_line_says_when_nothing_is_prepared() {
        let ready = clip_details("korean", Some(7), &["Qwen/Qwen3-TTS-12Hz-0.6B-Base".to_owned()]);
        assert_eq!(ready, "korean, seed 7; ready for Qwen/Qwen3-TTS-12Hz-0.6B-Base");
        let bare = clip_details("japanese", None, &[]);
        assert!(!bare.contains("ready for") && bare.contains("not prepared"), "{bare}");
    }
}

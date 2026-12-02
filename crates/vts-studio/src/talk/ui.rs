//! The conversation's widgets in the companion window: the bar under the
//! puppet (the text box, stop, push-to-talk, settings and the status
//! line), the reply's subtitle bubble over the puppet, and the settings
//! popover.

use eframe::egui;
use vts_live::{EarState, ListenMode, Phase, VoiceState};
use vts_persona::Language;
use vts_voice::{Checkpoint, DeviceChoice};

use super::Talk;

/// Held, the microphone is open (with the window focused).
const PUSH_TO_TALK: egui::Key = egui::Key::F2;

/// The status dot's colour.
fn phase_colour(phase: Phase) -> egui::Color32 {
    match phase {
        Phase::Listening => egui::Color32::from_rgb(90, 190, 110),
        Phase::Thinking => egui::Color32::from_rgb(235, 170, 50),
        Phase::Speaking => egui::Color32::from_rgb(80, 150, 240),
    }
}

impl Talk {
    /// Esc closes an open menu or list (the right-click menu, the model
    /// list) first, then stops her while she thinks or speaks, or closes
    /// the settings; returns whether it took the key (else companion mode
    /// has it).
    pub fn take_escape(&mut self, ctx: &egui::Context) -> bool {
        let popup = egui::Popup::is_any_open(ctx);
        if !(popup || self.busy() || self.settings_open) {
            return false;
        }
        let pressed = ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape));
        if pressed {
            if popup {
                egui::Popup::close_all(ctx);
            } else if self.settings_open {
                self.settings_open = false;
            } else {
                self.interrupt();
            }
        }
        pressed
    }

    /// The status line's message and whether it is a problem: the reply's
    /// error, the ears' failure, what the app has to say, or else why the
    /// last thing heard was dropped (a cough, no words).
    pub(super) fn status_message(&self) -> Option<(String, bool)> {
        let ear_error = match &self.ear.state {
            EarState::Failed(e) => Some(format!("Speech recognition: {e}")),
            _ => self.ear.error.clone(),
        };
        let problem = self.snapshot.error.clone().or(ear_error);
        if let Some(problem) = problem {
            return Some((problem, true));
        }
        let note = self.ear.note.as_ref().filter(|_| self.listening()).map(|n| format!("Not sent: {n}"));
        self.message.clone().or(note).map(|m| (m, false))
    }

    /// The bar under the puppet.
    pub fn bar(&mut self, ui: &mut egui::Ui) {
        let visuals = ui.visuals().clone();
        let frame = egui::Frame::new()
            .fill(visuals.window_fill.gamma_multiply(0.94))
            .stroke(visuals.window_stroke)
            .corner_radius(10)
            .inner_margin(egui::Margin::symmetric(8, 5))
            .outer_margin(egui::Margin { left: 4, right: 4, top: 2, bottom: 4 });
        frame.show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                let busy = self.busy();
                let gear = ui
                    .add(egui::Button::new("⚙").selected(self.settings_open))
                    .on_hover_text("Settings: the LLM server, the voice, the language");
                if gear.clicked() {
                    self.settings_open = !self.settings_open;
                }
                let stop = ui.add_enabled(busy, egui::Button::new("■")).on_hover_text("Stop her (Esc)");
                if stop.clicked() {
                    self.interrupt();
                }
                if self.listening() {
                    // Held, not clicked: press, speak, let go.
                    let mic = ui
                        .add(egui::Button::new("🎤").selected(self.held).sense(egui::Sense::click_and_drag()))
                        .on_hover_text("Hold to talk (or hold F2); a press pauses her, what you say cuts in");
                    let key = ui.input(|i| i.key_down(PUSH_TO_TALK));
                    self.push_to_talk(mic.is_pointer_button_down_on() || key);
                }
                let hint = format!("Talk to {} (Enter)", self.name());
                let edit = egui::TextEdit::singleline(&mut self.input)
                    .id_salt("talk-input")
                    .hint_text(hint)
                    .desired_width(ui.available_width() - 4.0);
                let response = ui.add(edit);
                if self.focus {
                    response.request_focus();
                    self.focus = false;
                }
                if response.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                    let text = std::mem::take(&mut self.input);
                    self.send(&text);
                    self.focus = true;
                }
            });
            ui.horizontal(|ui| {
                let phase = self.snapshot.phase;
                let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                ui.painter().circle_filled(rect.center(), 4.5, phase_colour(phase));
                ui.label(egui::RichText::new(phase.label()).small().strong());
                let mut parts = Vec::new();
                match &self.snapshot.voice {
                    VoiceState::Loading => parts.push("voice loading…".to_owned()),
                    VoiceState::Failed(_) => parts.push("text only (the voice failed)".to_owned()),
                    VoiceState::Off => parts.push("text only".to_owned()),
                    VoiceState::Ready(_) => {}
                }
                if let Some(ears) = self.ears_status() {
                    parts.push(ears);
                }
                if let Some(sound) = self.snapshot.latencies.and_then(|l| l.first_sound) {
                    parts.push(format!("first sound {sound:.1} s"));
                }
                let detail = parts.join(" · ");
                if !detail.is_empty() {
                    ui.label(egui::RichText::new(detail).small().weak());
                }
                if let Some((message, failed)) = self.status_message() {
                    let colour = if failed { visuals.error_fg_color } else { visuals.weak_text_color() };
                    ui.add(egui::Label::new(egui::RichText::new(&message).small().color(colour)).truncate())
                        .on_hover_text(message);
                }
            });
        });
    }

    /// The subtitle bubble and, when open, the settings over the puppet
    /// (`rect`, the puppet's area).
    pub fn overlays(&mut self, ctx: &egui::Context, rect: egui::Rect) {
        if self.settings_open {
            self.settings(ctx, rect);
            return;
        }
        if !self.bubble_shown() {
            return;
        }
        let text = if self.snapshot.subtitle.is_empty() && self.snapshot.phase == Phase::Thinking {
            "…".to_owned()
        } else {
            self.snapshot.subtitle.clone()
        };
        if text.is_empty() {
            return;
        }
        let width = (rect.width() - 20.0).max(80.0);
        egui::Area::new(egui::Id::unique("talk-bubble"))
            .order(egui::Order::Foreground)
            .fixed_pos(rect.left_top() + egui::vec2(10.0, 10.0))
            .interactable(false)
            .show(ctx, |ui| {
                ui.set_max_width(width);
                let visuals = ui.visuals();
                egui::Frame::new()
                    .fill(visuals.window_fill.gamma_multiply(0.9))
                    .stroke(visuals.window_stroke)
                    .corner_radius(12)
                    .inner_margin(egui::Margin::symmetric(10, 7))
                    .show(ui, |ui| {
                        ui.set_max_width(width - 20.0);
                        ui.set_max_height(rect.height() * 0.4);
                        if !self.snapshot.user.is_empty() {
                            let user = format!("you: {}", self.snapshot.user);
                            ui.add(egui::Label::new(egui::RichText::new(user).small().weak()).truncate());
                        }
                        egui::ScrollArea::vertical().stick_to_bottom(true).show(ui, |ui| {
                            ui.add(egui::Label::new(egui::RichText::new(text).size(15.0)).wrap());
                        });
                    });
            });
    }

    /// The settings popover, over the puppet.
    fn settings(&mut self, ctx: &egui::Context, rect: egui::Rect) {
        let mut close = false;
        egui::Area::new(egui::Id::unique("talk-settings"))
            .order(egui::Order::Foreground)
            .fixed_pos(rect.left_top() + egui::vec2(6.0, 6.0))
            .show(ctx, |ui| {
                let size = egui::vec2((rect.width() - 12.0).max(200.0), (rect.height() - 12.0).max(160.0));
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.set_width(size.x - 16.0);
                    ui.set_max_height(size.y - 16.0);
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.strong("Settings");
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.small_button("✕").on_hover_text("Close (Esc)").clicked() {
                                    close = true;
                                }
                            });
                        });
                        ui.separator();
                        self.llm_settings(ui);
                        ui.separator();
                        self.voice_settings(ui);
                        ui.separator();
                        self.listen_settings(ui);
                        ui.separator();
                        ui.horizontal(|ui| {
                            ui.label("Speaks");
                            // The language she speaks now (a spoken turn
                            // may have switched it).
                            let current = self.snapshot.language.unwrap_or(self.drafts.language);
                            let mut language = current;
                            ui.radio_value(&mut language, Language::Korean, "한국어");
                            ui.radio_value(&mut language, Language::Japanese, "日本語");
                            if language != current {
                                self.drafts.language = language;
                                self.live.set_language(language);
                            }
                        });
                    });
                });
            });
        if close {
            self.settings_open = false;
        }
    }

    fn llm_settings(&mut self, ui: &mut egui::Ui) {
        ui.label(egui::RichText::new("LLM server").strong());
        egui::Grid::new("talk-llm").num_columns(2).show(ui, |ui| {
            ui.label("Address");
            ui.add(egui::TextEdit::singleline(&mut self.drafts.llm.base_url).hint_text("http://localhost:11434/v1"));
            ui.end_row();
            let label = ui.label("Model");
            ui.horizontal(|ui| {
                ui.add(egui::TextEdit::singleline(&mut self.drafts.llm.model).desired_width(120.0))
                    .labelled_by(label.id);
                if !self.model_list.is_empty() {
                    egui::ComboBox::from_id_salt("talk-models").selected_text("▾").width(24.0).show_ui(ui, |ui| {
                        for model in &self.model_list {
                            ui.selectable_value(&mut self.drafts.llm.model, model.clone(), model);
                        }
                    });
                }
            });
            ui.end_row();
            ui.label("Key variable");
            ui.add(egui::TextEdit::singleline(&mut self.drafts.llm.api_key_env).hint_text("e.g. OPENROUTER_API_KEY"))
                .on_hover_text("The environment variable that holds the API key; empty for a local server.");
            ui.end_row();
            ui.label("or the key");
            ui.add(egui::TextEdit::singleline(&mut self.drafts.api_key).password(true).hint_text("this session only"));
            ui.end_row();
        });
        ui.horizontal(|ui| {
            if ui.add_enabled(self.models.is_none(), egui::Button::new("List models")).clicked() {
                self.list_models();
            }
            if ui.button("Use").on_hover_text("Talk through this server from the next turn").clicked() {
                self.apply_llm();
            }
            if ui
                .button("Save")
                .on_hover_text("In your own settings (as the wizard keeps them), never in the project; not the key")
                .clicked()
            {
                self.save_settings();
            }
        });
    }

    /// What the ears are doing, for the status line.
    fn ears_status(&self) -> Option<String> {
        let mode = self.drafts.listen?;
        if !self.listening() {
            return None;
        }
        Some(match &self.ear.state {
            EarState::Loading => "ears loading…".to_owned(),
            EarState::Failed(_) => "mic off".to_owned(),
            EarState::Ready(_) if self.ear.hearing => "hearing you…".to_owned(),
            EarState::Ready(_) if self.ear.transcribing > 0 => "transcribing…".to_owned(),
            EarState::Ready(_) if self.held => "talk now, let go to send".to_owned(),
            EarState::Ready(_) => match mode {
                ListenMode::PushToTalk => "hold F2 or 🎤 to talk".to_owned(),
                ListenMode::HalfDuplex if self.snapshot.phase == Phase::Speaking => {
                    "mic paused while she speaks".to_owned()
                }
                ListenMode::HalfDuplex => "mic on".to_owned(),
                ListenMode::FullDuplex => "mic on (headphones)".to_owned(),
            },
        })
    }

    fn listen_settings(&mut self, ui: &mut egui::Ui) {
        ui.label(egui::RichText::new("Listening").strong());
        if let EarState::Ready(place) | EarState::Failed(place) = &self.ear.state {
            ui.add(egui::Label::new(egui::RichText::new(place).small().weak()).wrap());
        }
        let mut listen = self.drafts.listen;
        ui.horizontal_wrapped(|ui| {
            ui.radio_value(&mut listen, None, "off").on_hover_text("Typed turns only; the microphone stays closed");
            ui.radio_value(&mut listen, Some(ListenMode::PushToTalk), "push-to-talk")
                .on_hover_text("Hold F2 or 🎤 while you speak; a press pauses her, what you say cuts in");
            ui.radio_value(&mut listen, Some(ListenMode::HalfDuplex), "always")
                .on_hover_text("Always listening, deaf while she speaks (her voice would be heard as yours)");
            ui.radio_value(&mut listen, Some(ListenMode::FullDuplex), "always, headphones")
                .on_hover_text("Always listening, also while she speaks: speaking interrupts her. Headphones only");
        });
        if listen != self.drafts.listen {
            self.drafts.listen = listen;
            self.apply_listen();
        }
        ui.weak("Speech is heard on this computer (Whisper); nothing leaves it but the text sent to the LLM.");
    }

    fn voice_settings(&mut self, ui: &mut egui::Ui) {
        ui.label(egui::RichText::new("Voice").strong());
        if let VoiceState::Ready(place) | VoiceState::Failed(place) = &self.snapshot.voice {
            ui.add(egui::Label::new(egui::RichText::new(place).small().weak()).wrap());
        }
        ui.horizontal(|ui| {
            ui.label("Runs on");
            ui.radio_value(&mut self.drafts.device, DeviceChoice::Auto, "auto")
                .on_hover_text("The GPU when it has room for the voice, else the CPU");
            ui.radio_value(&mut self.drafts.device, DeviceChoice::Cpu, "CPU");
            if let Some(gpu) = DeviceChoice::parse("gpu").filter(|_| !vts_voice::gpu_backends().is_empty()) {
                ui.radio_value(&mut self.drafts.device, gpu, "GPU");
            }
        });
        ui.horizontal(|ui| {
            ui.label("Model");
            ui.radio_value(&mut self.drafts.base, Checkpoint::Base0_6B, "0.6B");
            ui.radio_value(&mut self.drafts.base, Checkpoint::Base1_7B, "1.7B");
            if ui.button("Reload").on_hover_text("Load the voice again there").clicked() {
                self.apply_voice();
            }
        });
        ui.weak("An 8 GB GPU holding an 8B LLM has no room for the voice: run it on the CPU.");
    }
}

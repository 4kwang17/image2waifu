//! What every step shares: the step bar, the status bar, status chips, the
//! stage header, approval, feedback and history.

use eframe::egui;
use vts_project::{EventKind, Stage, Status, format_time};

use super::jobs::Job;
use super::work::Done;
use super::{Intent, Message, Open, Step};

pub fn status_color(status: Status) -> egui::Color32 {
    match status {
        Status::Pending => egui::Color32::from_gray(130),
        Status::Ready => egui::Color32::from_rgb(86, 156, 230),
        Status::Approved => egui::Color32::from_rgb(92, 186, 110),
        Status::Stale => egui::Color32::from_rgb(232, 150, 58),
    }
}

/// A small coloured label naming `status`.
pub fn chip(ui: &mut egui::Ui, status: Status) -> egui::Response {
    let colour = status_color(status);
    egui::Frame::new()
        .fill(colour.gamma_multiply(0.22))
        .stroke(egui::Stroke::new(1.0, colour))
        .corner_radius(8.0)
        .inner_margin(egui::Margin::symmetric(7, 1))
        .show(ui, |ui| ui.label(egui::RichText::new(status.label()).color(colour).small()))
        .response
}

/// The wizard's title, the project's steps with their statuses, and the
/// way back to the viewer.
pub fn top_bar(ui: &mut egui::Ui, open: Option<&Open>, intents: &mut Vec<Intent>) {
    ui.horizontal(|ui| {
        ui.heading("Create a character");
        let Some(open) = open else {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Viewer").on_hover_text("Back to the model viewer").clicked() {
                    intents.push(Intent::Leave);
                }
            });
            return;
        };
        ui.label(egui::RichText::new(&open.project().name).strong())
            .on_hover_text(open.dir.root().display().to_string());
        ui.separator();
        for (i, step) in Step::ALL.into_iter().enumerate() {
            if i > 0 {
                ui.weak("›");
            }
            let status = match step.stage() {
                Some(stage) => open.project().status(stage),
                None if open.project().next_stage().is_none() => Status::Approved,
                None => Status::Pending,
            };
            // A dot in the status colour (painted: not every font has ●),
            // then the step's name.
            let (dot, _) = ui.allocate_exact_size(egui::vec2(9.0, 9.0), egui::Sense::hover());
            ui.painter().circle_filled(dot.center(), 4.5, status_color(status));
            let button = ui.selectable_label(open.step == step, step.label());
            let tip = match step.stage() {
                Some(stage) => format!("{}: {}", stage.label(), status.label()),
                None => "Save and open the result".to_owned(),
            };
            if button.on_hover_text(tip).clicked() {
                intents.push(Intent::Go(step));
            }
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.button("Viewer").on_hover_text("Back to the model viewer; the project stays open here").clicked() {
                intents.push(Intent::Leave);
            }
            if ui.button("Close project").clicked() {
                intents.push(Intent::CloseProject);
            }
        });
    });
}

/// The running job (its Stop button first, so a long progress line cannot
/// push it away), else the last message; jobs still stopping; the
/// project's folder on the right. Long lines are cut, whole on hover.
pub fn status_bar(
    ui: &mut egui::Ui,
    open: Option<&Open>,
    draining: &[Job<Done>],
    message: Option<&Message>,
    intents: &mut Vec<Intent>,
) {
    ui.horizontal(|ui| {
        let folder = open.map(|open| open.dir.root().display().to_string());
        // The folder's room on the right, kept for it.
        let room = folder.as_ref().map_or(0.0, |f| (f.chars().count() as f32 * 6.5).min(320.0));
        let width = (ui.available_width() - room - 12.0).max(80.0);
        ui.allocate_ui_with_layout(
            egui::vec2(width, ui.spacing().interact_size.y),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                if let Some(job) = open.and_then(|o| o.job.as_ref()) {
                    ui.spinner();
                    let seconds = job.elapsed().as_secs_f32();
                    ui.label(format!("{}… {seconds:.0} s", capitalized(job.label())));
                    let stop = if job.cancelling() { "Stopping…" } else { "Stop" };
                    if ui.add_enabled(!job.cancelling(), egui::Button::new(stop)).clicked() {
                        intents.push(Intent::Stop);
                    }
                    if let Some(line) = job.tail(1).pop() {
                        cut(ui, egui::RichText::new(line).weak());
                    }
                } else if let Some(job) = draining.first() {
                    ui.spinner();
                    cut(ui, egui::RichText::new(format!("Stopping {}…", job.label())).weak());
                } else if let Some(message) = message {
                    let text = egui::RichText::new(&message.text);
                    cut(ui, if message.error { text.color(ui.visuals().error_fg_color) } else { text });
                }
            },
        );
        if let Some(folder) = folder {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                cut(ui, egui::RichText::new(folder).weak());
            });
        }
    });
}

/// `text` on one line, cut to the room there is (egui shows the whole of
/// it on hover).
fn cut(ui: &mut egui::Ui, text: egui::RichText) {
    ui.add(egui::Label::new(text).truncate());
}

fn capitalized(text: &str) -> String {
    let mut chars = text.chars();
    chars.next().map(|c| c.to_uppercase().chain(chars).collect()).unwrap_or_default()
}

/// The step's title with its status chip, when its result was made and
/// how, and why it is stale.
pub fn stage_header(ui: &mut egui::Ui, open: &Open, stage: Stage, what: &str) {
    let project = open.project();
    let status = project.status(stage);
    ui.horizontal(|ui| {
        ui.heading(stage.label());
        chip(ui, status);
    });
    ui.label(what);
    if let Some(output) = &project.record(stage).output {
        let note = if output.note.is_empty() { String::new() } else { format!(": {}", output.note) };
        ui.weak(format!("{}{note}", format_time(output.at)));
    }
    for reason in project.stale_reasons(stage) {
        ui.colored_label(status_color(Status::Stale), format!("Stale: {reason}. Redo this step, or keep it as it is."));
    }
    ui.add_space(4.0);
}

/// The approve button: "Approve" for a result waiting for its check,
/// "Keep as it is" for a stale one, and why neither is possible yet.
pub fn approve(ui: &mut egui::Ui, open: &Open, stage: Stage, intents: &mut Vec<Intent>) {
    let project = open.project();
    let status = project.status(stage);
    let blocked = project.can_run(stage).err();
    ui.horizontal(|ui| match status {
        Status::Approved => {
            ui.colored_label(status_color(Status::Approved), "Approved");
        }
        Status::Pending => {
            ui.add_enabled(false, egui::Button::new("Approve"));
            ui.weak("nothing to approve yet");
        }
        Status::Ready | Status::Stale => {
            let label = if status == Status::Stale { "Keep as it is" } else { "Approve" };
            let button = egui::Button::new(egui::RichText::new(label).strong())
                .fill(status_color(Status::Approved).gamma_multiply(0.35));
            let enabled = blocked.is_none() && open.job.is_none();
            if ui.add_enabled(enabled, button).on_hover_text("Approve this result and go on").clicked() {
                intents.push(Intent::Approve(stage));
            }
            if let Some(blocked) = &blocked {
                ui.weak(blocked.to_string());
            }
        }
    });
}

/// The feedback box: saved with the project's history; with `redo`, a
/// button that saves it and runs the step again.
pub fn feedback(ui: &mut egui::Ui, open: &mut Open, stage: Stage, redo: Option<&str>, intents: &mut Vec<Intent>) {
    let index = Stage::ALL.iter().position(|s| *s == stage).unwrap_or(0);
    egui::CollapsingHeader::new("Feedback").default_open(false).show(ui, |ui| {
        ui.add(
            egui::TextEdit::multiline(&mut open.drafts.feedback[index])
                .hint_text("What should change? Kept in the project for the next run.")
                .desired_rows(2)
                .desired_width(f32::INFINITY),
        );
        let has_text = !open.drafts.feedback[index].trim().is_empty();
        ui.horizontal(|ui| {
            // Feedback waits while a job runs: it is for the next run.
            let save = egui::Button::new("Save feedback");
            if ui.add_enabled(has_text && open.job.is_none(), save).clicked() {
                intents.push(Intent::Feedback { stage, redo: false });
            }
            if let Some(label) = redo {
                let enabled = open.job.is_none() && open.project().can_run(stage).is_ok();
                if ui.add_enabled(enabled, egui::Button::new(label)).clicked() {
                    intents.push(Intent::Feedback { stage, redo: true });
                }
            }
        });
        let pending = open.project().pending_feedback(stage);
        if !pending.is_empty() {
            ui.weak("For the next run:");
            for note in pending {
                ui.label(format!("• {note}"));
            }
        }
    });
}

/// The stage's history, newest first.
pub fn history(ui: &mut egui::Ui, open: &Open, stage: Stage) {
    let history = &open.project().record(stage).history;
    egui::CollapsingHeader::new(format!("History ({})", history.len())).id_salt(("history", stage.name())).show(
        ui,
        |ui| {
            for event in history.iter().rev() {
                let kind = match event.kind {
                    EventKind::Approved | EventKind::Kept => {
                        egui::RichText::new(event.kind.label()).color(status_color(Status::Approved))
                    }
                    EventKind::Feedback => egui::RichText::new(event.kind.label()).strong(),
                    _ => egui::RichText::new(event.kind.label()),
                };
                ui.horizontal_wrapped(|ui| {
                    ui.weak(format_time(event.at));
                    ui.label(kind);
                    if !event.note.is_empty() {
                        ui.label(&event.note);
                    }
                });
            }
        },
    );
}

/// A list of notes under a collapsing header, left out when empty.
pub fn notes(ui: &mut egui::Ui, title: &str, lines: &[String], open: bool, colour: Option<egui::Color32>) {
    if lines.is_empty() {
        return;
    }
    egui::CollapsingHeader::new(format!("{title} ({})", lines.len())).default_open(open).show(ui, |ui| {
        for line in lines {
            match colour {
                Some(colour) => ui.colored_label(colour, format!("• {line}")),
                None => ui.label(format!("• {line}")),
            };
        }
    });
}

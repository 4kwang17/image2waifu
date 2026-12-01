//! The wizard's start screen: a new project, or one opened before.

use std::path::PathBuf;

use eframe::egui;
use vts_project::ProjectDir;

use super::Intent;
use super::config::Config;

/// The new-project form.
#[derive(Debug, Default)]
pub struct Form {
    pub name: String,
    /// The folder the project's own folder is created in.
    pub parent: Option<PathBuf>,
}

impl Form {
    /// The project to create: its name and its folder (a folder named
    /// after it in the chosen one).
    pub fn target(&self) -> Option<(String, PathBuf)> {
        let name = self.name.trim();
        if name.is_empty() {
            return None;
        }
        Some((name.to_owned(), self.parent.as_ref()?.join(folder_name(name))))
    }
}

/// A folder name for a project called `name`: any letters (Korean and
/// Japanese names stay as they are), without the characters file systems
/// refuse.
pub fn folder_name(name: &str) -> String {
    let cleaned: String =
        name.trim().chars().map(|c| if c.is_control() || "/\\:*?\"<>|".contains(c) { '-' } else { c }).collect();
    let cleaned = cleaned.trim_matches(|c: char| c == '.' || c.is_whitespace());
    if cleaned.is_empty() { "character".to_owned() } else { cleaned.to_owned() }
}

pub fn show(ui: &mut egui::Ui, form: &mut Form, config: &Config, intents: &mut Vec<Intent>) {
    let width = ui.available_width().min(620.0);
    ui.vertical_centered(|ui| {
        ui.add_space(24.0);
        ui.set_max_width(width);
        ui.vertical(|ui| {
            ui.label(
                "One picture becomes a VTuber in five steps: picture, layers, rig, persona and voice. Each step \
                 shows its result: approve it, adjust it, or redo it. A redo runs only that step, and the steps \
                 built from it are marked stale.",
            );
            ui.add_space(12.0);
            egui::Frame::group(ui.style()).inner_margin(12.0).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.heading("New character");
                egui::Grid::new("new-project").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
                    ui.label("Name");
                    ui.add(egui::TextEdit::singleline(&mut form.name).hint_text("e.g. Mika, 미카, ミカ"));
                    ui.end_row();
                    ui.label("Folder");
                    ui.horizontal(|ui| {
                        if ui.button("Choose…").clicked()
                            && let Some(dir) =
                                rfd::FileDialog::new().set_title("Where to keep the project").pick_folder()
                        {
                            form.parent = Some(dir);
                        }
                        match &form.parent {
                            Some(dir) => ui.label(dir.display().to_string()),
                            None => ui.weak("not chosen"),
                        };
                    });
                    ui.end_row();
                });
                let target = form.target();
                if let Some((_, dir)) = &target {
                    ui.weak(format!("The project goes in {}", dir.display()));
                }
                if ui.add_enabled(target.is_some(), egui::Button::new("Create project")).clicked() {
                    intents.push(Intent::NewProject);
                }
            });
            ui.add_space(12.0);
            egui::Frame::group(ui.style()).inner_margin(12.0).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.heading("Open a project");
                if ui.button("Open project folder…").clicked() {
                    intents.push(Intent::OpenProjectDialog);
                }
                let recent: Vec<&PathBuf> = config.recent.iter().filter(|p| ProjectDir::is_project(p)).collect();
                if !recent.is_empty() {
                    ui.add_space(6.0);
                    ui.weak("Recent");
                    for dir in recent {
                        let name =
                            dir.file_name().map_or_else(|| dir.display().to_string(), |n| n.to_string_lossy().into());
                        if ui.link(name).on_hover_text(dir.display().to_string()).clicked() {
                            intents.push(Intent::OpenProject(dir.clone()));
                        }
                    }
                }
                ui.weak("Or drop a project folder onto the window.");
            });
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folder_names_keep_letters_and_drop_what_file_systems_refuse() {
        assert_eq!(folder_name(" 미카 "), "미카");
        assert_eq!(folder_name("ミカ: v2/b"), "ミカ- v2-b");
        assert_eq!(folder_name("..."), "character");
        let form = Form { name: "Mika".into(), parent: Some(PathBuf::from("/p")) };
        assert_eq!(form.target(), Some(("Mika".to_owned(), PathBuf::from("/p/Mika"))));
        assert_eq!(Form { name: " ".into(), ..form }.target(), None);
    }
}

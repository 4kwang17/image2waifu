//! The character card editor: every field of a vts-persona card, laid out
//! by the card's own schema (`vts_persona::card::schema`), so the editor
//! follows the format: one-line and multi-line text, choices, lists with
//! their counts. The rules the card breaks show under the fields they are
//! about, and each field can be handed to the LLM to rewrite.

use eframe::egui;
use serde_json::Value;
use vts_persona::Language;
use vts_persona::card::schema::{Schema, card_schema};
use vts_project::Fingerprint;

use super::work::{CardData, card_issues};

/// A card being edited: the JSON as saved and as edited, and the rules
/// the edited one breaks.
#[derive(Debug, Clone, PartialEq)]
pub struct Editor {
    pub value: Value,
    /// What is in `persona.json`; `Null` for a draft that was never saved.
    saved: Value,
    /// `path: message` for each rule the edited card breaks.
    pub issues: Vec<String>,
    /// The saved file's fingerprint, `None` for an unfinished draft.
    pub fingerprint: Option<Fingerprint>,
}

impl Editor {
    /// The project's card.
    pub fn new(data: &CardData) -> Self {
        Self {
            value: data.value.clone(),
            saved: data.value.clone(),
            issues: data.issues.clone(),
            fingerprint: Some(data.fingerprint),
        }
    }

    /// A draft that still breaks rules, to finish by hand.
    pub fn unfinished(value: Value, issues: Vec<String>) -> Self {
        Self { value, saved: Value::Null, issues, fingerprint: None }
    }

    /// Whether the edited card differs from the saved one.
    pub fn dirty(&self) -> bool {
        self.value != self.saved
    }

    /// The card's language: its descriptive text is written in it.
    pub fn language(&self) -> Language {
        self.value.get("default_language").and_then(Value::as_str).and_then(Language::parse).unwrap_or(Language::Korean)
    }

    /// Draws the editor. A click on a field's ✎ puts its path in `rewrite`.
    pub fn show(&mut self, ui: &mut egui::Ui, rewrite: &mut Option<String>) {
        let mut changed = false;
        if !self.value.is_object() {
            self.value = Value::Object(Default::default());
        }
        ui.horizontal(|ui| {
            ui.label("Usual language").on_hover_text(
                "What the character speaks unless the viewer picks the other; the descriptive fields are written in it.",
            );
            let mut language = self.language();
            for (option, label) in [(Language::Korean, "한국어 (ko)"), (Language::Japanese, "日本語 (ja)")] {
                if ui.radio_value(&mut language, option, label).changed() {
                    self.value["default_language"] = Value::String(language.code().to_owned());
                    changed = true;
                }
            }
        });
        let schema = card_schema(self.language());
        let Schema::Object { properties, .. } = &schema else { return };
        // What no section shows (the header, the language, a card that does
        // not read) is shown here, or Save would be off with no reason given.
        let sections: Vec<&str> = properties.iter().map(|(key, _)| *key).collect();
        for issue in issues_outside(&self.issues, &sections) {
            ui.colored_label(ui.visuals().warn_fg_color, format!("⚠ {issue}"));
        }
        for (key, node) in properties {
            let slot = self.value.as_object_mut().map(|o| o.entry(*key).or_insert(Value::Null));
            let Some(slot) = slot else { continue };
            let open = matches!(*key, "name" | "concept" | "speech_ko" | "speech_ja" | "voice");
            let count = issues_within(&self.issues, key).count();
            let title = if count > 0 { format!("{} ⚠ {count}", section_title(key)) } else { section_title(key) };
            egui::CollapsingHeader::new(title).id_salt(("card", *key)).default_open(open).show(ui, |ui| {
                if !node.description().is_empty() && matches!(node, Schema::Object { .. }) {
                    ui.weak(node.description());
                }
                changed |= field(ui, key, node, slot, &self.issues, rewrite, true);
            });
        }
        if changed {
            self.issues = card_issues(&self.value);
        }
    }
}

/// A section's title.
fn section_title(key: &str) -> String {
    match key {
        "speech_ko" => "Korean speech".to_owned(),
        "speech_ja" => "Japanese speech".to_owned(),
        _ => label(key),
    }
}

/// `first_person` → `First person`.
fn label(key: &str) -> String {
    let text = key.replace('_', " ");
    let mut chars = text.chars();
    chars.next().map(|c| c.to_uppercase().chain(chars).collect()).unwrap_or_default()
}

/// The issues at `path` or inside it.
fn issues_within<'a>(issues: &'a [String], path: &'a str) -> impl Iterator<Item = &'a str> + 'a {
    issues.iter().filter_map(move |issue| {
        let (at, message) = issue.split_once(": ").unwrap_or(("", issue));
        let inside = at == path || at.strip_prefix(path).is_some_and(|rest| rest.starts_with(['.', '[']));
        inside.then_some(message)
    })
}

/// The issues no section in `sections` holds, whole (`format: ...`,
/// `default_language: unknown variant ...`, or an error with no path).
fn issues_outside<'a>(issues: &'a [String], sections: &[&str]) -> Vec<&'a str> {
    issues
        .iter()
        .filter(|issue| !sections.iter().any(|key| issues_within(std::slice::from_ref(issue), key).next().is_some()))
        .map(String::as_str)
        .collect()
}

/// The issues at exactly `path` or one of its list lines (`[2]: ...`).
fn issues_at(issues: &[String], path: &str) -> Vec<String> {
    issues
        .iter()
        .filter_map(|issue| {
            let (at, message) = issue.split_once(": ").unwrap_or(("", issue));
            if at == path {
                Some(message.to_owned())
            } else {
                let line = at.strip_prefix(path).filter(|rest| rest.starts_with('['))?;
                Some(format!("{line}: {message}"))
            }
        })
        .collect()
}

/// One field (or a whole section at the top); returns whether it changed.
fn field(
    ui: &mut egui::Ui,
    path: &str,
    node: &Schema,
    value: &mut Value,
    issues: &[String],
    rewrite: &mut Option<String>,
    top: bool,
) -> bool {
    let mut changed = false;
    match node {
        Schema::Object { properties, .. } => {
            if !value.is_object() {
                *value = Value::Object(Default::default());
            }
            for (key, child) in properties {
                let Some(object) = value.as_object_mut() else { break };
                let slot = object.entry(*key).or_insert(Value::Null);
                changed |= field(ui, &format!("{path}.{key}"), child, slot, issues, rewrite, false);
            }
        }
        Schema::Text { description, multiline } => {
            if !value.is_string() {
                *value = Value::String(String::new());
            }
            row(ui, path, description, top, issues, rewrite, |ui, name| {
                let Value::String(text) = value else { return false };
                let edit = if *multiline {
                    egui::TextEdit::multiline(text).desired_rows(4)
                } else {
                    egui::TextEdit::singleline(text)
                };
                labelled(ui.add(edit.desired_width(f32::INFINITY)), name).changed()
            })
            .then(|| changed = true);
        }
        Schema::Enum { values, description } => {
            if !value.is_string() {
                *value = Value::String(values.first().copied().unwrap_or_default().to_owned());
            }
            row(ui, path, description, top, issues, rewrite, |ui, name| {
                let Value::String(current) = value else { return false };
                let mut picked = false;
                let combo = egui::ComboBox::from_id_salt(("card-enum", path)).selected_text(choice(current)).show_ui(
                    ui,
                    |ui| {
                        for option in values {
                            if ui.selectable_label(current == option, choice(option)).clicked() && current != option {
                                *current = (*option).to_owned();
                                picked = true;
                            }
                        }
                    },
                );
                labelled(combo.response, name);
                picked
            })
            .then(|| changed = true);
        }
        Schema::List { min, max, description, .. } => {
            if !value.is_array() {
                *value = Value::Array(Vec::new());
            }
            let (min, max) = (*min, *max);
            row(ui, path, description, top, issues, rewrite, |ui, name| {
                let Value::Array(items) = value else { return false };
                let mut edited = false;
                let mut remove = None;
                for (i, item) in items.iter_mut().enumerate() {
                    if !item.is_string() {
                        *item = Value::String(item.to_string());
                    }
                    ui.horizontal(|ui| {
                        if let Value::String(text) = item {
                            let width = (ui.available_width() - 30.0).max(60.0);
                            let line = ui.add(egui::TextEdit::singleline(text).desired_width(width));
                            edited |= labelled(line, name).changed();
                        }
                        if ui.small_button("✕").on_hover_text("Remove this line").clicked() {
                            remove = Some(i);
                        }
                    });
                }
                if let Some(i) = remove {
                    items.remove(i);
                    edited = true;
                }
                ui.horizontal(|ui| {
                    if items.len() < max && ui.small_button("+ Add").clicked() {
                        items.push(Value::String(String::new()));
                        edited = true;
                    }
                    ui.weak(if min == max { format!("{min}") } else { format!("{} of {min}–{max}", items.len()) });
                });
                edited
            })
            .then(|| changed = true);
        }
    }
    changed
}

/// A labelled field with its ✎ (rewrite with the LLM) and the rules it
/// breaks under it.
fn row(
    ui: &mut egui::Ui,
    path: &str,
    description: &str,
    top: bool,
    issues: &[String],
    rewrite: &mut Option<String>,
    edit: impl FnOnce(&mut egui::Ui, Option<egui::Id>) -> bool,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        let name = if top {
            None
        } else {
            let key = path.rsplit('.').next().unwrap_or(path);
            let text = ui.add_sized([110.0, 18.0], egui::Label::new(label(key)).truncate()).on_hover_text(description);
            Some(text.id)
        };
        if ui.small_button("✎").on_hover_text("Have the LLM rewrite this from your feedback").clicked() {
            *rewrite = Some(path.to_owned());
        }
        ui.vertical(|ui| changed = edit(ui, name));
    });
    for message in issues_at(issues, path) {
        ui.colored_label(ui.visuals().warn_fg_color, format!("⚠ {message}"));
    }
    changed
}

/// `response`, named by the field's label for screen readers.
fn labelled(response: egui::Response, name: Option<egui::Id>) -> egui::Response {
    match name {
        Some(id) => response.labelled_by(id),
        None => response,
    }
}

/// How an enum value reads in the editor.
fn choice(value: &str) -> String {
    match value {
        "banmal" => "반말 (banmal)".to_owned(),
        "jondaetmal" => "존댓말 (jondaetmal)".to_owned(),
        "desu_masu" => "です・ます (desu_masu)".to_owned(),
        "tameguchi" => "タメ口 (tameguchi)".to_owned(),
        other => other.replace('_', " "),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn issues_are_found_where_they_are() {
        let issues = vec![
            "speech_ko.examples[1]: write it in Korean".to_owned(),
            "speech_ko.examples: needs 3 to 5 entries, found 2".to_owned(),
            "speech_ja.first_person: it is empty".to_owned(),
        ];
        assert_eq!(issues_within(&issues, "speech_ko").count(), 2);
        assert_eq!(issues_within(&issues, "speech").count(), 0, "a section, not a prefix");
        assert_eq!(
            issues_at(&issues, "speech_ko.examples"),
            ["[1]: write it in Korean", "needs 3 to 5 entries, found 2"]
        );
        assert_eq!(issues_at(&issues, "speech_ja.first_person"), ["it is empty"]);
        assert!(issues_at(&issues, "speech_ja").is_empty());
    }

    #[test]
    fn issues_outside_the_sections_are_found() {
        let issues = vec![
            "format: expected \"vts-persona\", found \"x\"".to_owned(),
            "speech_ko.examples[1]: write it in Korean".to_owned(),
            "default_language: unknown variant `fr`, expected `ko` or `ja`".to_owned(),
            "invalid type: map, expected a string".to_owned(),
            "voice: expected an object".to_owned(),
        ];
        assert_eq!(
            issues_outside(&issues, &["speech_ko", "voice"]),
            [issues[0].as_str(), issues[2].as_str(), issues[3].as_str()]
        );
    }

    #[test]
    fn labels_read_as_words() {
        assert_eq!(label("first_person"), "First person");
        assert_eq!(section_title("speech_ja"), "Japanese speech");
        assert_eq!(choice("tameguchi"), "タメ口 (tameguchi)");
    }
}

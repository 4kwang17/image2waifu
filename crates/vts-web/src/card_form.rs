//! The character card as a form: the fields come from the card's own
//! schema (`vts_persona::card::schema`), so the page and the model that
//! drafts the card can never disagree about what a card holds. A field is
//! named by its path in the card (`speech_ko.examples`); a list is edited
//! one item per line.

use serde_json::{Map, Value};
use vts_persona::Language;
use vts_persona::card::schema::{Schema, card_schema};
use vts_persona::card::{FORMAT, VERSION};

use crate::html::esc;
use crate::http::Form;

/// What a field is called on the page.
fn label(path: &str) -> String {
    let named = match path {
        "appearance" => "What the picture shows",
        "name" => "Name",
        "name.ko" => "Korean",
        "name.ja" => "Japanese",
        "name.ja_reading" => "Japanese reading",
        "name.romanized" => "Romanized",
        "concept" => "Concept",
        "personality" => "Personality",
        "backstory" => "Backstory",
        "speech_ko" => "Speaking Korean",
        "speech_ja" => "Speaking Japanese",
        "speech_ko.level" => "Speech level",
        "speech_ko.level_note" => "About the speech level",
        "speech_ja.politeness" => "Politeness",
        "speech_ja.politeness_note" => "About the politeness",
        "voice" => "Voice",
        "expressions" => "Expressions",
        "expressions.default" => "Resting expression",
        _ => "",
    };
    if !named.is_empty() {
        return named.to_owned();
    }
    let key = path.rsplit('.').next().unwrap_or(path).replace('_', " ");
    let mut letters = key.chars();
    match letters.next() {
        Some(first) => first.to_uppercase().chain(letters).collect(),
        None => key,
    }
}

/// The value at `path` (`a.b`) in `card`.
fn at<'a>(card: &'a Value, path: &str) -> Option<&'a Value> {
    path.split('.').try_fold(card, |node, key| node.get(key))
}

/// Whether a rule the card breaks is about the field at `path`.
fn broken(issues: &[String], path: &str) -> bool {
    issues.iter().any(|issue| {
        let at = issue.split(':').next().unwrap_or_default().trim();
        at == path || at.strip_prefix(path).is_some_and(|rest| rest.starts_with('[') || rest.starts_with('.'))
    })
}

fn field(out: &mut String, path: &str, schema: &Schema, card: &Value, issues: &[String]) {
    let id = format!("card-{}", path.replace('.', "-"));
    let mark = if broken(issues, path) { " class=\"field wrong\"" } else { " class=\"field\"" };
    let title = esc(schema.description());
    match schema {
        Schema::Object { properties, description } => {
            out.push_str(&format!("<fieldset class=\"card-part\">\n<legend>{}</legend>\n", esc(&label(path))));
            if !description.is_empty() {
                out.push_str(&format!("<p class=\"hint\">{}</p>\n", esc(description)));
            }
            for (key, child) in properties {
                field(out, &format!("{path}.{key}"), child, card, issues);
            }
            out.push_str("</fieldset>\n");
        }
        Schema::Text { multiline, .. } => {
            let value = at(card, path).and_then(Value::as_str).unwrap_or_default();
            out.push_str(&format!("<p{mark}><label for=\"{id}\" title=\"{title}\">{}</label>", esc(&label(path))));
            // A long line gets room to be read whole.
            if *multiline || value.chars().count() > 48 {
                let rows = if *multiline { 5 } else { 2 };
                out.push_str(&format!(
                    "<textarea id=\"{id}\" name=\"{}\" rows=\"{rows}\">{}</textarea></p>\n",
                    esc(path),
                    esc(value)
                ));
            } else {
                out.push_str(&format!("<input id=\"{id}\" name=\"{}\" value=\"{}\"></p>\n", esc(path), esc(value)));
            }
        }
        Schema::Enum { values, .. } => {
            let value = at(card, path).and_then(Value::as_str).unwrap_or_default();
            out.push_str(&format!(
                "<p{mark}><label for=\"{id}\" title=\"{title}\">{}</label><select id=\"{id}\" name=\"{}\">",
                esc(&label(path)),
                esc(path)
            ));
            if !values.contains(&value) {
                out.push_str(&format!("<option value=\"{0}\" selected>{0}</option>", esc(value)));
            }
            for option in values {
                let selected = if *option == value { " selected" } else { "" };
                out.push_str(&format!("<option value=\"{0}\"{selected}>{0}</option>", esc(option)));
            }
            out.push_str("</select></p>\n");
        }
        Schema::List { min, max, .. } => {
            let items: Vec<&str> = at(card, path)
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_str).collect())
                .unwrap_or_default();
            let count = if min == max { format!("{min}") } else { format!("{min} to {max}") };
            out.push_str(&format!(
                "<p{mark}><label for=\"{id}\" title=\"{title}\">{} <small>one per line, {count}</small></label>\
                 <textarea id=\"{id}\" name=\"{}\" rows=\"{}\">{}</textarea></p>\n",
                esc(&label(path)),
                esc(path),
                items.len().max(*min).clamp(2, 10),
                esc(&items.join("\n")),
            ));
        }
    }
}

/// The language a card value is written in (Korean when it does not say).
pub fn language_of(card: &Value) -> Language {
    card.get("default_language").and_then(Value::as_str).and_then(Language::parse).unwrap_or(Language::Korean)
}

/// The card's fields as form controls, those breaking a rule in `issues`
/// (`path: message` lines) marked.
pub fn fields(card: &Value, issues: &[String]) -> String {
    let language = language_of(card);
    let mut out = String::new();
    out.push_str("<p class=\"field\"><label for=\"card-language\">Usual language</label><select id=\"card-language\" name=\"default_language\">");
    for option in [Language::Korean, Language::Japanese] {
        let selected = if option == language { " selected" } else { "" };
        out.push_str(&format!("<option value=\"{}\"{selected}>{}</option>", option.code(), option.english_name()));
    }
    out.push_str("</select></p>\n");
    if let Schema::Object { properties, .. } = card_schema(language) {
        // The page starts with who the character is; the schema starts
        // with what the picture shows, as the model should think.
        let order =
            |key: &str| ["name", "concept", "personality", "backstory"].iter().position(|k| *k == key).unwrap_or(9);
        let mut properties: Vec<&(&'static str, Schema)> = properties.iter().collect();
        properties.sort_by_key(|(key, _)| order(key));
        for (key, child) in properties {
            field(&mut out, key, child, card, issues);
        }
    }
    out
}

/// The parts of a card a rewrite can be asked for, as `(path, label)`.
pub fn parts() -> Vec<(String, String)> {
    let mut out = Vec::new();
    if let Schema::Object { properties, .. } = card_schema(Language::Korean) {
        for (key, child) in &properties {
            out.push(((*key).to_owned(), label(key)));
            if let Schema::Object { properties, .. } = child {
                for (inner, _) in properties {
                    let path = format!("{key}.{inner}");
                    out.push((path.clone(), format!("{}: {}", label(key), label(&path))));
                }
            }
        }
    }
    out
}

fn read(path: &str, schema: &Schema, form: &Form) -> Value {
    match schema {
        Schema::Object { properties, .. } => {
            let map: Map<String, Value> = properties
                .iter()
                .map(|(key, child)| ((*key).to_owned(), read(&format!("{path}.{key}"), child, form)))
                .collect();
            Value::Object(map)
        }
        Schema::Text { multiline: true, .. } => form.text(path).replace("\r\n", "\n").into(),
        Schema::Text { .. } => form.text(path).split_whitespace().collect::<Vec<_>>().join(" ").into(),
        Schema::Enum { .. } => form.text(path).into(),
        Schema::List { .. } => form
            .text(path)
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .map(Value::from)
            .collect::<Vec<_>>()
            .into(),
    }
}

/// The card a submitted form holds: every field of the schema, with the
/// card's header.
pub fn value(form: &Form) -> Value {
    let language = Language::parse(form.text("default_language")).unwrap_or(Language::Korean);
    let mut map = Map::new();
    map.insert("format".into(), FORMAT.into());
    map.insert("version".into(), VERSION.into());
    if let Schema::Object { properties, .. } = card_schema(language) {
        for (key, child) in &properties {
            map.insert((*key).to_owned(), read(key, child, form));
        }
    }
    map.insert("default_language".into(), language.code().into());
    Value::Object(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Option<Value> {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../workspace/e2e-1204/kemo-standin/persona.json");
        serde_json::from_slice(&std::fs::read(path).ok()?).ok()
    }

    /// The form's own fields as a browser would send them.
    fn submitted(html: &str) -> Form {
        let unescape = |text: &str| {
            text.replace("&lt;", "<")
                .replace("&gt;", ">")
                .replace("&quot;", "\"")
                .replace("&#39;", "'")
                .replace("&amp;", "&")
        };
        let mut pairs = Vec::new();
        let mut rest = html;
        while let Some(start) = rest.find(" name=\"") {
            rest = &rest[start + 7..];
            let name = &rest[..rest.find('"').unwrap()];
            let tag_start = html.len() - rest.len();
            let before = &html[..tag_start];
            let tag = &before[before.rfind('<').unwrap()..];
            let value = if tag.starts_with("<textarea") {
                let body = &rest[rest.find('>').unwrap() + 1..];
                unescape(&body[..body.find("</textarea>").unwrap()])
            } else if tag.starts_with("<select") {
                let body = &rest[..rest.find("</select>").unwrap()];
                let chosen = &body[..body.find(" selected").unwrap()];
                let value = &chosen[chosen.rfind("value=\"").unwrap() + 7..];
                unescape(&value[..value.find('"').unwrap()])
            } else {
                let value = &rest[rest.find("value=\"").unwrap() + 7..];
                unescape(&value[..value.find('"').unwrap()])
            };
            pairs.push((unescape(name), value));
        }
        Form(pairs)
    }

    #[test]
    fn a_card_survives_the_form_unchanged() {
        let Some(card) = sample() else {
            return eprintln!("skipped: no sample card");
        };
        let html = fields(&card, &[]);
        assert!(html.contains("<legend>Speaking Korean</legend>") && html.contains(">Japanese reading</label>"));
        assert!(!html.contains(" class=\"field wrong\""));
        assert_eq!(value(&submitted(&html)), card);
        assert!(crate::stages::card_issues(&value(&submitted(&html))).is_empty());
    }

    #[test]
    fn broken_fields_are_marked_and_markup_in_a_card_stays_text() {
        let mut card = serde_json::json!({"default_language": "ja", "name": {"ko": "<b>\"루나\"</b>"}, "speech_ja": {"examples": ["a", "<script>"]}});
        let issues = ["speech_ja.examples[1]: no markup".to_owned(), "name.ko: too long".to_owned()];
        let html = fields(&card, &issues);
        assert!(html.contains("<p class=\"field wrong\"><label for=\"card-name-ko\""), "{html}");
        assert!(html.contains("<p class=\"field wrong\"><label for=\"card-speech_ja-examples\""));
        assert!(html.contains("<p class=\"field\"><label for=\"card-name-ja\""));
        assert!(!html.contains("<script>") && !html.contains("<b>"));
        assert!(html.contains("<option value=\"ja\" selected>Japanese</option>"));
        let back = value(&submitted(&html));
        assert_eq!(back["name"]["ko"], "<b>\"루나\"</b>");
        assert_eq!(back["speech_ja"]["examples"], serde_json::json!(["a", "<script>"]));
        assert_eq!((back["format"].as_str(), back["default_language"].as_str()), (Some(FORMAT), Some("ja")));
        // A card with nothing in it is still a whole form.
        card = Value::Null;
        assert!(fields(&card, &[]).contains("name=\"voice.timbre\""));
    }

    #[test]
    fn list_lines_and_one_line_text_are_tidied() {
        let form = Form(vec![
            ("personality.traits".into(), " kind \r\n\r\n  shy\r\n".into()),
            ("concept".into(), "  a  girl\r\nwith a lantern ".into()),
            ("backstory".into(), "one\r\ntwo".into()),
        ]);
        let card = value(&form);
        assert_eq!(card["personality"]["traits"], serde_json::json!(["kind", "shy"]));
        assert_eq!(card["concept"], "a girl with a lantern");
        assert_eq!(card["backstory"], "one\ntwo");
        assert!(
            parts().iter().any(|(path, label)| path == "speech_ko.examples" && label == "Speaking Korean: Examples")
        );
    }
}

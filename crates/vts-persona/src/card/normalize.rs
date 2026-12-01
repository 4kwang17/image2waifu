//! Tidies what a model wrote before it becomes a card: the fixes that need
//! no judgement (trimming, list bullets, emoji in spoken lines, synonyms for
//! enum values, a list written as one string), so the model is only asked
//! to repair what is really wrong. Shapes that cannot be read become issues.

use std::collections::HashSet;

use serde_json::{Map, Value};

use super::schema::Schema;
use super::validate::Issue;
use crate::emotion::Emotion;
use crate::text::{is_emoji, plain_marks};

/// Tidies `value` in place to fit `schema`: unknown keys are dropped,
/// missing ones filled with empty values (the validator then says what is
/// missing). Returns the problems tidying could not fix.
pub(crate) fn normalize(value: &mut Value, schema: &Schema, path: &str) -> Vec<Issue> {
    let mut issues = Vec::new();
    walk(value, schema, path, &mut issues);
    issues
}

/// Tidies one entry of a list (a refined `speech_ko.examples[2]`) as the
/// whole list would tidy it: text, one line, no bullet, and for a spoken
/// line no emoji or wrapping quotes.
pub(crate) fn normalize_item(value: &mut Value, spoken: bool, path: &str) -> Vec<Issue> {
    let mut issues = Vec::new();
    walk(value, &Schema::Text { description: String::new(), multiline: false }, path, &mut issues);
    if let Value::String(text) = value {
        *text = clean_item(text, spoken);
    }
    issues
}

fn join(path: &str, key: &str) -> String {
    if path.is_empty() { key.to_owned() } else { format!("{path}.{key}") }
}

fn walk(value: &mut Value, schema: &Schema, path: &str, issues: &mut Vec<Issue>) {
    match schema {
        Schema::Object { properties, .. } => {
            let mut map = match value.take() {
                Value::Object(map) => map,
                Value::Null => Map::new(),
                _ => {
                    issues.push(Issue::new(path, "expected an object"));
                    Map::new()
                }
            };
            let mut out = Map::new();
            for (key, sub) in properties {
                let at = join(path, key);
                let mut v = map.remove(*key).unwrap_or(Value::Null);
                walk(&mut v, sub, &at, issues);
                out.insert((*key).to_owned(), v);
            }
            *value = Value::Object(out);
        }
        Schema::Text { multiline, .. } => {
            let text = match value.take() {
                Value::String(s) => s,
                Value::Null => String::new(),
                Value::Number(n) => n.to_string(),
                Value::Bool(b) => b.to_string(),
                Value::Array(items) => items.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(", "),
                Value::Object(_) => {
                    issues.push(Issue::new(path, "expected text"));
                    String::new()
                }
            };
            *value = Value::String(clean_text(&text, *multiline));
        }
        Schema::Enum { values, .. } => {
            let raw = match &*value {
                Value::String(s) => s.clone(),
                Value::Null => String::new(),
                other => other.to_string(),
            };
            match canonical_enum(values, &raw) {
                Some(v) => *value = Value::String(v.to_owned()),
                None => {
                    let message = if raw.is_empty() {
                        "missing".to_owned()
                    } else {
                        format!("must be one of {} (found {raw:?})", values.join(", "))
                    };
                    issues.push(Issue::new(path, message));
                    *value = Value::String(values[0].to_owned());
                }
            }
        }
        Schema::List { max, spoken, .. } => {
            let raw: Vec<String> = match value.take() {
                Value::Array(items) => items.into_iter().filter_map(item_text).collect(),
                Value::String(s) => split_list(&s, *spoken),
                Value::Null => Vec::new(),
                other => {
                    issues.push(Issue::new(path, format!("expected a list, found {other}")));
                    Vec::new()
                }
            };
            let mut seen = HashSet::new();
            let items: Vec<Value> = raw
                .iter()
                .map(|s| clean_item(s, *spoken))
                .filter(|s| !s.is_empty() && seen.insert(s.to_lowercase()))
                .take(*max)
                .map(Value::String)
                .collect();
            *value = Value::Array(items);
        }
    }
}

/// A list entry as text: a string, a number, or the first string in an
/// object (`{"line": "..."}`).
fn item_text(v: Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s),
        Value::Number(n) => Some(n.to_string()),
        Value::Object(map) => map.into_iter().find_map(|(_, v)| v.as_str().map(str::to_owned)),
        _ => None,
    }
}

/// A list a model wrote as one string: one entry per line, or for short
/// non-spoken entries also per comma.
fn split_list(s: &str, spoken: bool) -> Vec<String> {
    let lines: Vec<String> = s.lines().map(str::to_owned).filter(|l| !l.trim().is_empty()).collect();
    if lines.len() > 1 || spoken {
        return lines;
    }
    s.split([',', '、', '，', ';', '/']).map(str::to_owned).collect()
}

fn clean_text(s: &str, multiline: bool) -> String {
    let s = s.trim();
    if multiline {
        return s.to_owned();
    }
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// One list entry: no bullet or numbering, one line; spoken lines also lose
/// emoji and the quotes a model may wrap them in.
fn clean_item(s: &str, spoken: bool) -> String {
    let mut t = clean_text(s, false);
    for bullet in ["- ", "* ", "• ", "・", "· "] {
        if let Some(rest) = t.strip_prefix(bullet) {
            t = rest.trim_start().to_owned();
        }
    }
    // "1. " / "2) "
    let digits = t.chars().take_while(char::is_ascii_digit).count();
    if digits > 0 && digits <= 2 {
        let rest = &t[digits..];
        if let Some(rest) = rest.strip_prefix(". ").or_else(|| rest.strip_prefix(") ")) {
            t = rest.trim_start().to_owned();
        }
    }
    if spoken {
        t = plain_marks(&t).chars().filter(|&c| !is_emoji(c)).collect::<String>().trim().to_owned();
        for (open, close) in [('"', '"'), ('“', '”'), ('「', '」'), ('『', '』'), ('\'', '\''), ('‘', '’')]
        {
            let inner = t.strip_prefix(open).and_then(|r| r.strip_suffix(close));
            if let Some(inner) = inner
                && !inner.contains(open)
                && !inner.contains(close)
            {
                t = inner.trim().to_owned();
                break;
            }
        }
    }
    t
}

const SYNONYMS: &[(&str, &str)] = &[
    ("반말", "banmal"),
    ("casual", "banmal"),
    ("informal", "banmal"),
    ("plain", "banmal"),
    ("존댓말", "jondaetmal"),
    ("존대", "jondaetmal"),
    ("polite", "jondaetmal"),
    ("formal", "jondaetmal"),
    ("honorific", "jondaetmal"),
    ("해요체", "jondaetmal"),
    ("both", "mixed"),
    ("mix", "mixed"),
    ("혼용", "mixed"),
    ("혼합", "mixed"),
    ("混合", "mixed"),
    ("desumasu", "desu_masu"),
    ("desu/masu", "desu_masu"),
    ("です・ます", "desu_masu"),
    ("です・ます調", "desu_masu"),
    ("ですます", "desu_masu"),
    ("敬語", "desu_masu"),
    ("丁寧語", "desu_masu"),
    ("keigo", "desu_masu"),
    ("polite", "desu_masu"),
    ("formal", "desu_masu"),
    ("タメ口", "tameguchi"),
    ("ため口", "tameguchi"),
    ("tame_guchi", "tameguchi"),
    ("casual", "tameguchi"),
    ("plain", "tameguchi"),
    ("informal", "tameguchi"),
];

/// `raw` as one of `values`, reading case, spaces and hyphens loosely and
/// common synonyms (`반말` for banmal, `タメ口` for tameguchi, `happy` for
/// smile).
fn canonical_enum(values: &[&'static str], raw: &str) -> Option<&'static str> {
    let key: String =
        raw.trim().chars().map(|c| if c == '-' || c == ' ' { '_' } else { c.to_ascii_lowercase() }).collect();
    if key.is_empty() {
        return None;
    }
    if let Some(v) = values.iter().find(|v| **v == key) {
        return Some(v);
    }
    let synonym = SYNONYMS.iter().find(|(s, c)| (*s == key || *s == raw.trim()) && values.contains(c)).map(|(_, c)| *c);
    if let Some(c) = synonym {
        return values.iter().copied().find(|v| *v == c);
    }
    let emotion = Emotion::from_tag(&key)?.as_str();
    values.iter().copied().find(|v| *v == emotion)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::card::Language;
    use crate::card::schema::card_schema;

    #[test]
    fn tidies_a_sloppy_draft() {
        let schema = card_schema(Language::Korean);
        let mut v = json!({
            "appearance": {"summary": "  은발 소녀  ", "hair": "긴\n은발", "eyes": "파란 눈", "outfit": "원피스",
                           "accessories": "등불, 머리핀", "apparent_age": 17},
            "name": {"ko": "루미", "ja": "ルミ", "ja_reading": "るみ", "romanized": "Lumi", "extra": "dropped"},
            "concept": "등불지기",
            "personality": {"traits": ["- 다정함", "1. 호기심", "다정함", ""], "likes": ["차"], "dislikes": ["어둠"]},
            "backstory": "첫 줄.\n둘째 줄.",
            "speech_ko": {"level": "반말", "level_note": "", "first_person": "나", "endings": ["~거든"],
                          "catchphrases": [], "never_says": [],
                          "examples": ["\"안녕! 😀\"", "「좋아‼」", "그래.\n응."]},
            "speech_ja": {"politeness": "Desu-Masu", "politeness_note": "", "first_person": "わたし",
                          "endings": ["〜だよ"], "catchphrases": [], "never_says": [],
                          "examples": "やあ！\nうん。\nいいね。"},
            "voice": {"gender": "Female", "age": "teen", "pitch": "high", "timbre": "clear", "pace": "brisk",
                      "emotion": "cheerful"},
            "expressions": {"default": "Happy", "smile": "늘", "sad": "", "angry": "", "surprised": "", "shy": "",
                            "eyes_closed": ""}
        });
        let issues = normalize(&mut v, &schema, "");
        assert_eq!(issues, vec![]);
        assert_eq!(v["appearance"]["summary"], "은발 소녀");
        assert_eq!(v["appearance"]["hair"], "긴 은발");
        assert_eq!(v["appearance"]["accessories"], json!(["등불", "머리핀"]));
        assert_eq!(v["appearance"]["apparent_age"], "17");
        assert!(v["name"].get("extra").is_none());
        assert_eq!(v["personality"]["traits"], json!(["다정함", "호기심"]));
        assert_eq!(v["backstory"], "첫 줄.\n둘째 줄.");
        assert_eq!(v["speech_ko"]["level"], "banmal");
        assert_eq!(v["speech_ko"]["examples"], json!(["안녕!", "좋아!!", "그래. 응."]));
        assert_eq!(v["speech_ja"]["politeness"], "desu_masu");
        assert_eq!(v["speech_ja"]["examples"], json!(["やあ！", "うん。", "いいね。"]));
        assert_eq!(v["voice"]["extra"], "");
        assert_eq!(v["expressions"]["default"], "smile");
    }

    #[test]
    fn reports_what_it_cannot_fix() {
        let schema = card_schema(Language::Japanese);
        let mut v = json!({"speech_ko": {"level": "very polite", "examples": 5}, "concept": {"x": 1}, "name": "Lumi"});
        let issues: Vec<String> = normalize(&mut v, &schema, "").iter().map(ToString::to_string).collect();
        assert_eq!(
            issues,
            [
                "name: expected an object",
                "concept: expected text",
                "speech_ko.level: must be one of banmal, jondaetmal, mixed (found \"very polite\")",
                "speech_ko.examples: expected a list, found 5",
                "speech_ja.politeness: missing",
                "expressions.default: missing",
            ]
        );
        // Filled in, so it still reads as a card for the validator.
        assert_eq!(v["speech_ko"]["level"], "banmal");
        assert_eq!(v["speech_ko"]["examples"], json!([]));
        assert_eq!(v["name"]["ko"], "");
    }

    #[test]
    fn one_entry_is_tidied_like_its_list() {
        let mut v = json!("「やったね♪」");
        assert_eq!(normalize_item(&mut v, true, "speech_ja.examples[0]"), vec![]);
        assert_eq!(v, "やったね");
        let mut v = json!("- 「등불」");
        normalize_item(&mut v, false, "appearance.accessories[0]");
        assert_eq!(v, "「등불」");
        let mut v = json!({"x": 1});
        assert_eq!(normalize_item(&mut v, true, "p[0]")[0].message, "expected text");
    }

    #[test]
    fn caps_lists() {
        let schema = card_schema(Language::Korean);
        let mut v = json!({"speech_ko": {"examples": ["가", "나", "다", "라", "마", "바", "사"]}});
        normalize(&mut v, &schema, "");
        assert_eq!(v["speech_ko"]["examples"].as_array().unwrap().len(), 5);
    }
}

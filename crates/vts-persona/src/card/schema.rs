//! The JSON Schema a vision model fills in to draft a card, and field paths
//! (`speech_ko.examples[2]`) to name the part of a card to regenerate.
//!
//! The schema is written in the order a model should think in: what the
//! picture shows first, then the name, the character, the two speech
//! styles, the voice and the expressions. Constrained decoders generate
//! properties in schema order, so [`Schema`] keeps it on the wire.

use std::fmt;
use std::str::FromStr;

use serde::ser::{SerializeMap, SerializeSeq};
use serde::{Serialize, Serializer};
use serde_json::Value;

use super::Language;
use super::validate::limits;
use crate::emotion::Emotion;
use crate::llm::JsonSchema;

/// A JSON Schema node with its properties in order. Every object property
/// is required and no others are allowed, as OpenAI's strict mode wants.
#[derive(Debug, Clone, PartialEq)]
pub enum Schema {
    Text {
        description: String,
        /// May span lines (the backstory); other text is one line.
        multiline: bool,
    },
    Enum {
        values: Vec<&'static str>,
        description: String,
    },
    List {
        items: Box<Schema>,
        min: usize,
        max: usize,
        description: String,
        /// Lines the character says aloud (no emoji, no wrapping quotes).
        spoken: bool,
    },
    Object {
        properties: Vec<(&'static str, Schema)>,
        description: String,
    },
}

impl Schema {
    fn text(description: impl Into<String>) -> Self {
        Schema::Text { description: description.into(), multiline: false }
    }

    fn list(range: std::ops::RangeInclusive<usize>, description: impl Into<String>, spoken: bool) -> Self {
        Schema::List {
            items: Box::new(Schema::text("")),
            min: *range.start(),
            max: *range.end(),
            description: description.into(),
            spoken,
        }
    }

    fn object(description: impl Into<String>, properties: Vec<(&'static str, Schema)>) -> Self {
        Schema::Object { properties, description: description.into() }
    }

    pub fn description(&self) -> &str {
        match self {
            Schema::Text { description, .. }
            | Schema::Enum { description, .. }
            | Schema::List { description, .. }
            | Schema::Object { description, .. } => description,
        }
    }

    /// The node at `path`, if the schema has one.
    pub fn at(&self, path: &FieldPath) -> Option<&Schema> {
        let mut node = self;
        for segment in &path.segments {
            node = match (node, segment) {
                (Schema::Object { properties, .. }, Segment::Key(key)) => &properties.iter().find(|(k, _)| k == key)?.1,
                (Schema::List { items, max, .. }, Segment::Index(i)) if i < max => items,
                _ => return None,
            };
        }
        Some(node)
    }

    /// The schema as compact JSON text, properties in order.
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }

    /// The schema for a structured call.
    pub fn to_json_schema(&self, name: &str) -> JsonSchema {
        JsonSchema::new(name, self.to_json())
    }

    /// This object schema with only the properties on `paths` (a path that
    /// ends at a property keeps all of it). `None` when no path is in the
    /// schema.
    pub fn prune(&self, paths: &[FieldPath]) -> Option<Schema> {
        self.prune_at(paths, 0)
    }

    fn prune_at(&self, paths: &[FieldPath], depth: usize) -> Option<Schema> {
        if paths.iter().any(|p| p.segments.len() == depth) {
            return Some(self.clone());
        }
        let Schema::Object { properties, description } = self else { return None };
        let kept: Vec<(&'static str, Schema)> = properties
            .iter()
            .filter_map(|(key, sub)| {
                let below: Vec<FieldPath> = paths
                    .iter()
                    .filter(|p| matches!(p.segments.get(depth), Some(Segment::Key(k)) if k == key))
                    .cloned()
                    .collect();
                if below.is_empty() { None } else { Some((*key, sub.prune_at(&below, depth + 1)?)) }
            })
            .collect();
        (!kept.is_empty()).then(|| Schema::Object { properties: kept, description: description.clone() })
    }

    /// An object schema with the given properties (a wrapper for a part of
    /// a card).
    pub fn wrap(properties: Vec<(&'static str, Schema)>) -> Schema {
        Schema::object("", properties)
    }
}

impl Serialize for Schema {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        let describe = |map: &mut S::SerializeMap, d: &str| {
            if d.is_empty() { Ok(()) } else { map.serialize_entry("description", d) }
        };
        match self {
            Schema::Text { description, .. } => {
                map.serialize_entry("type", "string")?;
                describe(&mut map, description)?;
            }
            Schema::Enum { values, description } => {
                map.serialize_entry("type", "string")?;
                map.serialize_entry("enum", values)?;
                describe(&mut map, description)?;
            }
            Schema::List { items, min, max, description, .. } => {
                map.serialize_entry("type", "array")?;
                describe(&mut map, description)?;
                map.serialize_entry("items", items)?;
                map.serialize_entry("minItems", min)?;
                map.serialize_entry("maxItems", max)?;
            }
            Schema::Object { properties, description } => {
                map.serialize_entry("type", "object")?;
                describe(&mut map, description)?;
                map.serialize_entry("properties", &Properties(properties))?;
                map.serialize_entry("required", &Keys(properties))?;
                map.serialize_entry("additionalProperties", &false)?;
            }
        }
        map.end()
    }
}

struct Properties<'a>(&'a [(&'static str, Schema)]);

impl Serialize for Properties<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (k, v) in self.0 {
            map.serialize_entry(k, v)?;
        }
        map.end()
    }
}

struct Keys<'a>(&'a [(&'static str, Schema)]);

impl Serialize for Keys<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
        for (k, _) in self.0 {
            seq.serialize_element(k)?;
        }
        seq.end()
    }
}

/// The sections of a card a model writes. `format`, `version` and
/// `default_language` are set by the caller.
pub const SECTIONS: [&str; 9] =
    ["appearance", "name", "concept", "personality", "backstory", "speech_ko", "speech_ja", "voice", "expressions"];

/// The schema of everything a model writes in a card, with descriptive
/// text in `language`.
pub fn card_schema(language: Language) -> Schema {
    use limits::*;
    let lang = language.english_name();
    let emotions: Vec<&'static str> = Emotion::ALL.iter().map(|e| e.as_str()).collect();
    Schema::object(
        "",
        vec![
            (
                "appearance",
                Schema::object(
                    format!("What the picture shows, in {lang}. Describe only what is visible."),
                    vec![
                        ("summary", Schema::text(format!("One or two sentences on the overall look, in {lang}."))),
                        ("hair", Schema::text(format!("Hair colour, length and style, in {lang}."))),
                        ("eyes", Schema::text(format!("Eye colour and look, in {lang}."))),
                        ("outfit", Schema::text(format!("Clothes, in {lang}."))),
                        (
                            "accessories",
                            Schema::list(
                                ACCESSORIES,
                                format!("Things worn or held (hair clips, a lantern, ...), in {lang}; empty if none."),
                                false,
                            ),
                        ),
                        ("apparent_age", Schema::text(format!("How old the character looks, in {lang}."))),
                    ],
                ),
            ),
            (
                "name",
                Schema::object(
                    "One name that fits the character, written four ways. All four are the same name.",
                    vec![
                        ("ko", Schema::text("The name in Korean Hangul, e.g. 루나.")),
                        (
                            "ja",
                            Schema::text("The name in Japanese as written: katakana, hiragana or kanji, e.g. ルナ."),
                        ),
                        ("ja_reading", Schema::text("The reading of the Japanese name in kana only, e.g. るな.")),
                        ("romanized", Schema::text("The name in Latin letters, e.g. Luna.")),
                    ],
                ),
            ),
            ("concept", Schema::text(format!("One line, in {lang}: who the character is and what they do."))),
            (
                "personality",
                Schema::object(
                    "",
                    vec![
                        ("traits", Schema::list(TRAITS, format!("Short personality traits, in {lang}."), false)),
                        ("likes", Schema::list(LIKES, format!("Things the character likes, in {lang}."), false)),
                        (
                            "dislikes",
                            Schema::list(DISLIKES, format!("Things the character dislikes, in {lang}."), false),
                        ),
                    ],
                ),
            ),
            (
                "backstory",
                Schema::Text {
                    description: format!(
                        "Two to four sentences of history the character can talk about, in {lang}. It fits the picture."
                    ),
                    multiline: true,
                },
            ),
            (
                "speech_ko",
                Schema::object(
                    "How the character speaks Korean.",
                    vec![
                        (
                            "level",
                            Schema::Enum {
                                values: vec!["banmal", "jondaetmal", "mixed"],
                                description: "Speech level: banmal (반말, casual: lines end like ~어, ~야, ~거든), \
                                              jondaetmal (존댓말, polite: lines end in ~요 or ~습니다) or mixed. The \
                                              endings and example lines speak this level."
                                    .into(),
                            },
                        ),
                        (
                            "level_note",
                            Schema::text(
                                "In Korean: when each level is used, e.g. 처음 보는 사람에게는 존댓말, 친해지면 반말. \
                                 Empty unless the level is mixed.",
                            ),
                        ),
                        (
                            "first_person",
                            Schema::text(
                                "The first-person pronoun alone, in Hangul: 나, 저, 우리, or the character's own \
                                 name. No particle and no sentence: 나, not 나는 or 내가; 저, not 저예요.",
                            ),
                        ),
                        (
                            "endings",
                            Schema::list(
                                ENDINGS,
                                format!(
                                    "Characteristic sentence endings: short sentence-final forms after ~, at most \
                                     {ENDING_KO_CHARS} syllables, no spaces or punctuation, in the speech level: \
                                     ~거든, ~잖아, ~지 for banmal; ~요, ~거든요, ~답니다 for jondaetmal. Not whole \
                                     sentences: ~요, not 잘 자요!"
                                ),
                                true,
                            ),
                        ),
                        (
                            "catchphrases",
                            Schema::list(CATCHPHRASES, "Korean catchphrases said now and then; may be empty.", true),
                        ),
                        (
                            "never_says",
                            Schema::list(
                                NEVER_SAYS,
                                "In Korean: words, tones or topics the character never uses.",
                                false,
                            ),
                        ),
                        (
                            "examples",
                            Schema::list(
                                EXAMPLES,
                                "Three to five short lines the character says, in natural spoken Korean at the speech \
                                 level: for banmal every line ends in 반말 (~어, ~야, ~거든), for jondaetmal in ~요 or \
                                 ~습니다. They show the endings. No emoji, markdown or stage directions.",
                                true,
                            ),
                        ),
                    ],
                ),
            ),
            (
                "speech_ja",
                Schema::object(
                    "How the character speaks Japanese.",
                    vec![
                        (
                            "politeness",
                            Schema::Enum {
                                values: vec!["desu_masu", "tameguchi", "mixed"],
                                description: "Politeness: desu_masu (です・ます調: lines end in です or ます), \
                                              tameguchi (タメ口: lines end in plain forms such as 〜だよ, 〜だね) or \
                                              mixed. The 語尾 and example lines speak this politeness."
                                    .into(),
                            },
                        ),
                        (
                            "politeness_note",
                            Schema::text("In Japanese: when each style is used. Empty unless the politeness is mixed."),
                        ),
                        (
                            "first_person",
                            Schema::text(
                                "一人称 alone, in kana or kanji: わたし, あたし, 僕, うち, or the character's own name. \
                                 No particle and no sentence: 私, not 私は; 僕, not 僕です.",
                            ),
                        ),
                        (
                            "endings",
                            Schema::list(
                                ENDINGS,
                                format!(
                                    "語尾: short sentence-final forms after 〜, at most {ENDING_JA_CHARS} kana, no \
                                     spaces or punctuation, in the politeness: 〜だよ, 〜だね, 〜かな for tameguchi; \
                                     〜です, 〜ますね, 〜なのです for desu_masu. Not whole sentences: 〜です, not \
                                     おやすみです！"
                                ),
                                true,
                            ),
                        ),
                        (
                            "catchphrases",
                            Schema::list(
                                CATCHPHRASES,
                                "Japanese catchphrases (口癖) said now and then; may be empty.",
                                true,
                            ),
                        ),
                        (
                            "never_says",
                            Schema::list(
                                NEVER_SAYS,
                                "In Japanese: words, tones or topics the character never uses.",
                                false,
                            ),
                        ),
                        (
                            "examples",
                            Schema::list(
                                EXAMPLES,
                                "Three to five short lines the character says, in natural spoken Japanese at the \
                                 politeness: for desu_masu every line ends in です or ます, for tameguchi in plain forms \
                                 (〜だよ, 〜だね). They show the 語尾. No emoji, markdown or stage directions.",
                                true,
                            ),
                        ),
                    ],
                ),
            ),
            (
                "voice",
                Schema::object(
                    // No example values: small models copy them verbatim.
                    "The character's voice for a voice designer, as short English phrases chosen for this character \
                     from the picture and personality.",
                    vec![
                        ("gender", Schema::text("Female, Male or another short phrase, in English.")),
                        ("age", Schema::text("How old the voice sounds, in English.")),
                        ("pitch", Schema::text("How high or low the voice is and how it moves, in English.")),
                        ("timbre", Schema::text("The voice's colour and texture, in English.")),
                        ("pace", Schema::text("How fast the character speaks, in English.")),
                        ("emotion", Schema::text("The usual emotional colour of the voice, in English.")),
                        ("extra", Schema::text("Anything else about the voice, in English, or empty.")),
                    ],
                ),
            ),
            (
                "expressions",
                Schema::object(
                    format!(
                        "For each facial expression, the situations that bring it on (what happens, not how the face \
                         looks), in {lang}; empty if the character rarely shows it."
                    ),
                    vec![
                        (
                            "default",
                            Schema::Enum {
                                values: emotions,
                                description: "The resting expression: usually neutral, smile for a sunny character."
                                    .into(),
                            },
                        ),
                        ("smile", Schema::text(format!("What makes the character smile, in {lang}."))),
                        ("laugh", Schema::text(format!("What makes the character laugh out loud, in {lang}."))),
                        ("sad", Schema::text(format!("What makes the character sad, in {lang}."))),
                        ("angry", Schema::text(format!("What makes the character angry or sulk, in {lang}."))),
                        ("surprised", Schema::text(format!("What surprises the character, in {lang}."))),
                        ("shy", Schema::text(format!("What makes the character blush, in {lang}."))),
                        ("eyes_closed", Schema::text(format!("When the character closes the eyes, in {lang}."))),
                    ],
                ),
            ),
        ],
    )
}

/// A path to a part of a card: dot-separated keys with optional list
/// indices, e.g. `voice`, `speech_ko.examples` or `speech_ko.examples[2]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldPath {
    segments: Vec<Segment>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Segment {
    Key(String),
    Index(usize),
}

/// A field path that does not parse.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("bad field path {0:?}: use keys and list indices like speech_ko.examples[2]")]
pub struct FieldPathError(String);

impl FromStr for FieldPath {
    type Err = FieldPathError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let bad = || FieldPathError(s.to_owned());
        let mut segments = Vec::new();
        for part in s.trim().split('.') {
            let (key, mut rest) = part.split_once('[').map_or((part, ""), |(k, r)| (k, r));
            if key.is_empty() || !key.chars().all(|c| c.is_ascii_lowercase() || c == '_' || c.is_ascii_digit()) {
                return Err(bad());
            }
            segments.push(Segment::Key(key.to_owned()));
            if !rest.is_empty() {
                loop {
                    let (index, after) = rest.split_once(']').ok_or_else(bad)?;
                    segments.push(Segment::Index(index.parse().map_err(|_| bad())?));
                    if after.is_empty() {
                        break;
                    }
                    rest = after.strip_prefix('[').ok_or_else(bad)?;
                }
            }
        }
        Ok(Self { segments })
    }
}

impl fmt::Display for FieldPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, s) in self.segments.iter().enumerate() {
            match s {
                Segment::Key(k) if i == 0 => f.write_str(k)?,
                Segment::Key(k) => write!(f, ".{k}")?,
                Segment::Index(n) => write!(f, "[{n}]")?,
            }
        }
        Ok(())
    }
}

impl FieldPath {
    /// The path cut to its first `n` keys, list indices dropped:
    /// `speech_ko.examples[2]` → `speech_ko.examples` for 2.
    pub fn keys(&self, n: usize) -> FieldPath {
        let segments = self.segments.iter().filter(|s| matches!(s, Segment::Key(_))).take(n).cloned().collect();
        FieldPath { segments }
    }

    /// Whether `self` is `other` or inside it.
    pub fn is_within(&self, other: &FieldPath) -> bool {
        self.segments.starts_with(&other.segments)
    }

    /// The list index the path ends in (`speech_ko.examples[2]` → 2).
    pub fn index(&self) -> Option<usize> {
        match self.segments.last() {
            Some(Segment::Index(i)) => Some(*i),
            _ => None,
        }
    }

    /// The path without its last segment (`speech_ko.examples[2]` →
    /// `speech_ko.examples`); `None` for a section.
    pub fn parent(&self) -> Option<FieldPath> {
        let (_, parent) = self.segments.split_last()?;
        (!parent.is_empty()).then(|| FieldPath { segments: parent.to_vec() })
    }

    /// The top-level section the path is in, e.g. `speech_ko`.
    pub fn section(&self) -> &str {
        match self.segments.first() {
            Some(Segment::Key(k)) => k,
            _ => "",
        }
    }

    /// The value at this path.
    pub fn get<'a>(&self, value: &'a Value) -> Option<&'a Value> {
        let mut node = value;
        for s in &self.segments {
            node = match s {
                Segment::Key(k) => node.get(k)?,
                Segment::Index(i) => node.get(*i)?,
            };
        }
        Some(node)
    }

    /// Replaces the value at this path; a list index one past the end
    /// appends. False if the path does not exist.
    pub fn set(&self, value: &mut Value, new: Value) -> bool {
        let Some((last, parents)) = self.segments.split_last() else { return false };
        let mut node = value;
        for s in parents {
            node = match s {
                Segment::Key(k) => match node.get_mut(k) {
                    Some(n) => n,
                    None => return false,
                },
                Segment::Index(i) => match node.get_mut(*i) {
                    Some(n) => n,
                    None => return false,
                },
            };
        }
        match (last, node) {
            (Segment::Key(k), Value::Object(map)) if map.contains_key(k) => {
                map.insert(k.clone(), new);
                true
            }
            (Segment::Index(i), Value::Array(items)) if *i < items.len() => {
                items[*i] = new;
                true
            }
            (Segment::Index(i), Value::Array(items)) if *i == items.len() => {
                items.push(new);
                true
            }
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_is_strict_and_ordered() {
        let schema = card_schema(Language::Korean);
        let text = schema.to_json();
        let value: Value = serde_json::from_str(&text).unwrap();
        // Strict mode: every object requires all its properties, no others.
        fn check(v: &Value) {
            if v["type"] == "object" {
                assert_eq!(v["additionalProperties"], false);
                let props: Vec<&String> = v["properties"].as_object().unwrap().keys().collect();
                let required: Vec<&str> =
                    v["required"].as_array().unwrap().iter().map(|r| r.as_str().unwrap()).collect();
                let mut props: Vec<&str> = props.iter().map(|s| s.as_str()).collect();
                props.sort_unstable();
                let mut req = required.clone();
                req.sort_unstable();
                assert_eq!(props, req);
                for p in v["properties"].as_object().unwrap().values() {
                    check(p);
                }
            } else if v["type"] == "array" {
                check(&v["items"]);
            }
        }
        check(&value);
        // The text keeps the schema's order: the picture first.
        let at = |key: &str| text.find(&format!("\"{key}\":{{")).unwrap();
        assert!(at("appearance") < at("name") && at("name") < at("concept") && at("speech_ja") < at("voice"));
        assert!(text.contains(r#""required":["appearance","name","concept","personality","backstory","speech_ko","speech_ja","voice","expressions"]"#));
        let sections: Vec<&str> = match &schema {
            Schema::Object { properties, .. } => properties.iter().map(|(k, _)| *k).collect(),
            _ => unreachable!(),
        };
        assert_eq!(sections, SECTIONS);
        assert!(text.contains("in Korean"));
        assert!(card_schema(Language::Japanese).to_json().contains("in Japanese"));
    }

    #[test]
    fn schema_covers_every_card_field() {
        // Every field of a card but the header and the language is in the
        // schema, and nothing else.
        let card = serde_json::to_value(crate::card::tests::sample()).unwrap();
        let schema = card_schema(Language::Korean);
        fn walk(v: &Value, s: &Schema, at: &str) {
            match (v, s) {
                (Value::Object(map), Schema::Object { properties, .. }) => {
                    let mut keys: Vec<&str> = map.keys().map(String::as_str).collect();
                    let mut props: Vec<&str> = properties.iter().map(|(k, _)| *k).collect();
                    keys.sort_unstable();
                    props.sort_unstable();
                    assert_eq!(keys, props, "at {at}");
                    for (k, sub) in properties {
                        walk(&map[*k], sub, &format!("{at}.{k}"));
                    }
                }
                (Value::Array(_), Schema::List { .. })
                | (Value::String(_), Schema::Text { .. } | Schema::Enum { .. }) => {}
                _ => panic!("mismatch at {at}"),
            }
        }
        let mut body = card.as_object().unwrap().clone();
        for header in ["format", "version", "default_language"] {
            body.remove(header);
        }
        walk(&Value::Object(body), &schema, "");
    }

    #[test]
    fn field_paths() {
        let p: FieldPath = "speech_ko.examples[2]".parse().unwrap();
        assert_eq!(p.to_string(), "speech_ko.examples[2]");
        assert_eq!(p.section(), "speech_ko");
        for bad in ["", "a..b", "a[x]", "a[1", "Speech", "a[1]b", "a.[1]"] {
            assert!(bad.parse::<FieldPath>().is_err(), "{bad}");
        }
        let schema = card_schema(Language::Korean);
        assert!(matches!(schema.at(&p), Some(Schema::Text { .. })));
        assert!(matches!(schema.at(&"voice".parse().unwrap()), Some(Schema::Object { .. })));
        assert!(schema.at(&"voice.accent".parse().unwrap()).is_none());
        assert!(schema.at(&"speech_ko.examples[5]".parse().unwrap()).is_none());
        assert!(schema.at(&"concept[0]".parse().unwrap()).is_none());
    }

    #[test]
    fn prune_keeps_the_paths() {
        let schema = card_schema(Language::Korean);
        let paths: Vec<FieldPath> =
            ["speech_ja.examples", "voice", "speech_ja.endings"].iter().map(|p| p.parse().unwrap()).collect();
        let pruned: Value = serde_json::from_str(&schema.prune(&paths).unwrap().to_json()).unwrap();
        assert_eq!(pruned["required"], serde_json::json!(["speech_ja", "voice"]));
        assert_eq!(pruned["properties"]["speech_ja"]["required"], serde_json::json!(["endings", "examples"]));
        assert_eq!(pruned["properties"]["voice"]["required"].as_array().unwrap().len(), 7);
        assert!(schema.prune(&["nothing".parse().unwrap()]).is_none());
        let p: FieldPath = "speech_ko.examples[2]".parse().unwrap();
        assert_eq!((p.index(), p.parent().unwrap().to_string()), (Some(2), "speech_ko.examples".to_owned()));
        assert_eq!(p.parent().unwrap().index(), None);
        assert!("voice".parse::<FieldPath>().unwrap().parent().is_none());
        assert_eq!(p.keys(2).to_string(), "speech_ko.examples");
        assert_eq!(p.keys(1).to_string(), "speech_ko");
        assert!(p.is_within(&p.keys(1)) && !p.keys(1).is_within(&p));
    }

    #[test]
    fn get_and_set() {
        let mut v = serde_json::json!({"a": {"list": ["x", "y"]}});
        let p: FieldPath = "a.list[1]".parse().unwrap();
        assert_eq!(p.get(&v), Some(&Value::from("y")));
        assert!(p.set(&mut v, "z".into()));
        assert!("a.list[2]".parse::<FieldPath>().unwrap().set(&mut v, "w".into()));
        assert_eq!(v, serde_json::json!({"a": {"list": ["x", "z", "w"]}}));
        assert!(!"a.list[5]".parse::<FieldPath>().unwrap().set(&mut v, "q".into()));
        assert!(!"a.missing".parse::<FieldPath>().unwrap().set(&mut v, "q".into()));
    }
}

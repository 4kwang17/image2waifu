//! The character card: who the character is and how it talks, in one JSON
//! file (`*.persona.json`). docs/design/persona.md, section 1, is the
//! contract.

mod io;
pub(crate) mod normalize;
pub mod schema;
mod speech;
mod validate;

use std::fmt;

use serde::{Deserialize, Serialize};

pub use self::io::CardError;
pub use self::validate::{Issue, ValidationError, limits};
use crate::emotion::Emotion;

/// The `format` every card carries.
pub const FORMAT: &str = "vts-persona";
/// The card version this build reads and writes.
pub const VERSION: u32 = 1;

/// A character card. [`Card::from_json`] and [`Card::load`] validate what
/// they read; [`Card::validate`] checks a card built or edited in code.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Card {
    /// Always [`FORMAT`].
    pub format: String,
    /// Always [`VERSION`].
    pub version: u32,
    pub name: Name,
    /// One line: what the character is, e.g. "a lantern keeper who guides
    /// lost travellers at night".
    pub concept: String,
    pub personality: Personality,
    /// A few sentences of history the character can talk about.
    pub backstory: String,
    /// What the picture shows, so the character describes itself the same
    /// way every time.
    pub appearance: Appearance,
    pub speech_ko: SpeechKo,
    pub speech_ja: SpeechJa,
    /// What the voice stage designs the voice from.
    pub voice: Voice,
    /// The language the character speaks unless the user picks the other.
    /// The descriptive fields (concept, personality, backstory, appearance,
    /// expression hints) are written in it.
    pub default_language: Language,
    pub expressions: ExpressionHints,
}

/// The character's name in both languages.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Name {
    /// Korean (Hangul), e.g. `루나`.
    pub ko: String,
    /// Japanese as written, in kana or kanji, e.g. `月奈` or `ルナ`.
    pub ja: String,
    /// The Japanese reading in kana, e.g. `るな`.
    pub ja_reading: String,
    /// Latin letters, e.g. `Luna`.
    pub romanized: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Personality {
    /// 3 to 8 short traits, e.g. "curious", "a little stubborn".
    pub traits: Vec<String>,
    pub likes: Vec<String>,
    pub dislikes: Vec<String>,
}

/// What the picture shows.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Appearance {
    /// One or two sentences: the overall look.
    pub summary: String,
    pub hair: String,
    pub eyes: String,
    pub outfit: String,
    /// Things worn or held, e.g. "a paper lantern".
    pub accessories: Vec<String>,
    /// How old the character looks, e.g. "late teens".
    pub apparent_age: String,
}

/// Korean speech level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeechLevel {
    /// 반말: casual speech.
    Banmal,
    /// 존댓말: polite speech (-요 / -습니다).
    Jondaetmal,
    /// Both; [`SpeechKo::level_note`] says when each is used.
    Mixed,
}

/// How the character speaks Korean.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpeechKo {
    pub level: SpeechLevel,
    /// When the level changes (required for [`SpeechLevel::Mixed`]), e.g.
    /// "처음 보는 사람에게는 존댓말, 친해지면 반말".
    pub level_note: String,
    /// The first-person pronoun alone, with no particle: 나, 저, 우리, or
    /// the character's own name (루나).
    pub first_person: String,
    /// Characteristic sentence endings: short sentence-final forms, e.g.
    /// "~거든", "~잖아", "~답니다", in the speech level's style.
    pub endings: Vec<String>,
    /// Catchphrases, used sparingly.
    pub catchphrases: Vec<String>,
    /// Things the character never says (words, tones or topics).
    pub never_says: Vec<String>,
    /// 3 to 5 lines in the character's voice.
    pub examples: Vec<String>,
}

/// Japanese politeness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Politeness {
    /// です・ます調.
    DesuMasu,
    /// タメ口.
    Tameguchi,
    /// Both; [`SpeechJa::politeness_note`] says when each is used.
    Mixed,
}

/// How the character speaks Japanese.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpeechJa {
    pub politeness: Politeness,
    /// When the politeness changes (required for [`Politeness::Mixed`]).
    pub politeness_note: String,
    /// 一人称 alone, with no particle: 私, わたし, あたし, 僕, or the
    /// character's own name (ルナ).
    pub first_person: String,
    /// 語尾: short sentence-final forms, e.g. "〜だよ", "〜なのです", in the
    /// politeness's style.
    pub endings: Vec<String>,
    pub catchphrases: Vec<String>,
    pub never_says: Vec<String>,
    /// 3 to 5 lines in the character's voice.
    pub examples: Vec<String>,
}

/// The voice, as short English phrases. Qwen3-TTS VoiceDesign is trained on
/// English and Chinese instructions; [`Voice::instruction`] joins these into
/// the instruction the voice stage designs the voice from, in the style of
/// the Qwen3-TTS examples ("Male, 17 years old, tenor range, ...").
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Voice {
    /// e.g. "Female".
    pub gender: String,
    /// The age the voice sounds, e.g. "sounds about 17 years old".
    pub age: String,
    /// e.g. "high pitch with lively rises at phrase ends".
    pub pitch: String,
    /// e.g. "clear, bright and slightly airy timbre".
    pub timbre: String,
    /// e.g. "brisk, light pace".
    pub pace: String,
    /// The usual emotional colour, e.g. "cheerful and teasing, warm underneath".
    pub emotion: String,
    /// Anything else, or empty, e.g. "a soft breathy laugh between phrases".
    pub extra: String,
}

impl Voice {
    /// The VoiceDesign instruction: the phrases in order, joined with
    /// commas, ending in a period, e.g. "Female, sounds about 17 years old,
    /// high pitch, clear and bright timbre, brisk pace, cheerful and warm."
    pub fn instruction(&self) -> String {
        let parts = [&self.gender, &self.age, &self.pitch, &self.timbre, &self.pace, &self.emotion, &self.extra];
        let mut out = String::new();
        for part in parts {
            let part = part.trim().trim_end_matches(['.', ',', ';']).trim();
            if part.is_empty() {
                continue;
            }
            if !out.is_empty() {
                out.push_str(", ");
            }
            out.push_str(part);
        }
        if !out.is_empty() {
            out.push('.');
        }
        out
    }
}

/// A language the character speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Language {
    #[serde(rename = "ko")]
    Korean,
    #[serde(rename = "ja")]
    Japanese,
}

impl Language {
    /// `ko` or `ja`.
    pub fn code(self) -> &'static str {
        match self {
            Language::Korean => "ko",
            Language::Japanese => "ja",
        }
    }

    /// Reads `ko` / `ja` and their common spellings (`korean`, `한국어`,
    /// `日本語`, ...).
    pub fn parse(s: &str) -> Option<Language> {
        match s.trim().to_lowercase().as_str() {
            "ko" | "kr" | "kor" | "korean" | "ko-kr" | "한국어" | "韓国語" => Some(Language::Korean),
            "ja" | "jp" | "jpn" | "japanese" | "ja-jp" | "日本語" | "일본어" => Some(Language::Japanese),
            _ => None,
        }
    }

    /// The language's name in English, for prompts.
    pub fn english_name(self) -> &'static str {
        match self {
            Language::Korean => "Korean",
            Language::Japanese => "Japanese",
        }
    }
}

impl fmt::Display for Language {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

/// When the character shows each expression, in the card's default
/// language. An empty hint means the character rarely shows it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExpressionHints {
    /// The resting face: usually neutral, smile for a sunny character.
    pub default: Emotion,
    pub smile: String,
    /// Added after the first cards were written, so older cards without it
    /// still read.
    #[serde(default)]
    pub laugh: String,
    pub sad: String,
    pub angry: String,
    pub surprised: String,
    pub shy: String,
    pub eyes_closed: String,
}

impl ExpressionHints {
    /// The hint for `emotion`; empty for neutral.
    pub fn hint(&self, emotion: Emotion) -> &str {
        match emotion {
            Emotion::Neutral => "",
            Emotion::Smile => &self.smile,
            Emotion::Laugh => &self.laugh,
            Emotion::Sad => &self.sad,
            Emotion::Angry => &self.angry,
            Emotion::Surprised => &self.surprised,
            Emotion::Shy => &self.shy,
            Emotion::EyesClosed => &self.eyes_closed,
        }
    }
}

impl Card {
    /// The name in `language`: Hangul for Korean, the written form for
    /// Japanese.
    pub fn display_name(&self, language: Language) -> &str {
        match language {
            Language::Korean => &self.name.ko,
            Language::Japanese => &self.name.ja,
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A valid Korean-default card.
    pub(crate) fn sample() -> Card {
        Card::from_json(include_str!("../../tests/data/card_ko.json")).expect("sample card")
    }

    #[test]
    fn voice_instruction_joins_phrases() {
        let mut voice = sample().voice;
        voice.gender = "Female".into();
        voice.age = "sounds about 17 years old.".into();
        voice.pitch = "high pitch".into();
        voice.timbre = " clear and bright timbre ".into();
        voice.pace = "brisk pace".into();
        voice.emotion = "cheerful, warm underneath".into();
        voice.extra = String::new();
        assert_eq!(
            voice.instruction(),
            "Female, sounds about 17 years old, high pitch, clear and bright timbre, brisk pace, cheerful, warm underneath."
        );
    }

    #[test]
    fn language_codes() {
        assert_eq!(serde_json::to_string(&Language::Korean).unwrap(), "\"ko\"");
        assert_eq!(serde_json::from_str::<Language>("\"ja\"").unwrap(), Language::Japanese);
        assert_eq!(Language::parse("日本語"), Some(Language::Japanese));
        assert_eq!(Language::parse("Korean"), Some(Language::Korean));
        assert_eq!(Language::parse("fr"), None);
    }

    #[test]
    fn hints_by_emotion() {
        let card = sample();
        assert_eq!(card.expressions.hint(Emotion::Neutral), "");
        assert_eq!(card.expressions.hint(Emotion::Smile), card.expressions.smile);
        assert_eq!(card.display_name(Language::Japanese), card.name.ja);
    }
}

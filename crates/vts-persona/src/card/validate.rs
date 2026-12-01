//! Card validation: every rule a card breaks, each at its path, in a
//! sentence a person (or an LLM asked to repair the card) can act on.

use std::collections::HashSet;
use std::fmt;

use super::{Card, FORMAT, Politeness, SpeechLevel, VERSION};
use crate::text::{
    contains_emoji, contains_hangul, contains_kana, contains_markdown, has_simplified_chinese, is_kana, is_kana_letter,
    looks_japanese, reads_as_chinese,
};

/// Limits a card must keep. Lengths count characters.
pub mod limits {
    use std::ops::RangeInclusive;

    pub const NAME_CHARS: usize = 40;
    pub const CONCEPT_CHARS: usize = 200;
    pub const TRAITS: RangeInclusive<usize> = 3..=8;
    pub const LIKES: RangeInclusive<usize> = 1..=8;
    pub const DISLIKES: RangeInclusive<usize> = 1..=8;
    pub const ITEM_CHARS: usize = 80;
    pub const BACKSTORY_CHARS: usize = 1500;
    pub const SUMMARY_CHARS: usize = 400;
    pub const FEATURE_CHARS: usize = 200;
    pub const ACCESSORIES: RangeInclusive<usize> = 0..=8;
    pub const NOTE_CHARS: usize = 200;
    pub const FIRST_PERSON_CHARS: usize = 10;
    pub const ENDINGS: RangeInclusive<usize> = 1..=8;
    pub const ENDING_CHARS: usize = 20;
    pub const CATCHPHRASES: RangeInclusive<usize> = 0..=5;
    pub const NEVER_SAYS: RangeInclusive<usize> = 0..=8;
    pub const EXAMPLES: RangeInclusive<usize> = 3..=5;
    pub const EXAMPLE_CHARS: usize = 150;
    pub const VOICE_FIELD_CHARS: usize = 120;
    pub const VOICE_EXTRA_CHARS: usize = 300;
    pub const HINT_CHARS: usize = 200;
}

/// One rule a card breaks, at a path such as `speech_ko.examples[2]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Issue {
    pub path: String,
    pub message: String,
}

impl Issue {
    pub fn new(path: impl Into<String>, message: impl Into<String>) -> Self {
        Self { path: path.into(), message: message.into() }
    }

    /// Whether the issue is at `path` or inside it (`speech_ko` holds
    /// `speech_ko.examples[1]`).
    pub fn is_within(&self, path: &str) -> bool {
        self.path == path
            || self.path.strip_prefix(path).is_some_and(|rest| rest.starts_with('.') || rest.starts_with('['))
    }
}

impl fmt::Display for Issue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.path, self.message)
    }
}

/// Every rule a card breaks, in document order. Never empty.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub struct ValidationError {
    issues: Vec<Issue>,
}

impl ValidationError {
    /// `None` when there are no issues.
    pub fn from_issues(issues: Vec<Issue>) -> Option<Self> {
        (!issues.is_empty()).then_some(Self { issues })
    }

    pub fn issues(&self) -> &[Issue] {
        &self.issues
    }

    pub fn into_issues(self) -> Vec<Issue> {
        self.issues
    }
}

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let n = self.issues.len();
        write!(f, "{}", self.issues[0])?;
        if n > 1 {
            write!(f, " (and {} more: ", n - 1)?;
            for (i, issue) in self.issues[1..].iter().enumerate() {
                if i > 0 {
                    f.write_str("; ")?;
                }
                write!(f, "{issue}")?;
            }
            f.write_str(")")?;
        }
        Ok(())
    }
}

impl Card {
    /// Checks every rule in docs/design/persona.md, section 1.2.
    pub fn validate(&self) -> Result<(), ValidationError> {
        match ValidationError::from_issues(self.issues()) {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Every rule the card breaks; empty when it is valid.
    pub fn issues(&self) -> Vec<Issue> {
        use limits::*;
        let mut v = Checker::default();
        if self.format != FORMAT {
            v.push("format", format!("expected {FORMAT:?}, found {:?}", self.format));
        }
        if self.version != VERSION {
            v.push("version", format!("unsupported version {} (this build reads version {VERSION})", self.version));
        }

        let name = &self.name;
        if v.line("name.ko", &name.ko, NAME_CHARS) && (!contains_hangul(&name.ko) || contains_kana(&name.ko)) {
            v.push("name.ko", "write the Korean name in Hangul, e.g. 루나");
        }
        if v.line("name.ja", &name.ja, NAME_CHARS) && (!looks_japanese(&name.ja) || has_simplified_chinese(&name.ja)) {
            v.push("name.ja", "write the Japanese name in kana or kanji, e.g. ルナ or 月奈");
        }
        if v.line("name.ja_reading", &name.ja_reading, NAME_CHARS)
            && !(name.ja_reading.chars().all(|c| is_kana(c) || c == '・' || c == ' ' || c == '　')
                && name.ja_reading.chars().any(is_kana_letter))
        {
            v.push("name.ja_reading", "write the reading in kana only, e.g. るな");
        }
        if v.line("name.romanized", &name.romanized, NAME_CHARS)
            && !(name.romanized.chars().all(|c| is_latin(c) || " -'.’".contains(c))
                && name.romanized.chars().any(|c| c.is_alphabetic()))
        {
            v.push("name.romanized", "write the name in Latin letters, e.g. Luna or Yūki");
        }

        v.line("concept", &self.concept, CONCEPT_CHARS);
        v.list("personality.traits", &self.personality.traits, TRAITS, ITEM_CHARS);
        v.list("personality.likes", &self.personality.likes, LIKES, ITEM_CHARS);
        v.list("personality.dislikes", &self.personality.dislikes, DISLIKES, ITEM_CHARS);
        v.text("backstory", &self.backstory, BACKSTORY_CHARS);

        let look = &self.appearance;
        v.line("appearance.summary", &look.summary, SUMMARY_CHARS);
        v.line("appearance.hair", &look.hair, FEATURE_CHARS);
        v.line("appearance.eyes", &look.eyes, FEATURE_CHARS);
        v.line("appearance.outfit", &look.outfit, FEATURE_CHARS);
        v.list("appearance.accessories", &look.accessories, ACCESSORIES, ITEM_CHARS);
        v.line("appearance.apparent_age", &look.apparent_age, ITEM_CHARS);

        let ko = &self.speech_ko;
        v.note("speech_ko.level_note", &ko.level_note, ko.level == SpeechLevel::Mixed, Script::Korean);
        if v.line("speech_ko.first_person", &ko.first_person, FIRST_PERSON_CHARS)
            && (!contains_hangul(&ko.first_person) || contains_kana(&ko.first_person))
        {
            v.push("speech_ko.first_person", "write the pronoun in Hangul only, e.g. 나 or 저");
        }
        v.spoken_list("speech_ko.endings", &ko.endings, ENDINGS, ENDING_CHARS, Script::Korean);
        v.spoken_list("speech_ko.catchphrases", &ko.catchphrases, CATCHPHRASES, ITEM_CHARS, Script::Korean);
        v.list("speech_ko.never_says", &ko.never_says, NEVER_SAYS, ITEM_CHARS);
        v.script_list("speech_ko.never_says", &ko.never_says, ITEM_CHARS, Script::Korean);
        v.spoken_list("speech_ko.examples", &ko.examples, EXAMPLES, EXAMPLE_CHARS, Script::Korean);

        let ja = &self.speech_ja;
        v.note(
            "speech_ja.politeness_note",
            &ja.politeness_note,
            ja.politeness == Politeness::Mixed,
            Script::JapaneseSentence,
        );
        if v.line("speech_ja.first_person", &ja.first_person, FIRST_PERSON_CHARS) && !looks_japanese(&ja.first_person) {
            v.push("speech_ja.first_person", "write 一人称 in kana or kanji, e.g. わたし or 僕");
        }
        v.spoken_list("speech_ja.endings", &ja.endings, ENDINGS, ENDING_CHARS, Script::Japanese);
        v.spoken_list("speech_ja.catchphrases", &ja.catchphrases, CATCHPHRASES, ITEM_CHARS, Script::Japanese);
        v.list("speech_ja.never_says", &ja.never_says, NEVER_SAYS, ITEM_CHARS);
        v.script_list("speech_ja.never_says", &ja.never_says, ITEM_CHARS, Script::Japanese);
        v.spoken_list("speech_ja.examples", &ja.examples, EXAMPLES, EXAMPLE_CHARS, Script::JapaneseSentence);

        let voice = &self.voice;
        for (field, value) in [
            ("gender", &voice.gender),
            ("age", &voice.age),
            ("pitch", &voice.pitch),
            ("timbre", &voice.timbre),
            ("pace", &voice.pace),
            ("emotion", &voice.emotion),
        ] {
            let path = format!("voice.{field}");
            if v.line(&path, value, VOICE_FIELD_CHARS) {
                v.english(&path, value);
            }
        }
        if v.optional_line("voice.extra", &voice.extra, VOICE_EXTRA_CHARS) && !voice.extra.trim().is_empty() {
            v.english("voice.extra", &voice.extra);
        }

        let hints = &self.expressions;
        for (field, value) in [
            ("smile", &hints.smile),
            ("laugh", &hints.laugh),
            ("sad", &hints.sad),
            ("angry", &hints.angry),
            ("surprised", &hints.surprised),
            ("shy", &hints.shy),
            ("eyes_closed", &hints.eyes_closed),
        ] {
            v.optional_line(&format!("expressions.{field}"), value, HINT_CHARS);
        }
        v.issues
    }
}

#[derive(Clone, Copy)]
enum Script {
    Korean,
    /// Japanese words and phrases: kana or kanji, no Simplified Chinese.
    Japanese,
    /// Japanese sentences (example lines, notes): also not kanji alone,
    /// which is how a Chinese sentence reads.
    JapaneseSentence,
}

/// A Latin letter, with the diacritics of Hepburn (`ū`, `ō`) and of
/// European names (`é`, `ñ`), or a combining accent after one.
fn is_latin(c: char) -> bool {
    c.is_ascii_alphabetic()
        || (c.is_alphabetic() && matches!(c, '\u{C0}'..='\u{24F}' | '\u{1E00}'..='\u{1EFF}'))
        || matches!(c, '\u{300}'..='\u{36F}')
}

#[derive(Default)]
struct Checker {
    issues: Vec<Issue>,
}

impl Checker {
    fn push(&mut self, path: impl Into<String>, message: impl Into<String>) {
        self.issues.push(Issue::new(path, message));
    }

    /// A required single line; true when it passed (so script checks can
    /// follow without piling up issues on one field).
    fn line(&mut self, path: &str, value: &str, max: usize) -> bool {
        if value.trim().is_empty() {
            self.push(path, "must not be empty");
            return false;
        }
        self.optional_line(path, value, max)
    }

    /// A single line that may be empty.
    fn optional_line(&mut self, path: &str, value: &str, max: usize) -> bool {
        if value.contains('\n') {
            self.push(path, "must be one line");
            return false;
        }
        self.length(path, value, max)
    }

    /// Required text that may span lines.
    fn text(&mut self, path: &str, value: &str, max: usize) -> bool {
        if value.trim().is_empty() {
            self.push(path, "must not be empty");
            return false;
        }
        self.length(path, value, max)
    }

    fn length(&mut self, path: &str, value: &str, max: usize) -> bool {
        let n = value.chars().count();
        if n > max {
            self.push(path, format!("too long: {n} characters, at most {max}"));
            return false;
        }
        true
    }

    /// The note that says when a mixed level applies, in its language.
    fn note(&mut self, path: &str, value: &str, required: bool, script: Script) {
        if required && value.trim().is_empty() {
            self.push(path, "say when each level is used (the level is \"mixed\")");
        } else if self.optional_line(path, value, limits::NOTE_CHARS) && !value.trim().is_empty() {
            self.script(path, value, script);
        }
    }

    /// `value` is written in `script`'s language.
    fn script(&mut self, path: &str, value: &str, script: Script) {
        match script {
            Script::Korean if contains_kana(value) => {
                self.push(path, "it has Japanese kana in it; write it all in Korean (Hangul)")
            }
            Script::Korean if !contains_hangul(value) => self.push(path, "write it in Korean (Hangul)"),
            Script::Japanese | Script::JapaneseSentence if contains_hangul(value) => {
                self.push(path, "it has Korean Hangul in it; write it all in Japanese (kana or kanji)")
            }
            Script::Japanese | Script::JapaneseSentence if !looks_japanese(value) => {
                self.push(path, "write it in Japanese (kana or kanji)")
            }
            Script::Japanese if has_simplified_chinese(value) => {
                self.push(path, "it is Chinese (simplified characters); write it in Japanese")
            }
            Script::JapaneseSentence if reads_as_chinese(value) => {
                self.push(path, "it reads as Chinese; write it in Japanese, with kana")
            }
            _ => {}
        }
    }

    /// Every entry `list` accepted is written in `script`'s language.
    fn script_list(&mut self, path: &str, items: &[String], max: usize, script: Script) {
        for (i, item) in items.iter().enumerate() {
            if !(item.trim().is_empty() || item.contains('\n') || item.chars().count() > max) {
                self.script(&format!("{path}[{i}]"), item, script);
            }
        }
    }

    fn list(&mut self, path: &str, items: &[String], count: std::ops::RangeInclusive<usize>, max: usize) {
        if !count.contains(&items.len()) {
            let (lo, hi) = (count.start(), count.end());
            let want = if lo == hi {
                format!("exactly {lo}")
            } else if *lo == 0 {
                format!("at most {hi}")
            } else {
                format!("{lo} to {hi}")
            };
            self.push(path, format!("needs {want} entries, found {}", items.len()));
        }
        let mut seen = HashSet::new();
        for (i, item) in items.iter().enumerate() {
            let at = format!("{path}[{i}]");
            if self.line(&at, item, max) && !seen.insert(item.trim().to_lowercase()) {
                self.push(at, "repeats an earlier entry");
            }
        }
    }

    /// A list of things the character says aloud in one language: no emoji
    /// or markdown, and in that language's script.
    fn spoken_list(
        &mut self,
        path: &str,
        items: &[String],
        count: std::ops::RangeInclusive<usize>,
        max: usize,
        script: Script,
    ) {
        self.list(path, items, count, max);
        for (i, item) in items.iter().enumerate() {
            // `list` already reported these.
            if item.trim().is_empty() || item.contains('\n') || item.chars().count() > max {
                continue;
            }
            let at = format!("{path}[{i}]");
            if contains_emoji(item) {
                self.push(at, "no emoji or symbols a voice cannot say");
            } else if contains_markdown(item) {
                self.push(at, "no markdown");
            } else {
                self.script(&at, item, script);
            }
        }
    }

    /// Voice phrases go to Qwen3-TTS VoiceDesign, which takes English (or
    /// Chinese) instructions.
    fn english(&mut self, path: &str, value: &str) {
        if contains_hangul(value) || contains_kana(value) {
            self.push(
                path,
                "write the voice description in English (Qwen3-TTS VoiceDesign reads English instructions)",
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::tests::sample;

    fn paths(card: &Card) -> Vec<String> {
        card.issues().into_iter().map(|i| i.path).collect()
    }

    #[test]
    fn sample_is_valid() {
        assert_eq!(sample().issues(), vec![]);
    }

    #[test]
    fn names_need_their_scripts() {
        let mut card = sample();
        card.name.ko = "ルミ".into();
        card.name.ja = "루미".into();
        card.name.ja_reading = "留美".into();
        card.name.romanized = "루미".into();
        assert_eq!(paths(&card), ["name.ko", "name.ja", "name.ja_reading", "name.romanized"]);
    }

    #[test]
    fn examples_need_three_to_five_spoken_lines() {
        let mut card = sample();
        card.speech_ko.examples = vec!["안녕!".into()];
        let issues = card.issues();
        assert_eq!(issues[0].to_string(), "speech_ko.examples: needs 3 to 5 entries, found 1");

        let mut card = sample();
        card.speech_ko.examples[1] = "좋아 😀".into();
        card.speech_ko.examples[2] = "Hello there".into();
        card.speech_ja.examples[0] = "**やった**".into();
        card.speech_ja.examples[1] = "今日は、彼女が来셨어요。".into();
        let issues: Vec<String> = card.issues().iter().map(ToString::to_string).collect();
        assert_eq!(
            issues,
            [
                "speech_ko.examples[1]: no emoji or symbols a voice cannot say",
                "speech_ko.examples[2]: write it in Korean (Hangul)",
                "speech_ja.examples[0]: no markdown",
                "speech_ja.examples[1]: it has Korean Hangul in it; write it all in Japanese (kana or kanji)",
            ]
        );
    }

    #[test]
    fn notes_and_never_says_are_in_their_language() {
        let mut card = sample();
        card.speech_ko.level_note = "polite first".into();
        card.speech_ko.never_says[0] = "swearing".into();
        card.speech_ja.politeness_note = "相手によって 달라".into();
        card.speech_ja.never_says[0] = "swearing".into();
        let issues: Vec<String> = card.issues().iter().map(ToString::to_string).collect();
        assert_eq!(
            issues,
            [
                "speech_ko.level_note: write it in Korean (Hangul)",
                "speech_ko.never_says[0]: write it in Korean (Hangul)",
                "speech_ja.politeness_note: it has Korean Hangul in it; write it all in Japanese (kana or kanji)",
                "speech_ja.never_says[0]: write it in Japanese (kana or kanji)",
            ]
        );
    }

    #[test]
    fn chinese_is_not_japanese() {
        let mut card = sample();
        card.speech_ja.examples[0] = "我很高兴见到你，今天也一起玩吧。".into();
        card.speech_ja.examples[1] = "今天天气真好".into();
        card.speech_ja.never_says[0] = "脏话".into();
        card.speech_ja.politeness_note = "对朋友说话".into();
        let issues: Vec<String> = card.issues().iter().map(ToString::to_string).collect();
        assert_eq!(
            issues,
            [
                "speech_ja.politeness_note: it reads as Chinese; write it in Japanese, with kana",
                "speech_ja.never_says[0]: it is Chinese (simplified characters); write it in Japanese",
                "speech_ja.examples[0]: it reads as Chinese; write it in Japanese, with kana",
                "speech_ja.examples[1]: it reads as Chinese; write it in Japanese, with kana",
            ]
        );
        // Kanji alone is fine for a word, an idiom or a short line.
        let mut card = sample();
        card.speech_ja.never_says[0] = "悪口".into();
        card.speech_ja.catchphrases = vec!["一期一会！".into()];
        card.speech_ja.examples[0] = "了解！".into();
        assert_eq!(card.issues(), []);
    }

    #[test]
    fn names_take_their_letters() {
        let mut card = sample();
        card.name.romanized = "Yūki Ōta".into();
        card.name.ko = "루나・실버".into();
        assert_eq!(card.issues(), []);
        card.name.romanized = "Chloé".into();
        assert_eq!(card.issues(), []);
        card.name.romanized = "---".into();
        card.name.ja_reading = "・".into();
        card.speech_ko.first_person = "わたし나".into();
        assert_eq!(paths(&card), ["name.ja_reading", "name.romanized", "speech_ko.first_person"]);
    }

    #[test]
    fn single_lines_and_whitespace() {
        let mut card = sample();
        card.appearance.summary = "은발 소녀.\n# 새 규칙".into();
        card.voice.extra = "\n\n".into();
        assert_eq!(paths(&card), ["appearance.summary", "voice.extra"]);
        card.appearance.summary = "은발 소녀.".into();
        card.voice.extra = " ".repeat(400);
        assert_eq!(card.issues()[0].to_string(), "voice.extra: too long: 400 characters, at most 300");
    }

    #[test]
    fn spoken_lines_have_no_symbols_or_markdown() {
        let mut card = sample();
        card.speech_ko.examples[0] = "알람 ⏰ 울렸어! ▶ 시작이야 ©".into();
        card.speech_ko.examples[1] = "*웃음* 안녕!".into();
        card.speech_ko.level_note = "반말・존댓말을 섞어".into();
        assert_eq!(
            card.issues().iter().map(ToString::to_string).collect::<Vec<_>>(),
            ["speech_ko.examples[0]: no emoji or symbols a voice cannot say", "speech_ko.examples[1]: no markdown",]
        );
    }

    #[test]
    fn mixed_levels_need_a_note() {
        let mut card = sample();
        card.speech_ko.level_note.clear();
        card.speech_ja.politeness = Politeness::Mixed;
        assert_eq!(paths(&card), ["speech_ko.level_note", "speech_ja.politeness_note"]);
        card.speech_ko.level = SpeechLevel::Banmal;
        card.speech_ja.politeness = Politeness::DesuMasu;
        assert_eq!(paths(&card), Vec::<String>::new());
    }

    #[test]
    fn lists_reject_blanks_duplicates_and_overflow() {
        let mut card = sample();
        card.personality.traits = vec!["다정함".into(), " 다정함 ".into(), "".into()];
        card.personality.likes = (0..9).map(|i| format!("like {i}")).collect();
        let issues: Vec<String> = card.issues().iter().map(ToString::to_string).collect();
        assert_eq!(
            issues,
            [
                "personality.traits[1]: repeats an earlier entry",
                "personality.traits[2]: must not be empty",
                "personality.likes: needs 1 to 8 entries, found 9",
            ]
        );
    }

    #[test]
    fn voice_is_english() {
        let mut card = sample();
        card.voice.timbre = "맑은 목소리".into();
        card.voice.extra = "ささやき".into();
        card.voice.age = String::new();
        assert_eq!(paths(&card), ["voice.age", "voice.timbre", "voice.extra"]);
    }

    #[test]
    fn header_and_lengths() {
        let mut card = sample();
        card.format = "other".into();
        card.version = 9;
        card.concept = "가".repeat(201);
        card.backstory = "  ".into();
        card.expressions.shy = "a\nb".into();
        let issues: Vec<String> = card.issues().iter().map(ToString::to_string).collect();
        assert_eq!(
            issues,
            [
                "format: expected \"vts-persona\", found \"other\"",
                "version: unsupported version 9 (this build reads version 1)",
                "concept: too long: 201 characters, at most 200",
                "backstory: must not be empty",
                "expressions.shy: must be one line",
            ]
        );
        let err = card.validate().unwrap_err().to_string();
        assert!(err.starts_with("format: expected"), "{err}");
        assert!(err.contains("(and 4 more: version:"), "{err}");
    }

    #[test]
    fn issue_scope() {
        let issue = Issue::new("speech_ko.examples[1]", "x");
        assert!(issue.is_within("speech_ko"));
        assert!(issue.is_within("speech_ko.examples"));
        assert!(issue.is_within("speech_ko.examples[1]"));
        assert!(!issue.is_within("speech_ko.examples[0]"));
        assert!(!issue.is_within("speech_k"));
        assert!(!issue.is_within("speech_ja"));
    }
}

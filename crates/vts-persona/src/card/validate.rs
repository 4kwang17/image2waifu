//! Card validation: every rule a card breaks, each at its path, in a
//! sentence a person (or an LLM asked to repair the card) can act on.

use std::collections::HashSet;
use std::fmt;

use super::speech::{
    Spoken, ending_problem, first_person_problem, japanese_ending_examples, japanese_level_problem,
    korean_ending_examples, korean_level_problem,
};
use super::{Card, FORMAT, Language, Politeness, SpeechLevel, VERSION};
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
    /// A pronoun or a self-name: わたくし and それがし are four characters,
    /// 이 언니 four, a short name such as 엘리자베스 five. The character's
    /// own name (`name.ko`, `name.ja`, `name.ja_reading`) may be longer.
    pub const FIRST_PERSON_CHARS: usize = 6;
    pub const ENDINGS: RangeInclusive<usize> = 1..=8;
    /// A Korean ending after its optional `~`: the longest in common use
    /// are four syllables (~더랍니다, ~사옵니다, ~더라고요); ~답니다 and
    /// ~거든요 are three. Five is already a verb with its ending
    /// (~하겠습니다). A short phrase written without spaces (잘자요) still
    /// fits: spaces and punctuation are what give most sentences away.
    pub const ENDING_KO_CHARS: usize = 4;
    /// A Japanese 語尾 after its optional `〜`: 〜でございます is six kana,
    /// the longest in common use; kana carry about half of what a Hangul
    /// syllable does, so the limit is higher than Korean's.
    pub const ENDING_JA_CHARS: usize = 6;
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
        // The pronoun's own length limit comes with its fix (speech.rs); a
        // sentence written for it gets that message, not a bare length.
        if v.line("speech_ko.first_person", &ko.first_person, EXAMPLE_CHARS) {
            if !contains_hangul(&ko.first_person) || contains_kana(&ko.first_person) {
                v.push("speech_ko.first_person", "write the pronoun in Hangul only, e.g. 나 or 저");
            } else if let Some(m) =
                first_person_problem(&ko.first_person, Language::Korean, &[&name.ko], ko.level == SpeechLevel::Banmal)
            {
                v.push("speech_ko.first_person", m);
            }
        }
        let examples = korean_ending_examples(ko.level);
        v.spoken_list("speech_ko.endings", &ko.endings, ENDINGS, ITEM_CHARS, Script::Korean, |e| {
            ending_problem(e, Language::Korean, examples)
        });
        v.level("speech_ko.endings", korean_level_problem(ko.level, &ko.endings, Spoken::Endings));
        v.spoken_list("speech_ko.catchphrases", &ko.catchphrases, CATCHPHRASES, ITEM_CHARS, Script::Korean, no_rule);
        v.level("speech_ko.catchphrases", korean_level_problem(ko.level, &ko.catchphrases, Spoken::Catchphrases));
        v.list("speech_ko.never_says", &ko.never_says, NEVER_SAYS, ITEM_CHARS);
        v.script_list("speech_ko.never_says", &ko.never_says, ITEM_CHARS, Script::Korean);
        v.spoken_list("speech_ko.examples", &ko.examples, EXAMPLES, EXAMPLE_CHARS, Script::Korean, no_rule);
        v.level("speech_ko.examples", korean_level_problem(ko.level, &ko.examples, Spoken::Lines));

        let ja = &self.speech_ja;
        v.note(
            "speech_ja.politeness_note",
            &ja.politeness_note,
            ja.politeness == Politeness::Mixed,
            Script::JapaneseSentence,
        );
        if v.line("speech_ja.first_person", &ja.first_person, EXAMPLE_CHARS) {
            if !looks_japanese(&ja.first_person) {
                v.push("speech_ja.first_person", "write 一人称 in kana or kanji, e.g. わたし or 僕");
            } else if let Some(m) =
                first_person_problem(&ja.first_person, Language::Japanese, &[&name.ja, &name.ja_reading], false)
            {
                v.push("speech_ja.first_person", m);
            }
        }
        let examples = japanese_ending_examples(ja.politeness);
        v.spoken_list("speech_ja.endings", &ja.endings, ENDINGS, ITEM_CHARS, Script::Japanese, |e| {
            ending_problem(e, Language::Japanese, examples)
        });
        v.level("speech_ja.endings", japanese_level_problem(ja.politeness, &ja.endings, Spoken::Endings));
        v.spoken_list("speech_ja.catchphrases", &ja.catchphrases, CATCHPHRASES, ITEM_CHARS, Script::Japanese, no_rule);
        v.level(
            "speech_ja.catchphrases",
            japanese_level_problem(ja.politeness, &ja.catchphrases, Spoken::Catchphrases),
        );
        v.list("speech_ja.never_says", &ja.never_says, NEVER_SAYS, ITEM_CHARS);
        v.script_list("speech_ja.never_says", &ja.never_says, ITEM_CHARS, Script::Japanese);
        v.spoken_list("speech_ja.examples", &ja.examples, EXAMPLES, EXAMPLE_CHARS, Script::JapaneseSentence, no_rule);
        v.level("speech_ja.examples", japanese_level_problem(ja.politeness, &ja.examples, Spoken::Lines));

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

/// No rule beyond the list's own (for [`Checker::spoken_list`]).
fn no_rule(_: &str) -> Option<String> {
    None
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
    /// or markdown, in that language's script, and whatever `rule` says of
    /// an entry (an ending is a short sentence-final form).
    fn spoken_list(
        &mut self,
        path: &str,
        items: &[String],
        count: std::ops::RangeInclusive<usize>,
        max: usize,
        script: Script,
        rule: impl Fn(&str) -> Option<String>,
    ) {
        self.list(path, items, count, max);
        for (i, item) in items.iter().enumerate() {
            // `list` already reported these.
            if item.trim().is_empty() || item.contains('\n') || item.chars().count() > max {
                continue;
            }
            let at = format!("{path}[{i}]");
            let before = self.issues.len();
            if contains_emoji(item) {
                self.push(at, "no emoji or symbols a voice cannot say");
            } else if contains_markdown(item) {
                self.push(at, "no markdown");
            } else {
                self.script(&at, item, script);
            }
            if self.issues.len() == before
                && let Some(message) = rule(item)
            {
                self.push(format!("{path}[{i}]"), message);
            }
        }
    }

    /// A speech level the lines or endings at `path` do not speak.
    fn level(&mut self, path: &str, problem: Option<String>) {
        if let Some(message) = problem {
            self.push(path, message);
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
        // The levels the sample's lines speak.
        card.speech_ko.level = SpeechLevel::Banmal;
        card.speech_ja.politeness = Politeness::Tameguchi;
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

    fn strings(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn speech_takes_a_pronoun_endings_and_its_level() {
        // Qwen3-VL-8B's draft of the silver-haired girl, which the rules
        // before these let through.
        let mut card = sample();
        card.name.ko = "에리나".into();
        card.name.ja = "エリナ".into();
        card.name.ja_reading = "えりな".into();
        card.speech_ko.level = SpeechLevel::Banmal;
        card.speech_ko.level_note = "말투는 친근하고 부드러운 톤".into();
        card.speech_ko.first_person = "저는 에리나예요".into();
        card.speech_ko.endings = strings(&["잘 자요!", "다음 방송에 또 뵙겠습니다!"]);
        card.speech_ko.catchphrases =
            strings(&["빛나는 빛이 여러분을 감싸겠습니다!", "꿈을 실현해줄 수 있기를 바라요!"]);
        card.speech_ko.examples = strings(&[
            "여러분, 오늘 밤의 별이 너무 예뻐요!",
            "저의 마법의 빛으로 여러분을 따뜻하게 감싸겠습니다!",
            "잠자리에 들기 전에, 꿈을 빛나게 해줄게요!",
        ]);
        card.speech_ja.politeness = Politeness::Mixed;
        card.speech_ja.politeness_note = "丁寧語と口語を混ぜて話す。".into();
        card.speech_ja.first_person = "私はエリナです".into();
        card.speech_ja.endings = strings(&["おやすみです！", "また次回お待ちしています！"]);
        let issues: Vec<String> = card.issues().iter().map(ToString::to_string).collect();
        let sentence = |path: &str, examples: &str, value: &str| {
            format!(
                "{path}: write only a short sentence-final form, without spaces or punctuation, such as \
                 {examples}, not {value}"
            )
        };
        assert_eq!(
            issues,
            [
                "speech_ko.first_person: write the pronoun alone, not a sentence: 나, not 저는 에리나예요 (반말 says 나, \
                 not 저)"
                    .to_owned(),
                sentence("speech_ko.endings[0]", "~거든, ~잖아 or ~지", "잘 자요!"),
                sentence("speech_ko.endings[1]", "~거든, ~잖아 or ~지", "다음 방송에 또 뵙겠습니다!"),
                "speech_ko.endings: the level is banmal (반말) but most endings are polite (잘 자요!, 다음 방송에 또 \
                 뵙겠습니다!); list 반말 endings such as ~거든, ~잖아 or ~지"
                    .to_owned(),
                "speech_ko.catchphrases: the level is banmal (반말) but most catchphrases end politely (감싸겠습니다, \
                 바라요); rewrite each catchphrase as a full, natural line in 반말, as said to a close friend: drop the \
                 polite 요 and ~습니다 from every sentence, keep everything else"
                    .to_owned(),
                "speech_ko.examples: the level is banmal (반말) but most lines end politely (예뻐요, 감싸겠습니다, \
                 해줄게요); rewrite each line as a full, natural line in 반말, as said to a close friend: drop the \
                 polite 요 and ~습니다 from every sentence, keep everything else"
                    .to_owned(),
                "speech_ja.first_person: write the pronoun alone, not a sentence: 私, not 私はエリナです".to_owned(),
                sentence("speech_ja.endings[0]", "〜だよ, 〜ですね or 〜かな", "おやすみです！"),
                sentence("speech_ja.endings[1]", "〜だよ, 〜ですね or 〜かな", "また次回お待ちしています！"),
            ]
        );

        // The 8B's other draft wrote the pronoun with its particle.
        let mut card = sample();
        card.speech_ko.first_person = "나는".into();
        card.speech_ja.first_person = "私は".into();
        assert_eq!(
            card.issues().iter().map(ToString::to_string).collect::<Vec<_>>(),
            [
                "speech_ko.first_person: write the pronoun alone, without a particle: 나, not 나는",
                "speech_ja.first_person: write the pronoun alone, without a particle: 私, not 私は",
            ]
        );

        // The 2B's draft: jondaetmal, polite lines, 반말 endings.
        let mut card = sample();
        card.speech_ko.level = SpeechLevel::Jondaetmal;
        card.speech_ko.endings = strings(&["거든", "아냐", "답니다"]);
        card.speech_ko.examples =
            strings(&["안녕하세요, 오늘은 좋은 날이에요.", "이건 정말 좋아요.", "사랑하는 사람에게는 진심을 담아요."]);
        assert_eq!(paths(&card), ["speech_ko.endings"]);
        // Japanese the other way round: desu_masu over タメ口 lines.
        let mut card = sample();
        card.speech_ja.politeness = Politeness::DesuMasu;
        card.speech_ja.endings = strings(&["〜です", "〜ますね"]);
        assert_eq!(paths(&card), ["speech_ja.examples"]);
        assert!(
            card.issues()[0]
                .message
                .starts_with("the politeness is desu_masu (です・ます調) but most lines end in タメ口")
        );
    }

    #[test]
    fn speech_look_alikes_are_fine() {
        let mut card = sample();
        for (ko, ja) in [("나", "わたし"), ("저", "あたし"), ("우리", "僕"), ("루미", "うち"), ("이 몸", "ルミ")]
        {
            card.speech_ko.first_person = ko.into();
            card.speech_ja.first_person = ja.into();
            assert_eq!(card.issues(), [], "{ko} {ja}");
        }
        card.speech_ko.endings = strings(&["~거든", "~잖아", "~려나", "~지롱"]);
        card.speech_ja.endings = strings(&["〜だよ", "〜なのだ", "〜かしら", "〜だってば"]);
        assert_eq!(card.issues(), []);
        card.speech_ko.level = SpeechLevel::Jondaetmal;
        card.speech_ko.endings = strings(&["~답니다", "~거든요", "~잖아요"]);
        card.speech_ko.examples = strings(&["어서 오세요!", "오늘도 와 주셨네요.", "별이 참 예쁘죠?"]);
        card.speech_ja.politeness = Politeness::DesuMasu;
        card.speech_ja.endings = strings(&["〜なのです", "〜ですわ", "〜でございます"]);
        card.speech_ja.examples =
            strings(&["いらっしゃいませ！", "今夜も来てくださったんですね。", "星がきれいですわ。"]);
        assert_eq!(card.issues(), []);
        // The character's own name is fine at any length.
        card.name.ko = "크리스티나벨라".into();
        card.speech_ko.first_person = "크리스티나벨라".into();
        assert_eq!(card.issues(), []);
        card.speech_ko.first_person = "아름다운마법소녀".into();
        assert_eq!(paths(&card), ["speech_ko.first_person"]);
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

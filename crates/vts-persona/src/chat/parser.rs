//! The streaming reply parser: turns the character's reply, as it streams
//! in, into expression and pause events and speakable sentence chunks for
//! TTS.
//!
//! Ported from AIRI (MIT, https://github.com/moeru-ai/airi):
//! - packages/core-agent/src/runtime/llm-marker-parser.ts: markers are cut
//!   out of streamed text while a possibly unfinished marker at the end is
//!   held back, and a marker splits the speech so it plays where it was
//!   written;
//! - packages/pipelines-audio/src/processors/tts-chunker.ts: sentence ends
//!   for CJK and Latin text (hard punctuation, `.` inside numbers and tokens
//!   is not an end, `...` is an ellipsis, a chunk needs a minimum length and
//!   is cut at a maximum, soft punctuation such as `、` is where a long one
//!   is cut), and dropping `*narration*` a voice should not read;
//! - packages/pipelines-audio/src/llm-streaming-control/parsers/delay.ts:
//!   the pause marker.
//!
//! The marker syntax is this project's own: `[smile]`, `[pause 1.5]` (see
//! docs/design/persona.md, section 4.3).

use crate::emotion::Emotion;
use crate::text::{is_emoji, plain_marks, speakable_len};

/// What the character's reply asks the host to do, in order.
#[derive(Debug, Clone, PartialEq)]
pub enum ReplyEvent {
    /// Change the face: `Puppet::play_expression(id)`, or
    /// `stop_expression()` for neutral.
    Expression(Emotion),
    /// Wait this many seconds before the next speech.
    Pause(f32),
    /// Text for the TTS: one or more whole sentences, without markers,
    /// emoji or markdown.
    Speech(String),
    /// A bracketed marker the protocol does not know (`[laughs]`); it is
    /// neither spoken nor shown.
    UnknownTag(String),
}

/// How speech is cut into chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkOptions {
    /// A sentence with fewer speakable characters (letters and digits) waits
    /// to join the next one (`응.`, `うん。`): every TTS request has a fixed
    /// cost.
    pub min_chars: usize,
    /// A chunk that grows past this many characters without a sentence end
    /// is cut at soft punctuation (`,` `、`) or a space.
    pub max_chars: usize,
    /// Drop short parenthesised asides, `(웃음)`, `（笑）`, `(^^)`: stage
    /// directions a voice would read out (models write them despite the
    /// prompt).
    pub strip_asides: bool,
}

impl Default for ChunkOptions {
    fn default() -> Self {
        Self { min_chars: 3, max_chars: 120, strip_asides: true }
    }
}

/// A marker longer than this (characters between the brackets) is text.
const MAX_TAG: usize = 40;
/// A `*narration*` longer than this is not narration.
const MAX_NARRATION: usize = 80;
/// A parenthesised aside longer than this (characters inside) is speech.
const MAX_ASIDE: usize = 16;
/// Longest pause a marker can ask for, seconds.
pub const MAX_PAUSE: f32 = 5.0;
/// `[pause]` without a number.
pub const DEFAULT_PAUSE: f32 = 0.5;

/// Parses a reply as it streams in. Feed it deltas with
/// [`ReplyParser::push`] and call [`ReplyParser::finish`] at the end.
#[derive(Debug, Clone, Default)]
pub struct ReplyParser {
    /// Everything pushed, for the history.
    raw: String,
    /// What the chat window shows: no markers, thoughts or emoji.
    display: String,
    /// Text not yet past the marker stage (it may end in half a marker).
    input: String,
    in_think: bool,
    chunker: Chunker,
}

impl ReplyParser {
    pub fn new(options: ChunkOptions) -> Self {
        Self { chunker: Chunker { options, ..Chunker::default() }, ..Self::default() }
    }

    /// The events `delta` completes.
    pub fn push(&mut self, delta: &str) -> Vec<ReplyEvent> {
        self.raw.push_str(delta);
        self.input.push_str(delta);
        let mut out = Vec::new();
        self.process(false, &mut out);
        out
    }

    /// The events left at the end of the reply.
    pub fn finish(&mut self) -> Vec<ReplyEvent> {
        let mut out = Vec::new();
        self.process(true, &mut out);
        self.chunker.finish(&mut out);
        out
    }

    /// The reply as received, markers included (what the history keeps, so
    /// the model sees its own markers).
    pub fn raw_text(&self) -> &str {
        &self.raw
    }

    /// The reply as the chat window shows it.
    pub fn display_text(&self) -> &str {
        self.display.trim()
    }

    fn process(&mut self, finishing: bool, out: &mut Vec<ReplyEvent>) {
        loop {
            if self.input.is_empty() {
                return;
            }
            if self.in_think {
                if let Some(end) = self.input.find("</think>") {
                    self.input.drain(..end + "</think>".len());
                    self.in_think = false;
                    continue;
                }
                if finishing {
                    self.input.clear();
                } else {
                    // Keep a tail that may be the start of "</think>".
                    let keep = tail_start(&self.input, "</think>".len() - 1);
                    self.input.drain(..keep);
                }
                return;
            }
            let specials: &[char] = if self.chunker.options.strip_asides {
                &['[', '［', '<', '*', '(', '（']
            } else {
                &['[', '［', '<', '*']
            };
            let Some(at) = self.input.find(specials) else {
                let text = std::mem::take(&mut self.input);
                self.text(&text, out);
                return;
            };
            if at > 0 {
                let text: String = self.input.drain(..at).collect();
                self.text(&text, out);
            }
            match markup(&self.input, finishing) {
                Markup::Wait => return,
                Markup::Tag(len) => {
                    let tag: String = self.input.drain(..len).collect();
                    let inner = tag.trim_start_matches(['[', '［']).trim_end_matches([']', '］']);
                    let event = parse_tag(inner);
                    self.chunker.flush(out);
                    out.push(event);
                }
                Markup::Skip(len) => {
                    self.input.drain(..len);
                }
                Markup::Literal(len) => {
                    let text: String = self.input.drain(..len).collect();
                    self.text(&text, out);
                }
                Markup::Think(len) => {
                    self.input.drain(..len);
                    self.in_think = true;
                }
            }
        }
    }

    fn text(&mut self, text: &str, out: &mut Vec<ReplyEvent>) {
        let clean: String = plain_marks(text).chars().filter(|&c| !is_emoji(c) && c != '`').collect();
        for c in clean.chars() {
            // Removed markers and emoji leave the spaces around them; keep one.
            if c == ' ' && (self.display.is_empty() || self.display.ends_with([' ', '\n'])) {
                continue;
            }
            self.display.push(c);
        }
        self.chunker.push(&clean, out);
    }
}

/// Parses a whole reply at once.
pub fn parse_reply(text: &str, options: ChunkOptions) -> Vec<ReplyEvent> {
    let mut parser = ReplyParser::new(options);
    let mut events = parser.push(text);
    events.extend(parser.finish());
    events
}

/// The byte index where the last `chars` characters of `s` start.
fn tail_start(s: &str, chars: usize) -> usize {
    s.char_indices().rev().nth(chars.saturating_sub(1)).map_or(0, |(i, _)| i)
}

enum Markup {
    /// Need more text to decide.
    Wait,
    /// A `[...]` marker of this many bytes.
    Tag(usize),
    /// Drop this many bytes.
    Skip(usize),
    /// This many bytes are plain text.
    Literal(usize),
    /// `<think>`: drop it and what follows up to `</think>`.
    Think(usize),
}

/// What the special character `s` starts with begins.
fn markup(s: &str, finishing: bool) -> Markup {
    let Some(first) = s.chars().next() else { return Markup::Wait };
    let one = first.len_utf8();
    match first {
        '[' | '［' => {
            for (n, (i, c)) in s.char_indices().skip(1).enumerate() {
                match c {
                    ']' | '］' => return Markup::Tag(i + c.len_utf8()),
                    '\n' | '[' | '［' => return Markup::Literal(one),
                    _ if n >= MAX_TAG => return Markup::Literal(one),
                    _ => {}
                }
            }
            // Unclosed: wait, or at the end drop the bracket.
            if finishing { Markup::Skip(one) } else { Markup::Wait }
        }
        '<' => {
            for (tag, think) in [("<think>", true), ("</think>", false)] {
                if s.starts_with(tag) {
                    return if think { Markup::Think(tag.len()) } else { Markup::Skip(tag.len()) };
                }
                if !finishing && tag.starts_with(s) {
                    return Markup::Wait;
                }
            }
            Markup::Literal(one)
        }
        '(' | '（' => {
            for (n, (i, c)) in s.char_indices().skip(1).enumerate() {
                match c {
                    ')' | '）' => return Markup::Skip(i + c.len_utf8()),
                    '\n' | '(' | '（' => return Markup::Literal(one),
                    _ if n >= MAX_ASIDE => return Markup::Literal(one),
                    _ => {}
                }
            }
            if finishing { Markup::Literal(one) } else { Markup::Wait }
        }
        '*' => {
            if s.starts_with("**") {
                return Markup::Skip(2); // bold: keep the words, drop the stars
            }
            let Some(next) = s[1..].chars().next() else {
                return if finishing { Markup::Skip(1) } else { Markup::Wait };
            };
            if next.is_whitespace() {
                return Markup::Skip(1);
            }
            // `*smiles*`: narration, not speech.
            for (n, (i, c)) in s.char_indices().skip(1).enumerate() {
                match c {
                    '*' => return Markup::Skip(i + 1),
                    '\n' => return Markup::Skip(1),
                    _ if n >= MAX_NARRATION => return Markup::Skip(1),
                    _ => {}
                }
            }
            if finishing { Markup::Skip(1) } else { Markup::Wait }
        }
        _ => Markup::Literal(one),
    }
}

/// What a marker means: `smile` (and its synonyms), `pause 1.5`, or
/// unknown.
pub fn parse_tag(inner: &str) -> ReplyEvent {
    let tag = inner.trim();
    let lower = tag.to_lowercase();
    for word in ["pause", "wait", "delay", "break"] {
        if let Some(rest) = lower.strip_prefix(word) {
            let rest = rest.trim_start_matches([' ', ':', '=']).trim();
            let number = rest.trim_end_matches(|c: char| c.is_ascii_alphabetic()).trim();
            if rest.is_empty() {
                return ReplyEvent::Pause(DEFAULT_PAUSE);
            }
            if let Ok(secs) = number.parse::<f32>()
                && secs.is_finite()
            {
                let secs = if rest.ends_with("ms") { secs / 1000.0 } else { secs };
                return ReplyEvent::Pause(secs.clamp(0.0, MAX_PAUSE));
            }
        }
    }
    match Emotion::from_tag(tag) {
        Some(e) => ReplyEvent::Expression(e),
        None => ReplyEvent::UnknownTag(tag.to_owned()),
    }
}

/// Cuts clean text into speakable chunks at sentence ends.
#[derive(Debug, Clone, Default)]
struct Chunker {
    options: ChunkOptions,
    chunk: String,
    /// Bytes of `chunk` scanned without a usable sentence end.
    pos: usize,
    /// Quotes and brackets open at `pos`.
    quotes: Vec<char>,
}

fn is_terminator(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '。' | '！' | '？' | '…' | '‥' | '~' | '～' | '．' | '｡')
}

fn is_opener(c: char) -> bool {
    matches!(c, '「' | '『' | '（' | '(' | '“' | '‘' | '【' | '〈' | '《' | '〔' | '"')
}

fn is_closer(c: char) -> bool {
    matches!(c, '」' | '』' | '）' | ')' | '”' | '’' | '】' | '〉' | '》' | '〕' | '"')
}

fn closes(quotes: &[char], c: char) -> bool {
    let Some(&open) = quotes.last() else { return false };
    matches!(
        (open, c),
        ('「', '」')
            | ('『', '』')
            | ('（', '）')
            | ('(', ')')
            | ('“', '”')
            | ('‘', '’')
            | ('【', '】')
            | ('〈', '〉')
            | ('《', '》')
            | ('〔', '〕')
            | ('"', '"')
    )
}

fn is_soft(c: char) -> bool {
    matches!(c, ',' | '、' | '，' | ';' | '；' | ':' | '：' | '─' | '—')
}

impl Chunker {
    fn push(&mut self, text: &str, out: &mut Vec<ReplyEvent>) {
        self.chunk.push_str(text);
        self.scan(false, out);
    }

    fn finish(&mut self, out: &mut Vec<ReplyEvent>) {
        self.scan(true, out);
        self.flush(out);
    }

    /// Emits everything held as one chunk (before a marker, or at the end).
    fn flush(&mut self, out: &mut Vec<ReplyEvent>) {
        let end = self.chunk.len();
        self.emit(end, out);
        self.quotes.clear();
    }

    fn emit(&mut self, end: usize, out: &mut Vec<ReplyEvent>) {
        let head: String = self.chunk.drain(..end).collect();
        self.pos = 0;
        self.trim_start();
        if let Some(text) = clean_speech(&head) {
            out.push(ReplyEvent::Speech(text));
        }
    }

    /// Drops the spaces a new chunk starts with (they would count towards
    /// its length).
    fn trim_start(&mut self) {
        let spaces = self.chunk.len() - self.chunk.trim_start().len();
        self.chunk.drain(..spaces);
        self.pos = self.pos.saturating_sub(spaces);
    }

    fn scan(&mut self, finishing: bool, out: &mut Vec<ReplyEvent>) {
        while let Some(end) = self.next_boundary(finishing) {
            if speakable_len(&self.chunk[..end]) >= self.options.min_chars {
                self.emit(end, out);
            } else {
                self.pos = end; // too short: joins the next sentence
            }
        }
        self.split_long(out);
    }

    /// The end (bytes) of the next sentence after `pos`, or `None` when the
    /// text so far has none or it is not yet decidable. Advances `pos` and
    /// `quotes` over what was decided.
    fn next_boundary(&mut self, finishing: bool) -> Option<usize> {
        let s = self.chunk.as_str();
        let mut i = self.pos;
        let mut quotes = self.quotes.clone();
        loop {
            let Some(c) = s[i..].chars().next() else {
                self.pos = i;
                self.quotes = quotes;
                return None;
            };
            if c == '\n' {
                // A line break ends the sentence and any quote.
                self.quotes.clear();
                return Some(i + 1);
            }
            if is_terminator(c) {
                let mut j = i;
                let mut q = quotes.clone();
                let mut count = 0;
                let mut only_tilde = true;
                let mut closed_quote = false;
                while let Some(d) = s[j..].chars().next() {
                    if is_terminator(d) {
                        count += 1;
                        only_tilde &= matches!(d, '~' | '～');
                    } else if closes(&q, d) {
                        q.pop();
                        closed_quote = true;
                    } else if !(q.is_empty() && is_closer(d) && d != '"') {
                        break;
                    }
                    j += d.len_utf8();
                }
                let next = s[j..].chars().next();
                if next.is_none() && !finishing {
                    // `.` may become `...` or `3.5`: wait for the next text.
                    self.pos = i;
                    self.quotes = quotes;
                    return None;
                }
                let prev = s[..i].chars().next_back();
                let in_number = c == '.'
                    && count == 1
                    && prev.is_some_and(|p| p.is_ascii_digit())
                    && next.is_some_and(|n| n.is_ascii_digit());
                let in_token = c == '.' && count == 1 && next.is_some_and(|n| n.is_ascii_alphanumeric());
                // `1~2`, `ね～え`: a tilde ends a sentence only before a space.
                let tilde_inside = only_tilde && next.is_some_and(|n| !n.is_whitespace());
                // `"정말?"라고`, `「行こう。」って`: a quoted sentence goes on
                // unless a space or the end follows the quote.
                let quote_goes_on = closed_quote && next.is_some_and(|n| !n.is_whitespace());
                if !in_number && !in_token && !tilde_inside && !quote_goes_on && q.is_empty() {
                    self.quotes = q;
                    return Some(j);
                }
                quotes = q;
                i = j;
                continue;
            }
            if closes(&quotes, c) {
                quotes.pop();
            } else if is_opener(c) {
                quotes.push(c);
            }
            i += c.len_utf8();
        }
    }

    /// Cuts the scanned part of a chunk that grew past `max_chars`.
    fn split_long(&mut self, out: &mut Vec<ReplyEvent>) {
        let max = self.options.max_chars.max(8);
        while self.chunk[..self.pos].chars().count() > max {
            let scanned = &self.chunk[..self.pos];
            let mut soft = None;
            let mut space = None;
            let mut hard = scanned.len();
            for (n, (i, c)) in scanned.char_indices().enumerate() {
                if n >= max {
                    hard = i;
                    break;
                }
                if n >= max / 3 {
                    if is_soft(c) {
                        soft = Some(i + c.len_utf8());
                    } else if c.is_whitespace() {
                        space = Some(i);
                    }
                }
            }
            let cut = soft.or(space).unwrap_or(hard);
            let head: String = self.chunk.drain(..cut).collect();
            self.pos -= cut;
            self.trim_start();
            if let Some(text) = clean_speech(&head) {
                out.push(ReplyEvent::Speech(text));
            }
        }
    }
}

/// Speech text: no marker brackets or markdown, one line, no leading
/// comma; `None` when nothing in it can be said.
fn clean_speech(s: &str) -> Option<String> {
    let t: String = s.chars().filter(|c| !matches!(c, '[' | ']' | '［' | '］' | '*' | '#' | '<' | '>' | '_')).collect();
    let t = t.split_whitespace().collect::<Vec<_>>().join(" ");
    let t = t.trim_start_matches(|c: char| is_soft(c) || c.is_whitespace() || (is_closer(c) && c != '"'));
    (speakable_len(t) > 0).then(|| t.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ReplyEvent::{Expression, Pause, Speech, UnknownTag};

    fn speech(s: &str) -> ReplyEvent {
        Speech(s.to_owned())
    }

    fn parse(text: &str) -> Vec<ReplyEvent> {
        parse_reply(text, ChunkOptions::default())
    }

    /// Every split of `text` into two deltas gives the same events.
    fn parse_split_everywhere(text: &str) -> Vec<ReplyEvent> {
        let whole = parse(text);
        let chars: Vec<(usize, char)> = text.char_indices().collect();
        for &(at, _) in &chars {
            let mut p = ReplyParser::new(ChunkOptions::default());
            let mut events = p.push(&text[..at]);
            events.extend(p.push(&text[at..]));
            events.extend(p.finish());
            assert_eq!(events, whole, "split at byte {at} of {text:?}");
        }
        // One character at a time.
        let mut p = ReplyParser::new(ChunkOptions::default());
        let mut events = Vec::new();
        for (_, c) in &chars {
            events.extend(p.push(&c.to_string()));
        }
        events.extend(p.finish());
        assert_eq!(events, whole, "char by char: {text:?}");
        whole
    }

    #[test]
    fn korean_reply() {
        let events =
            parse_split_everywhere("[smile] 어서 와! 오늘 밤길은 내가 밝혀 줄게. [surprised] 어, 그거 정말이야?");
        assert_eq!(
            events,
            [
                Expression(Emotion::Smile),
                speech("어서 와!"),
                speech("오늘 밤길은 내가 밝혀 줄게."),
                Expression(Emotion::Surprised),
                speech("어, 그거 정말이야?"),
            ]
        );
    }

    #[test]
    fn japanese_reply() {
        let events =
            parse_split_everywhere("[smile]わあ、来てくれたんだ！今日は何して遊ぶ？「星を見よう。」って言ってたよね。");
        assert_eq!(
            events,
            [
                Expression(Emotion::Smile),
                speech("わあ、来てくれたんだ！"),
                speech("今日は何して遊ぶ？"),
                speech("「星を見よう。」って言ってたよね。"),
            ]
        );
    }

    #[test]
    fn short_sentences_join_the_next() {
        let events = parse_split_everywhere("응. 알겠어! 네? 응! そうだね。");
        assert_eq!(events, [speech("응. 알겠어!"), speech("네? 응! そうだね。")]);
        // At the very end a short one still comes out.
        assert_eq!(parse("음..."), [speech("음...")]);
    }

    #[test]
    fn ellipses_numbers_and_tokens() {
        let events = parse_split_everywhere("그게... 사실은 3.5초 걸렸어. vtuber.studio 봤어? 1~2개 정도야~ 진짜로.");
        assert_eq!(
            events,
            [
                speech("그게... 사실은 3.5초 걸렸어."),
                speech("vtuber.studio 봤어?"),
                speech("1~2개 정도야~"),
                speech("진짜로.")
            ]
        );
        assert_eq!(parse("えっと……今日はね～え、晴れ！"), [speech("えっと……"), speech("今日はね～え、晴れ！")]);
    }

    #[test]
    fn quotes_hold_the_sentence() {
        let events = parse_split_everywhere("그가 \"정말? 대단해!\"라고 했어. 『また明日。』");
        assert_eq!(events, [speech("그가 \"정말? 대단해!\"라고 했어."), speech("『また明日。』")]);
        // A closing quote right after a sentence end stays with it.
        assert_eq!(parse("“정말 좋아!” 그럼 가자."), [speech("“정말 좋아!”"), speech("그럼 가자.")]);
    }

    #[test]
    fn markers_split_speech_in_order() {
        let events =
            parse_split_everywhere("[smile]오늘은 [shy] 칭찬 고마워. [pause 1.5][sad]근데 [unknown] 비가 와.[neutral]");
        assert_eq!(
            events,
            [
                Expression(Emotion::Smile),
                speech("오늘은"),
                Expression(Emotion::Shy),
                speech("칭찬 고마워."),
                Pause(1.5),
                Expression(Emotion::Sad),
                speech("근데"),
                UnknownTag("unknown".into()),
                speech("비가 와."),
                Expression(Emotion::Neutral),
            ]
        );
    }

    #[test]
    fn marker_spellings() {
        assert_eq!(parse_tag("Happy"), Expression(Emotion::Smile));
        assert_eq!(parse_tag(" eyes closed "), Expression(Emotion::EyesClosed));
        assert_eq!(parse_tag("pause"), Pause(DEFAULT_PAUSE));
        assert_eq!(parse_tag("pause 2s"), Pause(2.0));
        assert_eq!(parse_tag("Pause: 0.3"), Pause(0.3));
        assert_eq!(parse_tag("delay 1"), Pause(1.0));
        assert_eq!(parse_tag("wait 500ms"), Pause(0.5));
        assert_eq!(parse_tag("pause 99"), Pause(MAX_PAUSE));
        assert_eq!(parse_tag("웃음"), UnknownTag("웃음".into()));
        assert_eq!(parse("［smile］やった！"), [Expression(Emotion::Smile), speech("やった！")]);
    }

    #[test]
    fn brackets_that_are_not_markers() {
        let long = format!("[{}] 안녕!", "가".repeat(MAX_TAG + 5));
        assert_eq!(parse(&long), [speech(&format!("{} 안녕!", "가".repeat(MAX_TAG + 5)))]);
        assert_eq!(parse("배열 [1, 2\n안녕!"), [speech("배열 1, 2"), speech("안녕!")]);
        assert_eq!(parse("끝에 열린 괄호 ["), [speech("끝에 열린 괄호")]);
    }

    #[test]
    fn narration_emoji_markdown_and_thoughts() {
        let events = parse_split_everywhere(
            "<think>사용자가 인사했다. [smile]을 쓰자.</think>*손을 흔든다* **안녕!** 😀 반가워 ✨",
        );
        assert_eq!(events, [speech("안녕! 반가워")]); // "안녕!" alone is too short
        let mut p = ReplyParser::new(ChunkOptions::default());
        p.push("<think>hmm</think>[smile] 안녕 😀");
        p.finish();
        assert_eq!(p.display_text(), "안녕");
        assert_eq!(p.raw_text(), "<think>hmm</think>[smile] 안녕 😀");
        let mut q = ReplyParser::new(ChunkOptions::default());
        q.push("[smile] 좋아. [sad] 근데 😀 [pause] 비가 와.");
        assert_eq!(q.display_text(), "좋아. 근데 비가 와.");
        assert_eq!(parse("2 * 3 = 6이야."), [speech("2 3 = 6이야.")]);
        // ‼ is an emoji character but still ends the sentence.
        assert_eq!(parse_split_everywhere("진짜야‼ 대박⏰ 이거 봐 ▶"), [speech("진짜야!!"), speech("대박 이거 봐")]);
        assert_eq!(parse("a < b 맞지?"), [speech("a b 맞지?")]);
    }

    #[test]
    fn asides_are_dropped() {
        let events = parse_split_everywhere(
            "（笑） お前はいいの？ 좋아 (웃음) 정말이야! (이건 아주 긴 괄호 속 이야기라서 그대로 읽어) 끝.",
        );
        assert_eq!(
            events,
            [
                speech("お前はいいの？"),
                speech("좋아 정말이야!"),
                speech("(이건 아주 긴 괄호 속 이야기라서 그대로 읽어) 끝.")
            ]
        );
        let keep = ChunkOptions { strip_asides: false, ..ChunkOptions::default() };
        assert_eq!(parse_reply("좋아 (웃음) 정말이야!", keep), [speech("좋아 (웃음) 정말이야!")]);
        assert_eq!(parse("열린 괄호 (끝"), [speech("열린 괄호 (끝")]);
    }

    #[test]
    fn long_text_is_cut_at_soft_punctuation() {
        let options = ChunkOptions { min_chars: 3, max_chars: 20, strip_asides: true };
        let text = "오늘은 정말 날씨가 좋아서, 산책을 나가 볼까 생각했는데, 비가 올 것 같기도 하고 잘 모르겠어";
        let events = parse_reply(text, options);
        assert_eq!(
            events,
            [
                speech("오늘은 정말 날씨가 좋아서,"),
                speech("산책을 나가 볼까 생각했는데,"),
                speech("비가 올 것 같기도 하고 잘 모르겠어")
            ]
        );
        for e in &events {
            let ReplyEvent::Speech(s) = e else { unreachable!() };
            assert!(s.chars().count() <= 24, "{s}");
        }
        let unbroken = "가".repeat(50);
        let events = parse_reply(&unbroken, options);
        assert_eq!(events, [speech(&"가".repeat(20)), speech(&"가".repeat(20)), speech(&"가".repeat(10))]);
    }

    #[test]
    fn line_breaks_end_sentences() {
        assert_eq!(parse_split_everywhere("첫 번째 줄\n두 번째 줄\n\n"), [speech("첫 번째 줄"), speech("두 번째 줄")]);
    }

    #[test]
    fn nothing_to_say() {
        assert!(parse("").is_empty());
        assert!(parse("……」 😀").is_empty());
        assert_eq!(parse("[smile]"), [Expression(Emotion::Smile)]);
    }
}

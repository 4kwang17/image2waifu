//! The speech rules that have to read Korean and Japanese: a first person
//! is the pronoun alone, an ending is a short sentence-final form, and the
//! example lines, catchphrases and endings speak at the level the card
//! names. Each check returns a message for the person reviewing the card
//! and for the model asked to repair it, with the fix in it when the fix is
//! sure (`나, not 나는`). docs/design/persona.md, section 1.2, has the rules.
//!
//! The readings are lenient on purpose: a word they cannot place (a name,
//! a noun, an interjection) counts for nothing, and a level is reported
//! only when most of the lines that can be read contradict it.

use super::validate::limits;
use super::{Language, Politeness, SpeechLevel};
use crate::text::{is_han, is_kana};

/// Polite or plain speech.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Register {
    /// 존댓말 (~요, ~습니다) or です・ます.
    Polite,
    /// 반말 or タメ口.
    Plain,
}

/// Example lines, catchphrases or endings: what a level check reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Spoken {
    Lines,
    Catchphrases,
    Endings,
}

impl Spoken {
    /// The list, and one of its entries, for the messages.
    fn nouns(self) -> (&'static str, &'static str) {
        match self {
            Spoken::Lines => ("lines", "line"),
            Spoken::Catchphrases => ("catchphrases", "catchphrase"),
            Spoken::Endings => ("endings", "ending"),
        }
    }
}

/// Punctuation that makes a first person or an ending a sentence.
const SENTENCE_MARKS: &[char] = &['.', '!', '?', ',', '。', '！', '？', '、', '，', '．', '…', '‥'];
/// What ends a sentence in an example line.
const SENTENCE_ENDS: &[char] = &['.', '!', '?', '。', '！', '？', '．', '…', '‥'];
/// What sets off a vocative or an interjection at the end of a sentence
/// (`안녕하세요, 여러분!`).
const CLAUSE_BREAKS: &[char] = &[',', '、', '，'];

/// Leading marks an ending may be written with (`~거든`, `〜だよ`, `-거든`).
const TILDES: &[char] = &['~', '〜', '～', '-'];

// ----- first person -----

/// Korean words used for "I". `내` and `제` are the forms before 가 (내가,
/// 제가); a fix names 나 and 저 instead. `이 몸` ("this body", haughty) and
/// `이 언니` are the spaced self-references in common use.
const KO_PRONOUNS: &[&str] = &[
    "나",
    "저",
    "내",
    "제",
    "우리",
    "저희",
    "본인",
    "이몸",
    "이 몸",
    "소녀",
    "소인",
    "나님",
    "본좌",
    "짐",
    "언니",
    "누나",
    "오빠",
    "형",
    "이 언니",
    "이 누나",
    "이 오빠",
    "이 형",
];
/// Particles after a Korean pronoun (나는, 내가, 저도, 나의); which words
/// they are read after is [`korean_particle_stem`]'s business.
const KO_PARTICLES: &[&str] = &["께서", "는", "은", "이", "가", "도", "의", "를", "을"];
/// A copula or polite ending after any word (저예요, 루나입니다).
const KO_COPULAS: &[&str] = &["입니다", "이에요", "예요", "에요", "랍니다"];
/// Ends that are a copula only after a known pronoun or name (나야, 저요,
/// 루나다); names end in them too (마야, 아이다).
const KO_KNOWN_COPULAS: &[&str] = &["이야", "야", "이다", "다", "요"];

/// Japanese words used for 一人称.
const JA_PRONOUNS: &[&str] = &[
    "私",
    "わたし",
    "わたくし",
    "あたし",
    "あたくし",
    "僕",
    "ぼく",
    "ボク",
    "俺",
    "おれ",
    "オレ",
    "うち",
    "ウチ",
    "わし",
    "儂",
    "拙者",
    "吾輩",
    "我輩",
    "わがはい",
    "わらわ",
    "妾",
    "あたい",
    "おいら",
    "オイラ",
    "自分",
    "余",
    "朕",
    "某",
    "それがし",
    "我",
    "われ",
    "ワタシ",
    "アタシ",
    "ミー",
    "小生",
    "あちき",
    "わっち",
];
/// A copula or a polite verb end in Japanese (ルナです, 拙者でござる).
const JA_COPULAS: &[&str] = &["でございます", "でござる", "である", "でした", "です", "ます", "だよ", "だね", "だ"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FirstPerson {
    /// Spaces, sentence punctuation, a copula or more words.
    Sentence,
    /// A topic or subject particle after the pronoun.
    Particle,
    /// Quotes or brackets.
    Marks,
}

/// The humble Korean pronouns, which go with 존댓말, and what a 반말
/// speaker says instead.
const KO_HUMBLE: &[(&str, &str)] = &[("저", "나"), ("저희", "우리")];

/// What is wrong with a first person, if anything. It is the pronoun alone
/// (나, 저, 우리; わたし, 僕, うち) or the character's own name (`names`),
/// with no particle, copula or sentence around it, and at most
/// [`limits::FIRST_PERSON_CHARS`] characters unless it is the name. A
/// Korean `banmal` speaker says 나, not the humble 저 of 존댓말.
pub(crate) fn first_person_problem(value: &str, language: Language, names: &[&str], banmal: bool) -> Option<String> {
    let value = value.trim();
    let names: Vec<&str> = names.iter().map(|n| n.trim()).filter(|n| !n.is_empty()).collect();
    if names.contains(&value) {
        return None;
    }
    let (kind, fix) = match language {
        Language::Korean => (korean_first_person(value, &names), korean_fix(value, &names)),
        Language::Japanese => (japanese_first_person(value, &names), japanese_fix(value, &names)),
    };
    let humble = |p: &str| {
        let plain = KO_HUMBLE.iter().find(|(h, _)| *h == p).map(|(_, plain)| *plain);
        plain.filter(|_| banmal && language == Language::Korean)
    };
    let examples = match language {
        Language::Korean if banmal => "나 or 우리",
        Language::Korean => "나 or 저",
        Language::Japanese => "わたし or 僕",
    };
    let Some(kind) = kind else {
        let n = value.chars().count();
        let max = limits::FIRST_PERSON_CHARS;
        if n > max {
            return Some(format!(
                "too long for a pronoun: {n} characters, at most {max} (or the character's own name); write the \
                 pronoun alone, such as {examples}"
            ));
        }
        return humble(value).map(|plain| {
            format!("a banmal (반말) speaker says {plain}, not {value} ({value} goes with 존댓말); write {plain}")
        });
    };
    let what = match kind {
        FirstPerson::Sentence => "not a sentence",
        FirstPerson::Particle => "without a particle",
        FirstPerson::Marks => "without quotes or brackets",
    };
    // The fix is only ever a known pronoun or the name found in the value:
    // a word taken out of a sentence (오늘은, 今日) was copied back as the
    // pronoun by an 8B model in the live check, and passed.
    Some(match fix.filter(|f| f != value) {
        Some(fix) => match humble(&fix) {
            Some(plain) => {
                format!("write the pronoun alone, {what}: {plain}, not {value} (반말 says {plain}, not {fix})")
            }
            None => format!("write the pronoun alone, {what}: {fix}, not {value}"),
        },
        None => format!(
            "write the pronoun alone, {what}, such as {examples} or the character's own name, instead of {value}"
        ),
    })
}

/// A quote, bracket or other mark that is not part of a word.
fn is_mark(c: char) -> bool {
    !(c.is_alphanumeric() || c.is_whitespace() || is_kana(c) || matches!(c, '・' | '々'))
}

fn is_katakana(c: char) -> bool {
    matches!(c, '\u{30A1}'..='\u{30FA}' | 'ー' | '\u{FF66}'..='\u{FF9D}')
}

fn known(stem: &str, pronouns: &[&str], names: &[&str]) -> bool {
    pronouns.iter().chain(names).any(|p| *p == stem)
}

/// `이 몸`, `이 언니`: the demonstrative and one short word.
fn korean_spaced_pronoun(value: &str) -> bool {
    let mut words = value.split(' ');
    words.next() == Some("이")
        && words.next().is_some_and(|w| (1..=3).contains(&w.chars().count()) && w.chars().all(is_syllable))
        && words.next().is_none()
}

fn korean_first_person(value: &str, names: &[&str]) -> Option<FirstPerson> {
    let is_known = |stem: &str| known(stem, KO_PRONOUNS, names);
    if value.contains(SENTENCE_MARKS)
        || (value.contains(char::is_whitespace) && !korean_spaced_pronoun(value))
        || KO_COPULAS.iter().any(|c| value.strip_suffix(c).is_some_and(|stem| !stem.is_empty()))
        || KO_KNOWN_COPULAS.iter().any(|c| value.strip_suffix(c).is_some_and(is_known))
    {
        return Some(FirstPerson::Sentence);
    }
    // 저는에리나: a pronoun, its topic particle and more.
    if KO_PRONOUNS
        .iter()
        .any(|p| value.strip_prefix(p).and_then(|r| r.strip_prefix('는')).is_some_and(|r| !r.is_empty()))
    {
        return Some(FirstPerson::Sentence);
    }
    if value.contains(is_mark) {
        return Some(FirstPerson::Marks);
    }
    korean_particle_stem(value, &is_known).map(|_| FirstPerson::Particle)
}

/// `word` without the particle at its end, if it has one: 는 after any
/// word; 은, 을, 를 and 의 after two syllables or more (지은 and 가을 are
/// names, 오늘은 is not); the others only after a known pronoun or the
/// name, since names end in them (유이, 아오이, 베가, 오메가).
fn korean_particle_stem<'a>(word: &'a str, is_known: &impl Fn(&str) -> bool) -> Option<&'a str> {
    KO_PARTICLES.iter().find_map(|p| {
        let stem = word.strip_suffix(p).filter(|s| !s.is_empty())?;
        let any = match *p {
            "는" => true,
            "은" | "을" | "를" | "의" => stem.chars().count() >= 2,
            _ => false,
        };
        (any || is_known(stem)).then_some(stem)
    })
}

/// The pronoun or name in a Korean first person that breaks the rules: the
/// first word that is one once its particle or copula is off (`안녕하세요,
/// 저는 루나예요` → 저), else the one a word starts with (`저는에리나` → 저).
fn korean_fix(value: &str, names: &[&str]) -> Option<String> {
    let is_known = |stem: &str| known(stem, KO_PRONOUNS, names);
    let plain = |s: &str| match s {
        "내" => "나".to_owned(),
        "제" => "저".to_owned(),
        s => s.to_owned(),
    };
    let text: String = value.chars().map(|c| if is_mark(c) || SENTENCE_MARKS.contains(&c) { ' ' } else { c }).collect();
    // 이 몸이: a spaced pronoun.
    let spaced = KO_PRONOUNS.iter().filter(|p| p.contains(' ') && text.trim_start().starts_with(**p));
    if let Some(p) = spaced.max_by_key(|p| p.len()) {
        return Some((*p).to_owned());
    }
    let words: Vec<&str> = text.split_whitespace().collect();
    let stems: Vec<&str> = words.iter().map(|w| korean_stem(w, &is_known)).collect();
    if let Some(stem) = stems.iter().find(|s| is_known(s)) {
        return Some(plain(stem));
    }
    for word in &words {
        let lead = KO_PRONOUNS.iter().chain(names).filter(|p| {
            word.strip_prefix(**p).and_then(|r| r.chars().next()).is_some_and(|c| "는은이가도의를을".contains(c))
        });
        if let Some(p) = lead.max_by_key(|p| p.len()) {
            return Some(plain(p));
        }
    }
    None
}

/// A Korean word without the copula and the particle after it (`저는` → 저,
/// `루나예요` → 루나).
fn korean_stem<'a>(word: &'a str, is_known: &impl Fn(&str) -> bool) -> &'a str {
    let mut stem = word;
    if let Some(s) = KO_COPULAS.iter().find_map(|c| stem.strip_suffix(c)).filter(|s| !s.is_empty()) {
        stem = s;
    } else if let Some(s) = KO_KNOWN_COPULAS.iter().find_map(|c| stem.strip_suffix(c).filter(|s| is_known(s))) {
        stem = s;
    }
    korean_particle_stem(stem, is_known).unwrap_or(stem)
}

fn japanese_first_person(value: &str, names: &[&str]) -> Option<FirstPerson> {
    let is_known = |stem: &str| known(stem, JA_PRONOUNS, names);
    // A particle after a kanji or katakana word, or after a known pronoun;
    // after other kana it may be part of a name (いろは, あやの).
    let particle_after =
        |stem: &str| stem.chars().last().is_some_and(|c| is_han(c) || is_katakana(c)) || is_known(stem);
    if value.contains(SENTENCE_MARKS) || value.contains(char::is_whitespace) {
        return Some(FirstPerson::Sentence);
    }
    let bare = value.strip_suffix(['よ', 'ね', 'わ', 'の']).unwrap_or(value);
    if JA_COPULAS.iter().any(|c| bare.strip_suffix(c).is_some_and(|stem| !stem.is_empty())) {
        return Some(FirstPerson::Sentence);
    }
    if value.contains(is_mark) {
        return Some(FirstPerson::Marks);
    }
    for (i, c) in value.char_indices() {
        if i > 0 && matches!(c, 'は' | 'が') && particle_after(&value[..i]) {
            let more = i + c.len_utf8() < value.len();
            return Some(if more { FirstPerson::Sentence } else { FirstPerson::Particle });
        }
    }
    let particle = ['も', 'の', 'を'].iter().any(|p| value.strip_suffix(*p).is_some_and(particle_after));
    particle.then_some(FirstPerson::Particle)
}

/// The pronoun or name in a Japanese first person that breaks the rules:
/// the one it starts with, or the first one before a particle or copula
/// anywhere in it (`こんにちは、私はくるみです` → 私).
fn japanese_fix(value: &str, names: &[&str]) -> Option<String> {
    let text: String = value
        .chars()
        .map(|c| if c.is_whitespace() || SENTENCE_MARKS.contains(&c) { ' ' } else { c })
        .filter(|&c| c == ' ' || !is_mark(c))
        .collect();
    let head = text.split(' ').find(|w| !w.is_empty()).unwrap_or("");
    let candidates = || JA_PRONOUNS.iter().chain(names).filter(|p| !p.is_empty());
    if let Some(p) = candidates().filter(|p| head.starts_with(**p)).max_by_key(|p| p.len()) {
        return Some((*p).to_owned());
    }
    let mut first: Option<(usize, &str)> = None;
    for p in candidates() {
        for (i, _) in text.match_indices(*p) {
            let rest = &text[i + p.len()..];
            let marked =
                rest.starts_with(['は', 'が', 'も', 'の']) || rest.starts_with("です") || rest.starts_with('だ');
            if marked && first.is_none_or(|(j, q)| i < j || (i == j && p.len() > q.len())) {
                first = Some((i, p));
            }
        }
    }
    first.map(|(_, p)| p.to_owned())
}

// ----- endings -----

/// Endings a card at `level` would use, for the messages.
pub(crate) fn korean_ending_examples(level: SpeechLevel) -> &'static str {
    match level {
        SpeechLevel::Banmal => "~거든, ~잖아 or ~지",
        SpeechLevel::Jondaetmal => "~요, ~거든요 or ~답니다",
        SpeechLevel::Mixed => "~거든, ~잖아 or ~답니다",
    }
}

/// 語尾 a card at `politeness` would use, for the messages.
pub(crate) fn japanese_ending_examples(politeness: Politeness) -> &'static str {
    match politeness {
        Politeness::Tameguchi => "〜だよ, 〜だね or 〜かな",
        Politeness::DesuMasu => "〜です, 〜ますね or 〜なのです",
        Politeness::Mixed => "〜だよ, 〜ですね or 〜かな",
    }
}

/// What is wrong with an ending, if anything: it is a short sentence-final
/// form (`~거든`, `〜なのです`), with no spaces or sentence punctuation and
/// at most [`limits::ENDING_KO_CHARS`] or [`limits::ENDING_JA_CHARS`]
/// characters after an optional leading `~` or `〜`.
pub(crate) fn ending_problem(value: &str, language: Language, examples: &str) -> Option<String> {
    let value = value.trim();
    if value.contains(|c: char| c.is_whitespace() || SENTENCE_MARKS.contains(&c)) {
        return Some(format!(
            "write only a short sentence-final form, without spaces or punctuation, such as {examples}, not {value}"
        ));
    }
    let body = value.strip_prefix(TILDES).unwrap_or(value);
    let max = match language {
        Language::Korean => limits::ENDING_KO_CHARS,
        Language::Japanese => limits::ENDING_JA_CHARS,
    };
    match body.chars().count() {
        0 => Some(format!("write the ending itself, such as {examples}")),
        n if n > max => Some(format!(
            "too long for an ending: {n} characters after the ~, at most {max}; write only the sentence-final form, \
             such as {examples}, not {value}"
        )),
        _ => None,
    }
}

// ----- level -----

/// The entries whose register is not `expected`, as their final forms,
/// when they are most of the ones that can be read and at least two.
fn off_register(
    items: &[String],
    expected: Register,
    read: impl Fn(&str) -> Option<(Register, String)>,
) -> Option<Vec<String>> {
    let mut right = 0;
    let mut wrong = Vec::new();
    for item in items {
        match read(item) {
            Some((r, _)) if r == expected => right += 1,
            Some((_, form)) => wrong.push(form),
            None => {}
        }
    }
    (wrong.len() >= 2 && wrong.len() > right).then_some(wrong)
}

/// What is wrong with the Korean example lines, catchphrases or endings
/// for `level`: most of them speak the other level. `mixed` takes anything.
///
/// The messages for lines were tried on Qwen3-VL-8B with the repair prompt
/// of real drafts. "Write every line in 반말, ending like 고마워, 좋아" got
/// the same polite lines back four times in four; word-for-word changes
/// (준비했어요 → 준비했어) came back as the lines themselves (`재밌었어`,
/// `만나`) when several fields were repaired at once. Asking for each line
/// whole, with the rule and no words to copy, gave natural 반말 lines four
/// times in four, once the polite catchphrases (which it copies the level
/// from) were rewritten in the same round.
pub(crate) fn korean_level_problem(level: SpeechLevel, items: &[String], what: Spoken) -> Option<String> {
    let expected = match level {
        SpeechLevel::Banmal => Register::Plain,
        SpeechLevel::Jondaetmal => Register::Polite,
        SpeechLevel::Mixed => return None,
    };
    let read = |s: &str| match what {
        Spoken::Lines | Spoken::Catchphrases => korean_line_register(s),
        Spoken::Endings => korean_ending_register(s).map(|r| (r, s.trim().to_owned())),
    };
    let found = off_register(items, expected, read)?.join(", ");
    let (list, one) = what.nouns();
    Some(match (level, what) {
        (SpeechLevel::Banmal, Spoken::Endings) => format!(
            "the level is banmal (반말) but most endings are polite ({found}); list 반말 endings such as ~거든, ~잖아 \
             or ~지"
        ),
        (SpeechLevel::Banmal, _) => format!(
            "the level is banmal (반말) but most {list} end politely ({found}); rewrite each {one} as a full, natural \
             line in 반말, as said to a close friend: drop the polite 요 and ~습니다 from every sentence, keep \
             everything else"
        ),
        (_, Spoken::Endings) => format!(
            "the level is jondaetmal (존댓말) but most endings are 반말 ({found}); list 존댓말 endings such as ~요, \
             ~거든요 or ~답니다"
        ),
        (_, _) => format!(
            "the level is jondaetmal (존댓말) but most {list} end in 반말 ({found}); rewrite each {one} as a full, \
             natural line in 존댓말, as said to viewers you respect: end every sentence in ~요 or ~습니다, keep \
             everything else"
        ),
    })
}

/// What is wrong with the Japanese example lines, catchphrases or endings
/// for `politeness`: most of them speak the other style. `mixed` takes
/// anything. The messages ask as the Korean ones do.
pub(crate) fn japanese_level_problem(politeness: Politeness, items: &[String], what: Spoken) -> Option<String> {
    let expected = match politeness {
        Politeness::Tameguchi => Register::Plain,
        Politeness::DesuMasu => Register::Polite,
        Politeness::Mixed => return None,
    };
    let read = |s: &str| match what {
        Spoken::Lines | Spoken::Catchphrases => japanese_line_register(s),
        Spoken::Endings => japanese_clause_register(s).map(|(r, _)| (r, s.trim().to_owned())),
    };
    let found = off_register(items, expected, read)?.join(", ");
    let (list, one) = what.nouns();
    Some(match (politeness, what) {
        (Politeness::Tameguchi, Spoken::Endings) => format!(
            "the politeness is tameguchi (タメ口) but most endings are です・ます ({found}); list タメ口 endings such \
             as 〜だよ, 〜だね or 〜かな"
        ),
        (Politeness::Tameguchi, _) => format!(
            "the politeness is tameguchi (タメ口) but most {list} end in です・ます ({found}); rewrite each {one} as a \
             full, natural line in タメ口, as said to a close friend: no です or ます in any sentence, keep everything \
             else"
        ),
        (_, Spoken::Endings) => format!(
            "the politeness is desu_masu (です・ます調) but most endings are タメ口 ({found}); list です・ます endings \
             such as 〜です, 〜ますね or 〜なのです"
        ),
        (_, _) => format!(
            "the politeness is desu_masu (です・ます調) but most {list} end in タメ口 ({found}); rewrite each {one} as a \
             full, natural line in です・ます調: end every sentence in です or ます, keep everything else"
        ),
    })
}

/// The last sentence of a line that has words in it.
fn last_sentence(line: &str) -> Option<&str> {
    line.split(SENTENCE_ENDS).rfind(|s| s.chars().any(|c| c.is_alphanumeric()))
}

// ----- Korean register -----

fn is_syllable(c: char) -> bool {
    matches!(c, '\u{AC00}'..='\u{D7A3}')
}

/// The final consonant (jongseong) of a syllable: 0 for none, 17 for ㅂ.
fn final_consonant(c: char) -> Option<u32> {
    is_syllable(c).then(|| (c as u32 - 0xAC00) % 28)
}

/// The vowel (jungseong) of a syllable: 0 ㅏ, 1 ㅐ, 2 ㅑ, 4 ㅓ, 6 ㅕ, 9 ㅘ,
/// 10 ㅙ, 14 ㅝ, ...
fn vowel(c: char) -> Option<u32> {
    is_syllable(c).then(|| (c as u32 - 0xAC00) / 28 % 21)
}

/// Words that end a Korean sentence without saying its level: `응`, `아`,
/// `네` (yes), `자` (well then).
const KO_INTERJECTIONS: &[&str] = &[
    "아",
    "어",
    "오",
    "와",
    "야",
    "에",
    "으",
    "음",
    "응",
    "흠",
    "헉",
    "앗",
    "엥",
    "휴",
    "흥",
    "쳇",
    "칫",
    "네",
    "예",
    "자",
    "우와",
    "와아",
    "아하",
    "오호",
    "어머",
    "에이",
    "어라",
    "어휴",
    "아이고",
    "저기",
    "그게",
    "글쎄",
];
/// Last syllables of 반말 endings that are not an open ㅏ/ㅓ syllable (those
/// are the 해체 itself: 해, 봐, 줘, 좋아, 몰라): -지, -니, -네, -게, -데, -고,
/// -걸, -군, -거든, -렴, -셈, -지롱.
const KO_PLAIN_LAST: &str = "지니네게데고걸군든렴셈롱";

/// The register of a Korean line, read from the last word of its last
/// sentence (walking back over a vocative or interjection after a comma),
/// with that word.
pub(crate) fn korean_line_register(line: &str) -> Option<(Register, String)> {
    last_sentence(line)?.rsplit(CLAUSE_BREAKS).find_map(|clause| {
        let word = last_korean_word(clause)?;
        // A word alone in its clause may be an interjection (`응`, `아`);
        // after others it is the verb (`어서 와`).
        let alone = clause.split_whitespace().count() == 1;
        Some((korean_word_register(word, alone)?, word.to_owned()))
    })
}

/// The register of an ending such as `~거든`, `~답니다` or `~ㅂ니다`.
pub(crate) fn korean_ending_register(ending: &str) -> Option<Register> {
    korean_word_register(last_korean_word(ending)?, false)
}

/// The last Korean word: trailing punctuation, quotes and `ㅋㅋ` dropped.
fn last_korean_word(text: &str) -> Option<&str> {
    let text = text.trim_end_matches(|c: char| !is_syllable(c));
    let start = text
        .char_indices()
        .rev()
        .take_while(|&(_, c)| is_syllable(c) || matches!(c, '\u{3131}'..='\u{314E}'))
        .last()
        .map(|(i, _)| i)?;
    Some(&text[start..])
}

/// Polite: 해요체 (~요, ~죠) and 하십시오체 (~ㅂ니다, ~ㅂ니까, ~십시오,
/// ~ㅂ시다). Plain: an open ㅏ/ㅐ/ㅑ/ㅓ/ㅕ/ㅘ/ㅙ/ㅝ syllable (해체: 좋아, 해, 뭐)
/// or a 반말 ending (지, 네, 거든, 다, 자, ...). `alone`: the word is all of
/// its clause, so `네` may be "yes" and `아` a sigh (in an ending, `~네` is
/// the ending -네).
fn korean_word_register(word: &str, alone: bool) -> Option<Register> {
    let s: Vec<char> = word.chars().collect();
    let last = *s.last()?;
    // The syllable before a two-syllable end, with ㅂ: 합니다, 갑니까, 습니다
    // (not 아니다, 하니까).
    let after_b = || s.len() >= 3 && (s[s.len() - 3] == 'ㅂ' || final_consonant(s[s.len() - 3]) == Some(17));
    if matches!(last, '요' | '죠')
        || word.ends_with("시오")
        || ((word.ends_with("니다") || word.ends_with("니까") || word.ends_with("시다")) && after_b())
    {
        return Some(Register::Polite);
    }
    // 하하, 헤헤, 에헤헤: laughter says nothing about the level.
    let laugh = s.len() >= 2 && s[s.len() - 2] == last && "하헤히후흐호크키".contains(last);
    if laugh || (alone && KO_INTERJECTIONS.contains(&word)) {
        return None;
    }
    let open = final_consonant(last) == Some(0) && matches!(vowel(last), Some(0 | 1 | 2 | 4 | 6 | 9 | 10 | 14));
    (open || KO_PLAIN_LAST.contains(last)).then_some(Register::Plain)
}

// ----- Japanese register -----

/// Polite verb and copula ends: です・ます and their past, negative,
/// volitional and request forms (question forms are these plus か).
const JA_POLITE: &[&str] =
    &["です", "でした", "ます", "ました", "ません", "ましょう", "ましょ", "でしょう", "ください", "下さい", "ませ"];
/// Sentence-final particles, longest first: they follow either style, so
/// they are taken off before the end is read (ですね, だよ, ですわ).
const JA_PARTICLES: &[&str] =
    &["かしら", "っけ", "かな", "よね", "もん", "もの", "の", "よ", "ね", "な", "わ", "か", "ぞ", "ぜ", "さ"];
/// Last kana of plain ends: dictionary forms (う-row), the past (た), the
/// copula (だ), adjectives and ない (い), and て-form requests (て, で).
const JA_PLAIN_LAST: &str = "うくぐすつぬぶむるただいてで";
/// Clauses that say nothing about the style: interjections and set
/// phrases used in both (ごめんなさい, おやすみなさい).
const JA_NEUTRAL: &[&str] = &[
    "はい",
    "いいえ",
    "ええ",
    "うん",
    "あの",
    "あのね",
    "えっと",
    "えーと",
    "ええと",
    "うーん",
    "ねえ",
    "あれ",
    "おや",
    "まあ",
    "へえ",
    "ほら",
    "さあ",
    "よし",
    "わあ",
    "うわ",
    "おお",
];

/// The register of a Japanese line, read from the end of its last sentence
/// (walking back over a vocative or interjection after `、`), with that
/// end as `〜ですね`.
pub(crate) fn japanese_line_register(line: &str) -> Option<(Register, String)> {
    last_sentence(line)?.rsplit(CLAUSE_BREAKS).find_map(japanese_clause_register)
}

/// The register of a clause or an ending (`〜だよ`, `〜なのです`), with its
/// last kana as `〜ですね`.
pub(crate) fn japanese_clause_register(clause: &str) -> Option<(Register, String)> {
    // Trailing punctuation, quotes, lengthening (ー, 〜) and small kana
    // (ですぅ, だよっ) say nothing.
    let trimmed = clause.trim_end_matches(|c: char| {
        !(is_kana(c) || is_han(c)) || matches!(c, 'ー' | 'ぁ' | 'ぃ' | 'ぅ' | 'ぇ' | 'ぉ' | 'っ' | 'ッ')
    });
    let kana: Vec<char> = trimmed.chars().rev().take_while(|&c| is_kana(c)).collect();
    let form: String = kana.iter().take(5).rev().collect();
    let form = format!("〜{form}");
    if JA_NEUTRAL.contains(&trimmed.trim_start_matches(TILDES)) {
        return None;
    }
    let mut t = trimmed;
    let mut particle = false;
    for _ in 0..4 {
        if JA_POLITE.iter().any(|p| t.ends_with(p)) {
            return Some((Register::Polite, form));
        }
        let Some(p) = JA_PARTICLES.iter().find(|p| t.len() > p.len() && t.ends_with(**p)) else { break };
        t = &t[..t.len() - p.len()];
        particle = true;
    }
    if t.ends_with("なさい") || t.ends_with("っす") || t.ends_with("ッス") {
        return None;
    }
    let last = t.chars().last()?;
    // A sentence-final particle straight after a word (最高ね, 私の) is plain.
    (JA_PLAIN_LAST.contains(last) || t.ends_with("じゃん") || particle).then_some((Register::Plain, form))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ko(value: &str) -> Option<String> {
        first_person_problem(value, Language::Korean, &["에리나"], false)
    }

    fn ja(value: &str) -> Option<String> {
        first_person_problem(value, Language::Japanese, &["エリナ", "えりな"], false)
    }

    #[test]
    fn a_first_person_is_the_pronoun_alone() {
        for good in ["나", "저", "우리", "루나", "이 몸", "이 언니", "소녀", "에리나", "유이", "지은", "아이다", "베가"]
        {
            assert_eq!(ko(good), None, "{good}");
        }
        for good in ["わたし", "あたし", "僕", "うち", "ルナ", "私", "わたくし", "いろは", "あやの", "エリナ"]
        {
            assert_eq!(ja(good), None, "{good}");
        }
        // A name is fine at any length.
        assert_eq!(first_person_problem("ルナ・シルバー", Language::Japanese, &["ルナ・シルバー"], false), None);
    }

    #[test]
    fn a_korean_first_person_has_no_particle_or_sentence() {
        // The 8B drafts.
        assert_eq!(ko("저는 에리나예요").unwrap(), "write the pronoun alone, not a sentence: 저, not 저는 에리나예요");
        assert_eq!(ko("나는").unwrap(), "write the pronoun alone, without a particle: 나, not 나는");
        let cases = [
            ("내가", "without a particle: 나, not 내가"),
            ("제가", "without a particle: 저, not 제가"),
            ("저도", "without a particle: 저, not 저도"),
            ("에리나는", "without a particle: 에리나, not 에리나는"),
            ("에리나가", "without a particle: 에리나, not 에리나가"),
            ("이 몸이", "without a particle: 이 몸, not 이 몸이"),
            ("저예요", "not a sentence: 저, not 저예요"),
            ("에리나입니다", "not a sentence: 에리나, not 에리나입니다"),
            ("나야", "not a sentence: 나, not 나야"),
            ("저는에리나", "not a sentence: 저, not 저는에리나"),
            ("나!", "not a sentence: 나, not 나!"),
            ("나 자신", "not a sentence: 나, not 나 자신"),
            ("「나」", "without quotes or brackets: 나, not 「나」"),
        ];
        for (value, message) in cases {
            assert_eq!(ko(value).unwrap(), format!("write the pronoun alone, {message}"), "{value}");
        }
        assert_eq!(
            ko("아름다운마법소녀").unwrap(),
            "too long for a pronoun: 8 characters, at most 6 (or the character's own name); write the pronoun alone, \
             such as 나 or 저"
        );
        // The name is fine at any length.
        assert_eq!(first_person_problem("크리스티나벨라", Language::Korean, &["크리스티나벨라"], false), None);
        // Without a pronoun or the name in it, no word of the sentence is
        // offered as the pronoun.
        let generic =
            "write the pronoun alone, not a sentence, such as 나 or 저 or the character's own name, instead of";
        for value in [
            "오늘은 카페에서 책을 읽고 있는 거야! 너희들은 뭐 하고 있어?",
            "안녕하세요! 오늘도 라우리아와 함께 마법의 밤을 즐겨봐요!",
        ] {
            assert_eq!(ko(value).unwrap(), format!("{generic} {value}"));
        }
        // 오늘은 is a word and its topic particle, not a pronoun; 가을 and
        // 아오이 are names.
        assert!(ko("오늘은").unwrap().starts_with("write the pronoun alone, without a particle, such as 나 or 저"));
        for name in ["가을", "아오이", "미라이", "오메가", "하은"] {
            assert_eq!(ko(name), None, "{name}");
        }
        // A greeting around the pronoun: the pronoun is found in it.
        assert_eq!(
            ko("안녕하세요, 저는 에리나예요.").unwrap(),
            "write the pronoun alone, not a sentence: 저, not 안녕하세요, 저는 에리나예요."
        );
    }

    #[test]
    fn a_banmal_speaker_says_na() {
        let banmal = |v: &str| first_person_problem(v, Language::Korean, &["에리나"], true);
        assert_eq!(banmal("나"), None);
        assert_eq!(banmal("우리"), None);
        assert_eq!(banmal("에리나"), None);
        assert_eq!(banmal("저").unwrap(), "a banmal (반말) speaker says 나, not 저 (저 goes with 존댓말); write 나");
        assert_eq!(
            banmal("저희").unwrap(),
            "a banmal (반말) speaker says 우리, not 저희 (저희 goes with 존댓말); write 우리"
        );
        // The fix for a sentence says so too (the 8B's repair took 저 from it).
        assert_eq!(
            banmal("저는 에리나예요").unwrap(),
            "write the pronoun alone, not a sentence: 나, not 저는 에리나예요 (반말 says 나, not 저)"
        );
        // 존댓말 and Japanese keep 저 and わたくし.
        assert_eq!(ko("저"), None);
        assert_eq!(first_person_problem("わたくし", Language::Japanese, &[], true), None);
    }

    #[test]
    fn a_japanese_first_person_has_no_particle_or_sentence() {
        assert_eq!(ja("私はエリナです").unwrap(), "write the pronoun alone, not a sentence: 私, not 私はエリナです");
        assert_eq!(ja("私は").unwrap(), "write the pronoun alone, without a particle: 私, not 私は");
        let cases = [
            ("僕が", "without a particle: 僕, not 僕が"),
            ("わたしは", "without a particle: わたし, not わたしは"),
            ("エリナは", "without a particle: エリナ, not エリナは"),
            ("私の", "without a particle: 私, not 私の"),
            ("私はエリナ", "not a sentence: 私, not 私はエリナ"),
            ("エリナです", "not a sentence: エリナ, not エリナです"),
            ("拙者でござる", "not a sentence: 拙者, not 拙者でござる"),
            ("ぼくだよ", "not a sentence: ぼく, not ぼくだよ"),
            ("私。", "not a sentence: 私, not 私。"),
            ("わたし ルナ", "not a sentence: わたし, not わたし ルナ"),
        ];
        for (value, message) in cases {
            assert_eq!(ja(value).unwrap(), format!("write the pronoun alone, {message}"), "{value}");
        }
        assert!(ja("わたくしめでございます").unwrap().contains("わたくし, not"));
        // The 8B wrote a whole greeting; the pronoun is found in it.
        let names = ["平川 くるみ", "ひらかわ くるみ"];
        assert_eq!(
            first_person_problem("こんにちは、私は平川くるみです。", Language::Japanese, &names, false).unwrap(),
            "write the pronoun alone, not a sentence: 私, not こんにちは、私は平川くるみです。"
        );
        // Without a pronoun or the name in it, no word of the sentence is
        // offered as the pronoun (the 8B copied 今日 and 오늘은 back).
        let generic = "write the pronoun alone, not a sentence, such as わたし or 僕 or the character's own name, \
                       instead of";
        for value in [
            "ルナです",
            "今日はカフェで本を読んでます！皆さんは何してた？",
            "こんにちは！ラウリアと、今日も魔法の夜をお楽しみください！",
        ] {
            assert_eq!(ja(value).unwrap(), format!("{generic} {value}"));
        }
        assert_eq!(
            ja("ルナは").unwrap(),
            "write the pronoun alone, without a particle, such as わたし or 僕 or the character's own name, instead of \
             ルナは"
        );
    }

    #[test]
    fn an_ending_is_a_short_sentence_final_form() {
        let ko_examples = korean_ending_examples(SpeechLevel::Banmal);
        for good in
            ["~거든", "~잖아", "~답니다", "~거든요", "~더랍니다", "~사옵니다", "거든", "-거든", "~요", "~ㅂ니다"]
        {
            assert_eq!(ending_problem(good, Language::Korean, ko_examples), None, "{good}");
        }
        let ja_examples = japanese_ending_examples(Politeness::Tameguchi);
        for good in ["〜だよ", "〜なのです", "〜ですわ", "〜でございます", "〜かしら", "～っす", "だよ", "~のだ"]
        {
            assert_eq!(ending_problem(good, Language::Japanese, ja_examples), None, "{good}");
        }
        // The 8B drafts.
        for bad in ["잘 자요!", "다음 방송에 또 뵙겠습니다!"] {
            assert_eq!(
                ending_problem(bad, Language::Korean, ko_examples).unwrap(),
                format!(
                    "write only a short sentence-final form, without spaces or punctuation, such as ~거든, ~잖아 or \
                     ~지, not {bad}"
                )
            );
        }
        for bad in ["おやすみです！", "また次回お待ちしています！"] {
            assert!(ending_problem(bad, Language::Japanese, ja_examples).unwrap().starts_with("write only a short"));
        }
        assert_eq!(
            ending_problem("~하겠습니다", Language::Korean, ko_examples).unwrap(),
            "too long for an ending: 5 characters after the ~, at most 4; write only the sentence-final form, such as \
             ~거든, ~잖아 or ~지, not ~하겠습니다"
        );
        assert!(ending_problem("〜でございますわ", Language::Japanese, ja_examples).unwrap().contains("7 characters"));
        assert!(ending_problem("야.", Language::Korean, ko_examples).is_some());
        assert!(ending_problem("〜", Language::Japanese, ja_examples).unwrap().starts_with("write the ending itself"));
    }

    #[test]
    fn korean_lines_read_polite_or_plain() {
        let cases = [
            ("여러분, 오늘 밤의 별이 너무 예뻐요!", Some(Register::Polite)),
            ("저의 마법의 빛으로 여러분을 따뜻하게 감싸겠습니다!", Some(Register::Polite)),
            ("이건 뭐죠?", Some(Register::Polite)),
            ("어디로 갑니까?", Some(Register::Polite)),
            ("같이 갑시다!", Some(Register::Polite)),
            ("안녕하세요, 여러분!", Some(Register::Polite)),
            ("\"알겠어요.\"", Some(Register::Polite)),
            ("어서 와! 오늘 밤길은 내가 밝혀 줄게.", Some(Register::Plain)),
            ("별이 이렇게 많은 날엔 괜히 기분이 좋거든.", Some(Register::Plain)),
            ("으, 갑자기 그렇게 큰 소리 내면 놀라잖아!", Some(Register::Plain)),
            ("재밌어ㅋㅋ", Some(Register::Plain)),
            ("뭐?", Some(Register::Plain)),
            ("그건 아니다.", Some(Register::Plain)),
            ("너라서 좋으니까!", Some(Register::Plain)),
            ("같이 할까~", Some(Register::Plain)),
            ("그렇구나, 응.", Some(Register::Plain)),
            // Not readable: an interjection, a noun, laughter.
            ("아, 잠깐요. 좀 물어보고 싶은데… 좀…", None),
            ("응!", None),
            ("헤헤헤", None),
            ("여러분!", None),
        ];
        for (line, register) in cases {
            assert_eq!(korean_line_register(line).map(|(r, _)| r), register, "{line}");
        }
        assert_eq!(korean_line_register("고마워요, 여러분!").unwrap().1, "고마워요");
        for (ending, register) in [
            ("~거든", Register::Plain),
            ("~잖아", Register::Plain),
            ("아냐", Register::Plain),
            ("~네", Register::Plain),
            ("~ㄴ다", Register::Plain),
            ("~답니다", Register::Polite),
            ("~ㅂ니다", Register::Polite),
            ("~거든요", Register::Polite),
            ("~죠", Register::Polite),
        ] {
            assert_eq!(korean_ending_register(ending), Some(register), "{ending}");
        }
    }

    #[test]
    fn japanese_lines_read_polite_or_plain() {
        let cases = [
            ("皆様、今夜の星空はとても綺麗ですね！", Some(Register::Polite)),
            ("私の魔法の光で皆様を温かく包みます！", Some(Register::Polite)),
            ("一緒に行きましょうか？", Some(Register::Polite)),
            ("本当ですの？", Some(Register::Polite)),
            ("ちょっと待ってください。", Some(Register::Polite)),
            ("ありがとうございました、皆さん！", Some(Register::Polite)),
            ("そうですぅ", Some(Register::Polite)),
            ("いらっしゃい！今夜の道は、わたしが照らしてあげる。", Some(Register::Plain)),
            ("星がたくさんの夜は、なんだか嬉しくなるんだよね。", Some(Register::Plain)),
            ("もう、急に大きな声出さないでよ！", Some(Register::Plain)),
            ("ちょっと疲れているけど、明日はもっと元気でいきたいな。", Some(Register::Plain)),
            ("やったね！", Some(Register::Plain)),
            ("最高だよっ", Some(Register::Plain)),
            ("それでいいじゃん", Some(Register::Plain)),
            // Not readable: interjections, nouns, set phrases.
            ("あ、あの、ちょっと聞きたいんですけど…あの、ちょっと…", None),
            ("はい！", None),
            ("おやすみなさい！", None),
            ("了解！", None),
            ("そうっす", None),
        ];
        for (line, register) in cases {
            assert_eq!(japanese_line_register(line).map(|(r, _)| r), register, "{line}");
        }
        assert_eq!(japanese_line_register("とても綺麗ですね！").unwrap().1, "〜ですね");
        for (ending, register) in [
            ("〜だよ", Register::Plain),
            ("〜かな", Register::Plain),
            ("〜のだ", Register::Plain),
            ("〜なのです", Register::Polite),
            ("〜ですわ", Register::Polite),
            ("〜でございます", Register::Polite),
            ("〜ますね", Register::Polite),
        ] {
            assert_eq!(japanese_clause_register(ending).map(|(r, _)| r), Some(register), "{ending}");
        }
    }

    #[test]
    fn level_messages_ask_for_whole_lines() {
        let plain: Vec<String> = ["어서 와!", "오늘 밤길은 내가 밝혀 줄게.", "괜히 기분이 좋거든."]
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
        assert_eq!(
            korean_level_problem(SpeechLevel::Jondaetmal, &plain, Spoken::Lines).unwrap(),
            "the level is jondaetmal (존댓말) but most lines end in 반말 (와, 줄게, 좋거든); rewrite each line as a \
             full, natural line in 존댓말, as said to viewers you respect: end every sentence in ~요 or ~습니다, keep \
             everything else"
        );
        assert!(
            korean_level_problem(SpeechLevel::Jondaetmal, &plain, Spoken::Catchphrases)
                .unwrap()
                .starts_with("the level is jondaetmal (존댓말) but most catchphrases end in 반말 (와, 줄게, 좋거든); rewrite each catchphrase")
        );
        let plain: Vec<String> =
            ["今日も一緒に行こうか？", "いいえ、これで大丈夫だよ。"].iter().map(|s| (*s).to_owned()).collect();
        assert_eq!(
            japanese_level_problem(Politeness::DesuMasu, &plain, Spoken::Catchphrases).unwrap(),
            "the politeness is desu_masu (です・ます調) but most catchphrases end in タメ口 (〜こうか, 〜だよ); rewrite each \
             catchphrase as a full, natural line in です・ます調: end every sentence in です or ます, keep everything else"
        );
    }

    #[test]
    fn the_level_must_match_most_lines() {
        let lines = |v: &[&str]| v.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
        // The 8B draft: banmal, every line polite.
        let polite = lines(&[
            "여러분, 오늘 밤의 별이 너무 예뻐요!",
            "저의 마법의 빛으로 여러분을 따뜻하게 감싸겠습니다!",
            "잠자리에 들기 전에, 꿈을 빛나게 해줄게요!",
        ]);
        assert_eq!(
            korean_level_problem(SpeechLevel::Banmal, &polite, Spoken::Lines).unwrap(),
            "the level is banmal (반말) but most lines end politely (예뻐요, 감싸겠습니다, 해줄게요); rewrite each line \
             as a full, natural line in 반말, as said to a close friend: drop the polite 요 and ~습니다 from every \
             sentence, keep everything else"
        );
        assert_eq!(korean_level_problem(SpeechLevel::Jondaetmal, &polite, Spoken::Lines), None);
        assert_eq!(korean_level_problem(SpeechLevel::Mixed, &polite, Spoken::Lines), None);
        // Two polite lines and one that cannot be read are enough.
        let two = lines(&[
            "오늘은 카페에서 조금 달콤한 초콜릿 케이크를 먹었어요!",
            "조금 피곤하지만, 내일은 더 활기차고 싶어요.",
            "아, 잠깐요. 좀 물어보고 싶은데… 좀…",
        ]);
        assert!(korean_level_problem(SpeechLevel::Banmal, &two, Spoken::Lines).is_some());
        // One polite line among plain ones, or one alone, is not most.
        let one = lines(&["어서 와!", "좋아요!", "같이 가자.", "응!"]);
        assert_eq!(korean_level_problem(SpeechLevel::Banmal, &one, Spoken::Lines), None);
        let alone = lines(&["좋아요!", "응!", "여러분!"]);
        assert_eq!(korean_level_problem(SpeechLevel::Banmal, &alone, Spoken::Lines), None);
        // The 2B draft: jondaetmal with 반말 endings.
        let endings = lines(&["거든", "아냐", "답니다"]);
        assert_eq!(
            korean_level_problem(SpeechLevel::Jondaetmal, &endings, Spoken::Endings).unwrap(),
            "the level is jondaetmal (존댓말) but most endings are 반말 (거든, 아냐); list 존댓말 endings such as ~요, \
             ~거든요 or ~답니다"
        );
        assert_eq!(korean_level_problem(SpeechLevel::Mixed, &endings, Spoken::Endings), None);

        let polite = lines(&[
            "皆様、今夜の星空はとても綺麗ですね！",
            "私の魔法の光で皆様を温かく包みます！",
            "寝る前に、夢を輝かせます！",
        ]);
        assert_eq!(
            japanese_level_problem(Politeness::Tameguchi, &polite, Spoken::Lines).unwrap(),
            "the politeness is tameguchi (タメ口) but most lines end in です・ます (〜ですね, 〜みます, 〜かせます); \
             rewrite each line as a full, natural line in タメ口, as said to a close friend: no です or ます in any \
             sentence, keep everything else"
        );
        assert_eq!(japanese_level_problem(Politeness::DesuMasu, &polite, Spoken::Lines), None);
        let plain = lines(&["今日も一緒に行こうか？", "いいえ、これで大丈夫だよ。", "今日は楽しいよね？"]);
        assert!(
            japanese_level_problem(Politeness::DesuMasu, &plain, Spoken::Lines)
                .unwrap()
                .contains("(〜こうか, 〜だよ, 〜しいよね)")
        );
        let endings = lines(&["〜だよ", "〜なのです", "〜です"]);
        assert_eq!(japanese_level_problem(Politeness::DesuMasu, &endings, Spoken::Endings), None);
        assert!(japanese_level_problem(Politeness::Tameguchi, &endings, Spoken::Endings).is_some());
    }
}

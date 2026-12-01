//! Character classes for Korean and Japanese text: which script a character
//! is in, and whether a speech synthesiser can say it.

/// A Hangul syllable or jamo.
pub fn is_hangul(c: char) -> bool {
    matches!(c, '\u{AC00}'..='\u{D7A3}' | '\u{1100}'..='\u{11FF}' | '\u{3130}'..='\u{318F}' | '\u{A960}'..='\u{A97F}')
}

/// Hiragana or katakana, including the long-vowel mark `ー` and half-width
/// katakana. Not the punctuation in the katakana block, the middle dot `・`
/// and `゠`, which Korean text uses too.
pub fn is_kana(c: char) -> bool {
    matches!(
        c,
        '\u{3041}'..='\u{309F}'
            | '\u{30A1}'..='\u{30FA}'
            | '\u{30FC}'..='\u{30FF}'
            | '\u{31F0}'..='\u{31FF}'
            | '\u{FF66}'..='\u{FF9F}'
    )
}

/// A kana that is a sound of its own: not the long-vowel mark or a voicing
/// mark, which only lengthen or change the one before.
pub fn is_kana_letter(c: char) -> bool {
    is_kana(c) && !matches!(c, 'ー' | 'ｰ' | '\u{3099}'..='\u{309C}' | '\u{FF9E}' | '\u{FF9F}')
}

/// A CJK ideograph (kanji / hanja / hanzi).
pub fn is_han(c: char) -> bool {
    matches!(c, '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}' | '\u{F900}'..='\u{FAFF}' | '\u{3005}')
}

/// Emoji and pictographs a voice cannot say: the emoji planes, dingbats and
/// miscellaneous symbols (`♪`, `★`, `❤`), technical symbols and geometric
/// shapes (`⏰`, `▶`, `●`), the other characters Unicode marks as
/// pictographic (`©`, `™`, `‼`, `〽`, `㊗`), variation selectors and the
/// zero-width joiner that glue emoji sequences together.
pub fn is_emoji(c: char) -> bool {
    matches!(
        c,
        '\u{1F000}'..='\u{1FAFF}'
            | '\u{2600}'..='\u{27BF}'
            | '\u{2B00}'..='\u{2BFF}'
            | '\u{2190}'..='\u{21FF}'
            | '\u{2300}'..='\u{23FF}'
            | '\u{25A0}'..='\u{25FF}'
            | '\u{2934}'..='\u{2935}'
            | '\u{00A9}'
            | '\u{00AE}'
            | '\u{203C}'
            | '\u{2049}'
            | '\u{2122}'
            | '\u{2139}'
            | '\u{3030}'
            | '\u{303D}'
            | '\u{3297}'
            | '\u{3299}'
            | '\u{FE00}'..='\u{FE0F}'
            | '\u{200D}'
            | '\u{20E3}'
            | '\u{E0020}'..='\u{E007F}'
    )
}

/// `‼` and `⁉` as the punctuation they stand for, so dropping emoji does
/// not drop a sentence end.
pub fn plain_marks(s: &str) -> std::borrow::Cow<'_, str> {
    if s.contains(['‼', '⁉']) { s.replace('‼', "!!").replace('⁉', "!?").into() } else { s.into() }
}

/// A character that carries sound: a letter (any script) or a digit.
pub fn is_speakable(c: char) -> bool {
    c.is_alphanumeric()
}

/// Number of characters that carry sound.
pub fn speakable_len(s: &str) -> usize {
    s.chars().filter(|&c| is_speakable(c)).count()
}

pub fn contains_hangul(s: &str) -> bool {
    s.chars().any(is_hangul)
}

pub fn contains_kana(s: &str) -> bool {
    s.chars().any(is_kana)
}

/// Japanese text: kana or kanji, and no Hangul.
pub fn looks_japanese(s: &str) -> bool {
    s.chars().any(|c| is_kana_letter(c) || is_han(c)) && !contains_hangul(s)
}

/// Simplified Chinese characters that Japanese never uses (it writes 們,
/// 這, 説, 話, 時, 対, 発, ... or nothing like them). A Qwen-family model
/// drifts into Chinese; these mark it even in a word of two characters.
const SIMPLIFIED_ONLY: &str = "们这说话吗时对发过给爱欢乐关认识谢还让见东车门问间现脏兴您样语请吧为听头";

/// Whether `s` has a character only Simplified Chinese uses.
pub fn has_simplified_chinese(s: &str) -> bool {
    s.chars().any(|c| SIMPLIFIED_ONLY.contains(c))
}

/// A sentence in Chinese: a character only Simplified Chinese uses, or five
/// or more kanji and no kana (a Japanese sentence almost always has kana in
/// it; a four-character idiom such as 一期一会 may stand alone).
pub fn reads_as_chinese(s: &str) -> bool {
    has_simplified_chinese(s) || (s.chars().filter(|&c| is_han(c)).count() >= 5 && !s.chars().any(is_kana_letter))
}

pub fn contains_emoji(s: &str) -> bool {
    s.chars().any(is_emoji)
}

/// Markdown a chat reply or an example line must not contain: emphasis
/// (`**bold**`, `*narration*`), code, links, headings and list bullets.
/// `2*3*4` and a lone `*` are not emphasis.
pub fn contains_markdown(s: &str) -> bool {
    if s.contains("**") || s.contains('`') || s.contains("__") || s.contains("](") {
        return true;
    }
    s.lines().any(|line| {
        let t = line.trim_start();
        t.starts_with('#') || t.starts_with("- ") || t.starts_with("* ") || t.starts_with("> ") || has_emphasis(line)
    })
}

/// `*words*` on one line: an asterisk not after a letter or digit, text
/// that does not start with a space, and a closing asterisk after
/// something other than a space.
fn has_emphasis(line: &str) -> bool {
    let chars: Vec<char> = line.chars().collect();
    chars.iter().enumerate().any(|(i, &c)| {
        let opens = c == '*'
            && (i == 0 || !chars[i - 1].is_alphanumeric())
            && chars.get(i + 1).is_some_and(|n| !n.is_whitespace() && *n != '*');
        opens && (i + 2..chars.len()).any(|j| chars[j] == '*' && !chars[j - 1].is_whitespace())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scripts() {
        assert!("안녕".chars().all(is_hangul));
        assert!("ひらがなカタカナー".chars().all(is_kana));
        assert!(is_han('漢') && !is_han('か'));
        assert!(looks_japanese("今日は") && looks_japanese("ルナ") && !looks_japanese("루나"));
        assert!(!looks_japanese("Luna"));
        // Punctuation in the katakana block is not kana: Korean uses ・ too.
        assert!(!is_kana('・') && !is_kana('゠') && !contains_kana("루나・실버"));
        assert!(!looks_japanese("・") && !looks_japanese("ー") && looks_japanese("ルー"));
    }

    #[test]
    fn chinese_is_not_japanese() {
        assert!(reads_as_chinese("我很高兴见到你，今天也一起玩吧。"));
        assert!(reads_as_chinese("脏话") && reads_as_chinese("今天天气很好"));
        for japanese in ["今日は晴れ", "一緒に遊ぼう！", "悪口", "一期一会", "下品な言葉", "了解！"]
        {
            assert!(!reads_as_chinese(japanese), "{japanese}");
        }
    }

    #[test]
    fn emoji_and_speakable() {
        for c in [
            '😀', '♪', '★', '❤', '\u{FE0F}', '👍', '⏰', '⌚', '⏩', '▶', '◀', '●', '■', '©', '®', '‼', '⁉', '™', 'ℹ',
            '〽',
        ] {
            assert!(is_emoji(c), "{c:?}");
        }
        assert_eq!(plain_marks("すごい‼ 本当⁉"), "すごい!! 本当!?");
        for c in ['가', 'あ', 'A', '7', '漢', 'ー'] {
            assert!(!is_emoji(c) && is_speakable(c), "{c:?}");
        }
        assert_eq!(speakable_len("응... 그래!"), 3);
        assert_eq!(speakable_len("……」"), 0);
    }

    #[test]
    fn markdown() {
        assert!(contains_markdown("**굵게**"));
        assert!(contains_markdown("- 목록"));
        assert!(contains_markdown("# 제목"));
        assert!(!contains_markdown("그래, 1-2개 정도?"));
        assert!(!contains_markdown("*"));
        assert!(contains_markdown("*웃음* 안녕!") && contains_markdown("정말 *진짜로* 좋아"));
        assert!(contains_markdown("[여기](https://example.com) 봐"));
        assert!(!contains_markdown("2*3*4는 24야") && !contains_markdown("별 * 하나") && !contains_markdown("좋아~~"));
    }
}

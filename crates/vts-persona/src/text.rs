//! Character classes for Korean and Japanese text: which script a character
//! is in, and whether a speech synthesiser can say it.

/// A Hangul syllable or jamo.
pub fn is_hangul(c: char) -> bool {
    matches!(c, '\u{AC00}'..='\u{D7A3}' | '\u{1100}'..='\u{11FF}' | '\u{3130}'..='\u{318F}' | '\u{A960}'..='\u{A97F}')
}

/// Hiragana or katakana, including the long-vowel mark `ー` and half-width
/// katakana.
pub fn is_kana(c: char) -> bool {
    matches!(c, '\u{3041}'..='\u{309F}' | '\u{30A0}'..='\u{30FF}' | '\u{31F0}'..='\u{31FF}' | '\u{FF66}'..='\u{FF9F}')
}

/// A CJK ideograph (kanji / hanja / hanzi).
pub fn is_han(c: char) -> bool {
    matches!(c, '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}' | '\u{F900}'..='\u{FAFF}' | '\u{3005}')
}

/// Emoji and pictographs a voice cannot say: the emoji planes, dingbats and
/// miscellaneous symbols (`♪`, `★`, `❤`), variation selectors and the
/// zero-width joiner that glue emoji sequences together.
pub fn is_emoji(c: char) -> bool {
    matches!(
        c,
        '\u{1F000}'..='\u{1FAFF}'
            | '\u{2600}'..='\u{27BF}'
            | '\u{2B00}'..='\u{2BFF}'
            | '\u{2190}'..='\u{21FF}'
            | '\u{FE00}'..='\u{FE0F}'
            | '\u{200D}'
            | '\u{20E3}'
            | '\u{E0020}'..='\u{E007F}'
    )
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
    s.chars().any(|c| is_kana(c) || is_han(c)) && !contains_hangul(s)
}

pub fn contains_emoji(s: &str) -> bool {
    s.chars().any(is_emoji)
}

/// Markdown a chat reply or an example line must not contain: emphasis,
/// code, headings and list bullets.
pub fn contains_markdown(s: &str) -> bool {
    if s.contains("**") || s.contains('`') || s.contains("__") {
        return true;
    }
    s.lines().any(|line| {
        let t = line.trim_start();
        t.starts_with('#') || t.starts_with("- ") || t.starts_with("* ") || t.starts_with("> ")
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
    }

    #[test]
    fn emoji_and_speakable() {
        for c in ['😀', '♪', '★', '❤', '\u{FE0F}', '👍'] {
            assert!(is_emoji(c), "{c:?}");
        }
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
    }
}

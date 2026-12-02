//! Character error rate, the accuracy measure for Korean and Japanese
//! (`docs/design/stt.md`, "Accuracy"): the edit distance between the
//! normalised transcript and reference over the reference's length.
//!
//! Normalising is NFKC, then only letters and digits are kept (punctuation,
//! symbols and spaces dropped), as `crates/vts-voice/tests/talker_fixtures/cer.py`
//! does, so the numbers compare with the voice measurements.

use unicode_normalization::UnicodeNormalization;

/// NFKC, letters and digits only.
pub fn normalise(text: &str) -> String {
    text.nfkc().filter(|c| c.is_alphanumeric()).collect()
}

/// Levenshtein distance over characters.
pub fn distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut prev = row[0];
        row[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cur = (row[j + 1] + 1).min(row[j] + 1).min(prev + usize::from(ca != cb));
            prev = row[j + 1];
            row[j + 1] = cur;
        }
    }
    row[b.len()]
}

/// The character error rate of `hypothesis` against `reference`.
pub fn cer(reference: &str, hypothesis: &str) -> f64 {
    let (r, h) = (normalise(reference), normalise(hypothesis));
    distance(&r, &h) as f64 / r.chars().count().max(1) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn punctuation_and_width_do_not_count() {
        assert_eq!(cer("안녕하세요, 여러분.", "안녕하세요 여러분"), 0.0);
        assert_eq!(cer("こんばんは、皆さん。", "こんばんは 皆さん"), 0.0);
        assert_eq!(normalise("ＡＢＣ　１２３！"), "ABC123");
        assert_eq!(normalise("ラーメン々"), "ラーメン々");
        // Hangul syllables are compared whole (NFKC composes them).
        assert!((cer("등불을", "등부를") - 2.0 / 3.0).abs() < 1e-12);
        assert_eq!(distance("kitten", "sitting"), 3);
        assert_eq!(cer("", ""), 0.0);
    }
}

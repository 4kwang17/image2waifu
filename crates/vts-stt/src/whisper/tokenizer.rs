//! Whisper's tokens back to text: GPT-2's byte-level BPE vocabulary from
//! `tokenizer.json`, with the special tokens it adds.
//!
//! Decoding follows transformers (Apache-2.0,
//! <https://github.com/huggingface/transformers>):
//! `src/transformers/models/gpt2/tokenization_gpt2.py` (`bytes_to_unicode`)
//! and `src/transformers/tokenization_utils_base.py`
//! (`clean_up_tokenization`, which the Whisper tokenizers enable).

use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;

use crate::Error;

#[derive(Deserialize)]
struct TokenizerFile {
    model: BpeModel,
    #[serde(default)]
    added_tokens: Vec<AddedToken>,
}

#[derive(Deserialize)]
struct BpeModel {
    vocab: HashMap<String, u32>,
}

#[derive(Deserialize)]
struct AddedToken {
    id: u32,
    content: String,
}

#[derive(Deserialize, Default)]
struct TokenizerConfig {
    #[serde(default)]
    clean_up_tokenization_spaces: bool,
}

/// The vocabulary, for decoding.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    /// Token id to its byte-level string (or the special token's text).
    pieces: Vec<Option<String>>,
    by_text: HashMap<String, u32>,
    /// Ids at or above this are special (`<|endoftext|>` and after).
    first_special: u32,
    /// GPT-2's printable stand-in for each byte, inverted.
    byte_of: HashMap<char, u8>,
    clean_up: bool,
}

impl Tokenizer {
    /// `tokenizer.json` (and `tokenizer_config.json` when present) in `dir`.
    pub fn load(dir: &Path) -> Result<Self, Error> {
        let path = dir.join("tokenizer.json");
        let file: TokenizerFile = super::config::read_json(&path)?;
        let config_path = dir.join("tokenizer_config.json");
        let config: TokenizerConfig =
            if config_path.is_file() { super::config::read_json(&config_path)? } else { TokenizerConfig::default() };
        let mut by_text = file.model.vocab;
        for added in file.added_tokens {
            by_text.insert(added.content, added.id);
        }
        let first_special = *by_text
            .get("<|endoftext|>")
            .ok_or_else(|| Error::Format(format!("{}: no <|endoftext|>", path.display())))?;
        let len = by_text.values().copied().max().map_or(0, |m| m as usize + 1);
        if len > 1 << 20 {
            return Err(Error::Format(format!("{}: token ids up to {len}", path.display())));
        }
        let mut pieces = vec![None; len];
        for (text, &id) in &by_text {
            pieces[id as usize] = Some(text.clone());
        }
        let byte_of = bytes_to_unicode().into_iter().enumerate().map(|(b, c)| (c, b as u8)).collect();
        Ok(Self { pieces, by_text, first_special, byte_of, clean_up: config.clean_up_tokenization_spaces })
    }

    /// The id of a token's text (special tokens such as `<|ja|>` too).
    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.by_text.get(text).copied()
    }

    /// A token's stored text.
    pub fn piece(&self, id: u32) -> Option<&str> {
        self.pieces.get(id as usize)?.as_deref()
    }

    /// Whether `id` is a special token (an id at or past `<|endoftext|>`,
    /// timestamps included).
    pub fn is_special(&self, id: u32) -> bool {
        id >= self.first_special
    }

    /// The text of `ids` without special tokens, as transformers'
    /// `decode(ids, skip_special_tokens=True)` gives it. Bytes that do not
    /// form UTF-8 (a cut-off character) become U+FFFD.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if self.is_special(id) {
                continue;
            }
            if let Some(piece) = self.piece(id) {
                bytes.extend(piece.chars().filter_map(|c| self.byte_of.get(&c).copied()));
            }
        }
        let text = String::from_utf8_lossy(&bytes).into_owned();
        if self.clean_up { clean_up_tokenization(&text) } else { text }
    }
}

/// GPT-2's map from each byte to a printable character.
fn bytes_to_unicode() -> Vec<char> {
    let printable = |b: u32| (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
    let mut out = vec!['\0'; 256];
    let mut extra = 0;
    for b in 0..256u32 {
        out[b as usize] = if printable(b) {
            char::from_u32(b).expect("a Latin-1 code point")
        } else {
            extra += 1;
            char::from_u32(255 + extra).expect("a code point past Latin-1")
        };
    }
    out
}

/// transformers' `clean_up_tokenization`: no space before punctuation and
/// English contractions.
fn clean_up_tokenization(text: &str) -> String {
    text.replace(" .", ".")
        .replace(" ?", "?")
        .replace(" !", "!")
        .replace(" ,", ",")
        .replace(" ' ", "'")
        .replace(" n't", "n't")
        .replace(" 'm", "'m")
        .replace(" 's", "'s")
        .replace(" 've", "'ve")
        .replace(" 're", "'re")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_byte_map_is_gpt2s() {
        let map = bytes_to_unicode();
        assert_eq!(map[b' ' as usize], 'Ġ');
        assert_eq!(map[b'\n' as usize], 'Ċ');
        assert_eq!(map[b'A' as usize], 'A');
        assert_eq!(map[0], 'Ā');
        let mut seen = map.clone();
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), 256);
    }

    #[test]
    fn cleanup_joins_punctuation() {
        assert_eq!(clean_up_tokenization("Hello , world !"), "Hello, world!");
        assert_eq!(clean_up_tokenization("안녕하세요 ."), "안녕하세요.");
    }
}

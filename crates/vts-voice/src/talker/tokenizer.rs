// Ported from transformers (Apache-2.0):
// src/transformers/models/qwen2/tokenization_qwen2.py and
// src/transformers/convert_slow_tokenizer.py (Qwen2Converter).
// Copyright 2024 The Qwen team, Alibaba Group and The HuggingFace Inc. team.
// Copyright 2018 The HuggingFace Inc. team.

//! The Qwen2 byte-level BPE text tokenizer the talker reads its text with.
//!
//! Ported from the Qwen2 tokenizer that Qwen3-TTS loads through `transformers`
//! (`Qwen2Tokenizer` in `transformers/models/qwen2/tokenization_qwen2.py` and
//! its fast form built by `Qwen2Converter` in
//! `transformers/convert_slow_tokenizer.py`): the same added-token split, NFC
//! normalisation, pre-tokenizer pattern, byte-to-unicode table and merge
//! order, so the IDs match the Python tokenizer exactly (see
//! `tests/tokenizer_parity.rs`).
//!
//! The files are the ones every Qwen3-TTS snapshot ships: `vocab.json`,
//! `merges.txt` and `tokenizer_config.json` (for the added tokens).

use std::collections::HashMap;
use std::path::Path;

use fancy_regex::Regex;
use serde::Deserialize;
use unicode_normalization::UnicodeNormalization;

use crate::Error;

/// The Qwen2 pre-tokenizer pattern (`PRETOKENIZE_REGEX`).
const PRETOKENIZE: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// A Qwen2 BPE tokenizer: text to token IDs.
pub struct TextTokenizer {
    /// Token ID of each single byte (through GPT-2's byte-to-unicode table).
    byte_ids: [u32; 256],
    /// `(left, right)` → `(rank, merged id)`.
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Added tokens (special or not), matched verbatim before anything else.
    added: Vec<(String, u32)>,
    vocab: HashMap<String, u32>,
    pattern: Regex,
}

#[derive(Deserialize)]
struct TokenizerConfig {
    #[serde(default)]
    added_tokens_decoder: HashMap<String, AddedToken>,
}

#[derive(Deserialize)]
struct AddedToken {
    content: String,
}

impl TextTokenizer {
    /// Loads `vocab.json`, `merges.txt` and `tokenizer_config.json` from a
    /// model directory.
    pub fn from_dir(dir: &Path) -> Result<Self, Error> {
        let vocab =
            std::fs::read_to_string(dir.join("vocab.json")).map_err(|e| Error::io(dir.join("vocab.json"), e))?;
        let merges =
            std::fs::read_to_string(dir.join("merges.txt")).map_err(|e| Error::io(dir.join("merges.txt"), e))?;
        let config = std::fs::read_to_string(dir.join("tokenizer_config.json"))
            .map_err(|e| Error::io(dir.join("tokenizer_config.json"), e))?;
        Self::from_strs(&vocab, &merges, &config)
    }

    /// Builds the tokenizer from the contents of the three files.
    pub fn from_strs(vocab_json: &str, merges_txt: &str, tokenizer_config_json: &str) -> Result<Self, Error> {
        let vocab: HashMap<String, u32> =
            serde_json::from_str(vocab_json).map_err(|e| Error::Format(format!("vocab.json: {e}")))?;
        let config: TokenizerConfig = serde_json::from_str(tokenizer_config_json)
            .map_err(|e| Error::Format(format!("tokenizer_config.json: {e}")))?;

        let byte_chars = bytes_to_unicode();
        let mut byte_ids = [0u32; 256];
        for (b, c) in byte_chars.iter().enumerate() {
            byte_ids[b] = *vocab
                .get(&c.to_string())
                .ok_or_else(|| Error::Format(format!("vocab.json has no token for byte {b:#04x}")))?;
        }

        let mut merges = HashMap::new();
        let mut rank = 0u32;
        for (i, line) in merges_txt.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || (i == 0 && line.starts_with("#version")) {
                continue;
            }
            let (a, b) =
                line.split_once(' ').ok_or_else(|| Error::Format(format!("merges.txt line {}: {line:?}", i + 1)))?;
            let (Some(&ia), Some(&ib), Some(&ab)) = (vocab.get(a), vocab.get(b), vocab.get(&format!("{a}{b}"))) else {
                return Err(Error::Format(format!("merges.txt line {}: tokens not in vocab.json", i + 1)));
            };
            // A later duplicate never wins: the first (lowest) rank is kept.
            merges.entry((ia, ib)).or_insert((rank, ab));
            rank += 1;
        }

        let mut added: Vec<(String, u32)> = Vec::new();
        for (id, token) in config.added_tokens_decoder {
            let id: u32 = id.parse().map_err(|_| Error::Format(format!("tokenizer_config.json: bad token id {id}")))?;
            if token.content.is_empty() {
                // It would match everywhere without consuming anything.
                return Err(Error::Format(format!("tokenizer_config.json: added token {id} is empty")));
            }
            added.push((token.content, id));
        }
        added.sort_by_key(|(_, id)| *id);

        let pattern = Regex::new(PRETOKENIZE).map_err(|e| Error::Format(format!("pre-tokenizer pattern: {e}")))?;
        Ok(Self { byte_ids, merges, added, vocab, pattern })
    }

    /// The ID of a token written as its vocabulary string or added-token
    /// content (`"<|im_start|>"`, `"assistant"`).
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.added.iter().find(|(t, _)| t == token).map(|(_, id)| *id).or_else(|| self.vocab.get(token).copied())
    }

    /// Encodes text the way `Qwen2TokenizerFast(text)["input_ids"]` does (no
    /// BOS/EOS is added).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        let mut ids = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            match self.find_added(rest) {
                Some((start, len, id)) => {
                    self.encode_plain(&rest[..start], &mut ids)?;
                    ids.push(id);
                    rest = &rest[start + len..];
                }
                None => {
                    self.encode_plain(rest, &mut ids)?;
                    break;
                }
            }
        }
        Ok(ids)
    }

    /// `text` without the added tokens it spells out (`<|im_end|>`,
    /// `<tts_text_eod>`, ...): what is left is spoken as text. Encoded as
    /// is, they would be control tokens in the middle of the talker's
    /// prompt (text from a language model can hold them).
    pub fn strip_added_tokens<'a>(&self, text: &'a str) -> std::borrow::Cow<'a, str> {
        let Some(first) = self.find_added(text) else { return text.into() };
        let mut out = String::with_capacity(text.len());
        let mut rest = text;
        let mut found = Some(first);
        while let Some((start, len, _)) = found {
            out.push_str(&rest[..start]);
            rest = &rest[start + len..];
            found = self.find_added(rest);
        }
        out.push_str(rest);
        out.into()
    }

    /// The leftmost added token in `text`, the longest one where several
    /// start at the same place: `(byte offset, byte length, id)`.
    fn find_added(&self, text: &str) -> Option<(usize, usize, u32)> {
        for (start, _) in text.char_indices() {
            let tail = &text[start..];
            let best = self.added.iter().filter(|(t, _)| tail.starts_with(t.as_str())).max_by_key(|(t, _)| t.len());
            if let Some((t, id)) = best {
                return Some((start, t.len(), *id));
            }
        }
        None
    }

    /// Text without added tokens: NFC, pre-tokenize, byte-level BPE.
    fn encode_plain(&self, text: &str, ids: &mut Vec<u32>) -> Result<(), Error> {
        if text.is_empty() {
            return Ok(());
        }
        let normalized: String = text.nfc().collect();
        for piece in self.pattern.find_iter(&normalized) {
            let piece = piece.map_err(|e| Error::Format(format!("pre-tokenizer: {e}")))?;
            self.bpe(piece.as_str().as_bytes(), ids);
        }
        Ok(())
    }

    /// Byte-level BPE on one pre-tokenized piece: merge the lowest-ranked
    /// adjacent pair (the leftmost on ties) until none is left.
    fn bpe(&self, bytes: &[u8], ids: &mut Vec<u32>) {
        let mut symbols: Vec<u32> = bytes.iter().map(|&b| self.byte_ids[b as usize]).collect();
        loop {
            let mut best: Option<(u32, usize, u32)> = None;
            for i in 0..symbols.len().saturating_sub(1) {
                if let Some(&(rank, merged)) = self.merges.get(&(symbols[i], symbols[i + 1]))
                    && best.is_none_or(|(r, _, _)| rank < r)
                {
                    best = Some((rank, i, merged));
                }
            }
            let Some((_, i, merged)) = best else { break };
            symbols[i] = merged;
            symbols.remove(i + 1);
        }
        ids.extend_from_slice(&symbols);
    }
}

/// GPT-2's reversible byte-to-unicode table: printable Latin-1 bytes map to
/// themselves, the others to U+0100 onwards in byte order.
fn bytes_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut next = 256u32;
    for b in 0..=255u8 {
        let printable = matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
        table[b as usize] = if printable {
            char::from(b)
        } else {
            let c = char::from_u32(next).unwrap_or('\0');
            next += 1;
            c
        };
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> TextTokenizer {
        // Bytes a, b, c, space (Ġ) plus merges "a b" → "ab", "ab c" → "abc".
        let mut vocab: Vec<(String, u32)> = Vec::new();
        for (b, c) in bytes_to_unicode().iter().enumerate() {
            vocab.push((c.to_string(), b as u32));
        }
        vocab.push(("ab".into(), 256));
        vocab.push(("abc".into(), 257));
        vocab.push(("Ġab".into(), 258));
        vocab.push(("Ġa".into(), 259));
        let vocab_json = serde_json::to_string(&vocab.into_iter().collect::<HashMap<_, _>>()).unwrap();
        let merges = "#version: 0.2\na b\nab c\nĠ a\nĠa b\n";
        let config = r#"{"added_tokens_decoder": {"300": {"content": "<|x|>"}, "301": {"content": "<|x|>y"}}}"#;
        TextTokenizer::from_strs(&vocab_json, merges, config).unwrap()
    }

    #[test]
    fn byte_table_is_a_bijection() {
        let table = bytes_to_unicode();
        let mut seen: Vec<char> = table.to_vec();
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), 256);
        assert_eq!(table[b' ' as usize], 'Ġ');
        assert_eq!(table[b'A' as usize], 'A');
    }

    #[test]
    fn merges_follow_rank_order() {
        let t = tiny();
        assert_eq!(t.encode("abc").unwrap(), vec![257]);
        assert_eq!(t.encode("abab").unwrap(), vec![256, 256]);
        // " ab" is one piece; "a b" (rank 0) merges before "Ġ a" (rank 2)
        // can, and nothing joins "Ġ" to "ab".
        assert_eq!(t.encode("c ab").unwrap(), vec![u32::from(b'c'), u32::from(b' '), 256]);
        // " a" has no "a b" to compete with.
        assert_eq!(t.encode(" a").unwrap(), vec![259]);
    }

    #[test]
    fn added_tokens_split_first_longest_wins() {
        let t = tiny();
        assert_eq!(t.encode("ab<|x|>yab").unwrap(), vec![256, 301, 256]);
        assert_eq!(t.encode("<|x|><|x|>").unwrap(), vec![300, 300]);
        assert_eq!(t.encode("").unwrap(), Vec::<u32>::new());
    }

    #[test]
    fn added_tokens_can_be_stripped_from_text() {
        let t = tiny();
        assert_eq!(t.strip_added_tokens("ab<|x|>yab<|x|>c"), "ababc");
        assert!(matches!(t.strip_added_tokens("abc"), std::borrow::Cow::Borrowed("abc")));
        assert_eq!(t.strip_added_tokens("<|x|><|x|>"), "");
    }

    #[test]
    fn an_empty_added_token_is_refused() {
        // It would match at every position without advancing: encode would
        // never end.
        let vocab: HashMap<String, u32> =
            bytes_to_unicode().iter().enumerate().map(|(b, c)| (c.to_string(), b as u32)).collect();
        let vocab = serde_json::to_string(&vocab).unwrap();
        let config = r#"{"added_tokens_decoder": {"300": {"content": ""}}}"#;
        let error = TextTokenizer::from_strs(&vocab, "", config).err().unwrap().to_string();
        assert!(error.contains("empty"), "{error}");
    }
}

//! A checkpoint's `config.json` and `generation_config.json`, the fields
//! the port reads (transformers' `WhisperConfig` and Whisper's
//! `GenerationConfig`).

use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;

use crate::Error;

/// The architecture (`config.json`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Config {
    pub num_mel_bins: usize,
    pub d_model: usize,
    pub encoder_layers: usize,
    pub encoder_attention_heads: usize,
    pub encoder_ffn_dim: usize,
    pub decoder_layers: usize,
    pub decoder_attention_heads: usize,
    pub decoder_ffn_dim: usize,
    pub max_source_positions: usize,
    pub max_target_positions: usize,
    pub vocab_size: usize,
    #[serde(default = "gelu")]
    pub activation_function: String,
    #[serde(default)]
    pub scale_embedding: bool,
    /// Not in every config; the generation config has it too.
    #[serde(default, deserialize_with = "list_or_null")]
    pub suppress_tokens: Vec<u32>,
    #[serde(default, deserialize_with = "list_or_null")]
    pub begin_suppress_tokens: Vec<u32>,
}

fn gelu() -> String {
    "gelu".into()
}

/// A token list that a checkpoint may also write as `null`.
fn list_or_null<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<u32>, D::Error> {
    Ok(Option::<Vec<u32>>::deserialize(d)?.unwrap_or_default())
}

impl Config {
    pub fn load(dir: &Path) -> Result<Self, Error> {
        let config: Self = read_json(&dir.join("config.json"))?;
        config.check()?;
        Ok(config)
    }

    /// What the port supports: the transformers Whisper architecture with
    /// GELU and widths that split into heads (no size may be 0).
    pub fn check(&self) -> Result<(), Error> {
        if self.activation_function != "gelu" {
            return Err(Error::Unsupported(format!("activation {:?} (only gelu)", self.activation_function)));
        }
        if self.scale_embedding {
            return Err(Error::Unsupported("scale_embedding".into()));
        }
        let heads_fit = |h: usize| h > 0 && self.d_model.is_multiple_of(h);
        if !heads_fit(self.encoder_attention_heads) || !heads_fit(self.decoder_attention_heads) {
            return Err(Error::Format(format!("d_model {} does not split into the heads", self.d_model)));
        }
        if self.max_source_positions * 2 != crate::mel::CHUNK_FRAMES {
            return Err(Error::Unsupported(format!(
                "max_source_positions {} (30 s windows have 1500)",
                self.max_source_positions
            )));
        }
        if self.num_mel_bins == 0 || self.vocab_size < 50_257 {
            return Err(Error::Format("num_mel_bins or vocab_size out of range".into()));
        }
        let sizes = [
            ("d_model", self.d_model),
            ("encoder_ffn_dim", self.encoder_ffn_dim),
            ("decoder_ffn_dim", self.decoder_ffn_dim),
            ("encoder_layers", self.encoder_layers),
            ("decoder_layers", self.decoder_layers),
            ("max_target_positions", self.max_target_positions),
        ];
        if let Some((name, _)) = sizes.iter().find(|(_, v)| *v == 0) {
            return Err(Error::Format(format!("{name} is 0")));
        }
        Ok(())
    }
}

/// Decoding settings (`generation_config.json`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct GenerationConfig {
    #[serde(default, deserialize_with = "list_or_null")]
    pub suppress_tokens: Vec<u32>,
    #[serde(default, deserialize_with = "list_or_null")]
    pub begin_suppress_tokens: Vec<u32>,
    pub decoder_start_token_id: u32,
    pub eos_token_id: u32,
    pub no_timestamps_token_id: u32,
    #[serde(default)]
    pub lang_to_id: HashMap<String, u32>,
    #[serde(default)]
    pub task_to_id: HashMap<String, u32>,
    #[serde(default)]
    pub is_multilingual: bool,
    /// The longest sequence, the prompt included (448 in every checkpoint
    /// measured; distillations may set less).
    #[serde(default = "max_length")]
    pub max_length: usize,
    /// The token that asks for the previous text as a prompt.
    #[serde(default)]
    pub prev_sot_token_id: Option<u32>,
}

fn max_length() -> usize {
    448
}

impl GenerationConfig {
    /// `generation_config.json` (one of [`crate::hub::REQUIRED_FILES`]),
    /// with the suppress lists from `config.json` when it has none, and
    /// every special token checked against the vocabulary.
    pub fn load(dir: &Path, config: &Config) -> Result<Self, Error> {
        let path = dir.join("generation_config.json");
        if !path.is_file() {
            return Err(Error::ModelNotFound(format!("{} has no generation_config.json", dir.display())));
        }
        let mut generation: Self = read_json(&path)?;
        if generation.suppress_tokens.is_empty() {
            generation.suppress_tokens = config.suppress_tokens.clone();
        }
        if generation.begin_suppress_tokens.is_empty() {
            generation.begin_suppress_tokens = config.begin_suppress_tokens.clone();
        }
        generation.check(config.vocab_size).map_err(|e| Error::Format(format!("{}: {e}", path.display())))?;
        Ok(generation)
    }

    /// The ids decoding reads are tokens of a `vocab_size` vocabulary, and
    /// there is a transcribe task.
    pub fn check(&self, vocab_size: usize) -> Result<(), String> {
        if !self.task_to_id.contains_key("transcribe") {
            return Err("no transcribe task id".into());
        }
        if self.no_timestamps_token_id == 0 {
            return Err("no_timestamps_token_id is 0 (<|nospeech|> is the token before it)".into());
        }
        let named = [
            ("decoder_start_token_id", self.decoder_start_token_id),
            ("eos_token_id", self.eos_token_id),
            ("no_timestamps_token_id", self.no_timestamps_token_id),
        ];
        let ids = named
            .into_iter()
            .map(|(name, id)| (name.to_owned(), id))
            .chain(self.task_to_id.iter().map(|(k, &v)| (format!("task {k}"), v)))
            .chain(self.lang_to_id.iter().map(|(k, &v)| (format!("language {k}"), v)));
        for (name, id) in ids {
            if id as usize >= vocab_size {
                return Err(format!("{name} is token {id}, past the vocabulary ({vocab_size})"));
            }
        }
        if self.max_length == 0 {
            return Err("max_length is 0".into());
        }
        Ok(())
    }

    /// The id of `<|ko|>` and the like.
    pub fn language_token(&self, code: &str) -> Option<u32> {
        self.lang_to_id.get(&format!("<|{code}|>")).copied()
    }

    /// `<|nospeech|>` (`<|nocaptions|>` in older vocabularies): the token
    /// before `<|notimestamps|>`, as transformers takes it.
    pub fn no_speech_token(&self) -> u32 {
        self.no_timestamps_token_id - 1
    }
}

pub(crate) fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T, Error> {
    let text = std::fs::read_to_string(path).map_err(|e| Error::io(path, e))?;
    serde_json::from_str(&text).map_err(|e| Error::Format(format!("{}: {e}", path.display())))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> Config {
        serde_json::from_str(
            r#"{"num_mel_bins": 80, "d_model": 768, "encoder_layers": 12, "encoder_attention_heads": 12,
                "encoder_ffn_dim": 3072, "decoder_layers": 12, "decoder_attention_heads": 12,
                "decoder_ffn_dim": 3072, "max_source_positions": 1500, "max_target_positions": 448,
                "vocab_size": 51865, "suppress_tokens": null}"#,
        )
        .unwrap()
    }

    fn generation() -> GenerationConfig {
        serde_json::from_str(
            r#"{"decoder_start_token_id": 50258, "eos_token_id": 50257, "no_timestamps_token_id": 50363,
                "task_to_id": {"transcribe": 50359}, "lang_to_id": {"<|ko|>": 50264},
                "begin_suppress_tokens": null}"#,
        )
        .unwrap()
    }

    #[test]
    fn sizes_of_zero_are_refused() {
        let ok = config();
        assert!(ok.check().is_ok());
        assert!(ok.suppress_tokens.is_empty(), "null is an empty list");
        for broken in [
            Config { d_model: 0, ..ok.clone() },
            Config { encoder_ffn_dim: 0, ..ok.clone() },
            Config { decoder_ffn_dim: 0, ..ok.clone() },
            Config { max_target_positions: 0, ..ok.clone() },
        ] {
            assert!(matches!(broken.check(), Err(Error::Format(_))), "{broken:?}");
        }
    }

    #[test]
    fn special_tokens_must_be_in_the_vocabulary() {
        let ok = generation();
        assert!(ok.check(51_865).is_ok());
        assert!(ok.begin_suppress_tokens.is_empty(), "null is an empty list");
        assert_eq!(ok.no_speech_token(), 50362);
        let error = |g: GenerationConfig| g.check(51_865).unwrap_err();
        assert!(error(GenerationConfig { no_timestamps_token_id: 0, ..ok.clone() }).contains("is 0"));
        assert!(error(GenerationConfig { eos_token_id: 60_000, ..ok.clone() }).contains("past the vocabulary"));
        let mut far = ok.clone();
        far.lang_to_id.insert("<|ja|>".into(), 99_999);
        assert!(error(far).contains("language <|ja|>"));
        assert!(error(GenerationConfig { task_to_id: HashMap::new(), ..ok }).contains("transcribe"));
    }
}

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
    #[serde(default)]
    pub suppress_tokens: Vec<u32>,
    #[serde(default)]
    pub begin_suppress_tokens: Vec<u32>,
}

fn gelu() -> String {
    "gelu".into()
}

impl Config {
    pub fn load(dir: &Path) -> Result<Self, Error> {
        let config: Self = read_json(&dir.join("config.json"))?;
        config.check()?;
        Ok(config)
    }

    /// What the port supports: the transformers Whisper architecture with
    /// GELU and widths that split into heads.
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
        Ok(())
    }
}

/// Decoding settings (`generation_config.json`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct GenerationConfig {
    #[serde(default)]
    pub suppress_tokens: Vec<u32>,
    #[serde(default)]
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
    /// `generation_config.json`, or, for a checkpoint without one, what
    /// `config.json` holds (the suppress lists) and the tokenizer's ids.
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
        if !generation.task_to_id.contains_key("transcribe") {
            return Err(Error::Format(format!("{}: no transcribe task id", path.display())));
        }
        Ok(generation)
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

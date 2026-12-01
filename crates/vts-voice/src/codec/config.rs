// Ported from Qwen3-TTS (Apache-2.0):
// qwen_tts/core/tokenizer_12hz/configuration_qwen3_tts_tokenizer_v2.py.
// Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team.

//! The speech tokenizer's `config.json`.
//!
//! Field names and defaults follow the reference configuration classes, so a
//! missing field means what it means in Python.

use std::path::Path;

use serde::Deserialize;

use super::{Error, Result};

/// The `model_type` of the 12 Hz tokenizer; the 25 Hz one is a different model.
pub const MODEL_TYPE_12HZ: &str = "qwen3_tts_tokenizer_12hz";

/// The whole tokenizer configuration (`speech_tokenizer/config.json`).
#[derive(Debug, Clone, Deserialize)]
pub struct CodecConfig {
    /// Must be [`MODEL_TYPE_12HZ`].
    pub model_type: String,
    /// How many of the encoder's quantizers the codes keep (16).
    #[serde(default = "d_16")]
    pub encoder_valid_num_quantizers: usize,
    /// Sample rate the encoder expects (24 kHz).
    #[serde(default = "d_24000")]
    pub input_sample_rate: u32,
    /// Sample rate the decoder produces (24 kHz).
    #[serde(default = "d_24000")]
    pub output_sample_rate: u32,
    /// Waveform samples per code frame on the way out (1920: 12.5 frames/s).
    #[serde(default = "d_1920")]
    pub decode_upsample_rate: usize,
    /// Waveform samples per code frame on the way in.
    #[serde(default = "d_1920")]
    pub encode_downsample_rate: usize,
    /// The decoder (codes to waveform).
    #[serde(default)]
    pub decoder_config: DecoderConfig,
    /// The encoder (a Mimi model), kept raw until the encoder is ported.
    #[serde(default)]
    pub encoder_config: serde_json::Value,
}

/// `Qwen3TTSTokenizerV2DecoderConfig`.
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct DecoderConfig {
    /// Entries per codebook.
    pub codebook_size: usize,
    /// Width of the dequantised codes (the quantiser works at half of it).
    pub codebook_dim: usize,
    /// Width between the quantiser and the waveform decoder.
    pub latent_dim: usize,
    /// Transformer width.
    pub hidden_size: usize,
    /// Transformer MLP width.
    pub intermediate_size: usize,
    /// Transformer layers.
    pub num_hidden_layers: usize,
    /// Attention heads.
    pub num_attention_heads: usize,
    /// Key/value heads (grouped-query attention when fewer than the heads).
    pub num_key_value_heads: usize,
    /// Per-head width; `hidden_size / num_attention_heads` when absent.
    pub head_dim: Option<usize>,
    /// Bias on the attention projections.
    pub attention_bias: bool,
    /// Each position attends to itself and the `sliding_window - 1` before it.
    pub sliding_window: usize,
    /// RoPE base.
    pub rope_theta: f64,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f64,
    /// MLP activation; only `silu` is supported.
    pub hidden_act: String,
    /// Codebooks per frame.
    pub num_quantizers: usize,
    /// Upsampling factors of the waveform decoder blocks.
    pub upsample_rates: Vec<usize>,
    /// Upsampling factors between the transformer and the waveform decoder.
    pub upsampling_ratios: Vec<usize>,
    /// Channels entering the waveform decoder; halved by each block.
    pub decoder_dim: usize,
    /// Informational: positions the model was trained for.
    pub max_position_embeddings: usize,
}

impl Default for DecoderConfig {
    fn default() -> Self {
        // The Python defaults.
        Self {
            codebook_size: 2048,
            codebook_dim: 512,
            latent_dim: 1024,
            hidden_size: 1024,
            intermediate_size: 3072,
            num_hidden_layers: 8,
            num_attention_heads: 16,
            num_key_value_heads: 16,
            head_dim: None,
            attention_bias: false,
            sliding_window: 72,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            hidden_act: "silu".into(),
            num_quantizers: 16,
            upsample_rates: vec![8, 5, 4, 3],
            upsampling_ratios: vec![2, 2],
            decoder_dim: 1536,
            max_position_embeddings: 8000,
        }
    }
}

impl DecoderConfig {
    /// Per-head width.
    pub fn head_dim(&self) -> usize {
        self.head_dim.unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    /// Waveform samples per code frame: the product of every upsampling factor.
    pub fn total_upsample(&self) -> usize {
        self.upsample_rates.iter().chain(&self.upsampling_ratios).product()
    }

    /// Checks the shapes the port relies on.
    pub fn validate(&self) -> Result<()> {
        let bad = |m: String| Err(Error::Config(m));
        if self.hidden_act != "silu" {
            return bad(format!("hidden_act {:?} is not supported (only silu)", self.hidden_act));
        }
        if self.num_quantizers < 2 {
            return bad(format!("num_quantizers {} must be at least 2", self.num_quantizers));
        }
        if !self.codebook_dim.is_multiple_of(2) {
            return bad(format!("codebook_dim {} must be even", self.codebook_dim));
        }
        if self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || !self.num_attention_heads.is_multiple_of(self.num_key_value_heads)
        {
            return bad(format!(
                "{} attention heads cannot share {} key/value heads",
                self.num_attention_heads, self.num_key_value_heads
            ));
        }
        if !self.head_dim().is_multiple_of(2) {
            return bad(format!("head_dim {} must be even for RoPE", self.head_dim()));
        }
        if self.sliding_window == 0 {
            return bad("sliding_window must be positive".into());
        }
        if self.upsample_rates.iter().chain(&self.upsampling_ratios).any(|&r| r == 0) {
            return bad("upsampling factors must be positive".into());
        }
        if self.decoder_dim >> self.upsample_rates.len() == 0 {
            return bad(format!("decoder_dim {} is too small for the blocks", self.decoder_dim));
        }
        Ok(())
    }
}

impl CodecConfig {
    /// Reads and checks `config.json`.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|e| Error::io(path, e))?;
        Self::from_json(&text)
    }

    /// Parses and checks a `config.json` document.
    pub fn from_json(text: &str) -> Result<Self> {
        let config: Self = serde_json::from_str(text).map_err(|e| Error::Config(e.to_string()))?;
        if config.model_type != MODEL_TYPE_12HZ {
            return Err(Error::Config(format!(
                "model_type {:?} is not the 12 Hz tokenizer ({MODEL_TYPE_12HZ:?})",
                config.model_type
            )));
        }
        config.decoder_config.validate()?;
        let total = config.decoder_config.total_upsample();
        if total != config.decode_upsample_rate {
            return Err(Error::Config(format!(
                "the decoder upsamples by {total}, but decode_upsample_rate is {}",
                config.decode_upsample_rate
            )));
        }
        Ok(config)
    }
}

fn d_16() -> usize {
    16
}
fn d_24000() -> u32 {
    24000
}
fn d_1920() -> usize {
    1920
}

#[cfg(test)]
mod tests {
    use super::*;

    const RELEASED: &str = r#"{
      "model_type": "qwen3_tts_tokenizer_12hz",
      "decode_upsample_rate": 1920,
      "decoder_config": {
        "codebook_dim": 512, "codebook_size": 2048, "decoder_dim": 1536, "head_dim": 64,
        "hidden_size": 512, "intermediate_size": 1024, "latent_dim": 1024,
        "num_attention_heads": 16, "num_hidden_layers": 8, "num_key_value_heads": 16,
        "num_quantizers": 16, "sliding_window": 72, "upsample_rates": [8, 5, 4, 3],
        "upsampling_ratios": [2, 2], "semantic_codebook_size": 4096
      }
    }"#;

    #[test]
    fn released_config_parses() {
        let c = CodecConfig::from_json(RELEASED).unwrap();
        assert_eq!(c.decoder_config.total_upsample(), 1920);
        assert_eq!(c.decoder_config.head_dim(), 64);
        assert_eq!(c.output_sample_rate, 24000);
        assert_eq!(c.decoder_config.rms_norm_eps, 1e-5);
    }

    #[test]
    fn rejects_other_models_and_bad_shapes() {
        let other = RELEASED.replace("12hz", "25hz");
        assert!(CodecConfig::from_json(&other).is_err());
        let rate = RELEASED.replace("\"decode_upsample_rate\": 1920", "\"decode_upsample_rate\": 960");
        assert!(CodecConfig::from_json(&rate).is_err());
        let act = RELEASED.replace("\"hidden_size\": 512", "\"hidden_size\": 512, \"hidden_act\": \"gelu\"");
        assert!(CodecConfig::from_json(&act).is_err());
    }
}

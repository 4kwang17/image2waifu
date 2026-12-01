//! `config.json` and `generation_config.json` of a Qwen3-TTS 12 Hz model.
//!
//! Field names and defaults follow
//! `qwen_tts/core/models/configuration_qwen3_tts.py` (Qwen3-TTS, Apache-2.0).

use std::collections::BTreeMap;
use std::path::Path;

use serde::Deserialize;

use crate::Error;

/// The top-level `config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    pub tts_model_type: String,
    pub tts_model_size: String,
    #[serde(default)]
    pub tokenizer_type: String,
    pub im_start_token_id: u32,
    pub im_end_token_id: u32,
    pub tts_pad_token_id: u32,
    pub tts_bos_token_id: u32,
    pub tts_eos_token_id: u32,
    pub talker_config: TalkerConfig,
    #[serde(default)]
    pub speaker_encoder_config: Option<SpeakerEncoderConfig>,
}

/// What a checkpoint can do, from `tts_model_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    /// Speaks in a voice described by an instruction (`voice_design`).
    VoiceDesign,
    /// Speaks in the voice of a reference clip (`base`).
    Base,
    /// Speaks as one of a few built-in speakers (`custom_voice`).
    CustomVoice,
}

impl ModelConfig {
    pub fn from_file(path: &Path) -> Result<Self, Error> {
        let text = std::fs::read_to_string(path).map_err(|e| Error::io(path, e))?;
        serde_json::from_str(&text).map_err(|e| Error::Format(format!("{}: {e}", path.display())))
    }

    pub fn kind(&self) -> Result<ModelKind, Error> {
        match self.tts_model_type.as_str() {
            "voice_design" => Ok(ModelKind::VoiceDesign),
            "base" => Ok(ModelKind::Base),
            "custom_voice" => Ok(ModelKind::CustomVoice),
            other => Err(Error::Unsupported(format!("tts_model_type {other:?}"))),
        }
    }
}

/// A Qwen3 decoder stack: shared by the talker and its code predictor.
#[derive(Debug, Clone, Deserialize)]
pub struct DecoderConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub vocab_size: usize,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
}

fn default_hidden_act() -> String {
    "silu".into()
}

/// `talker_config`.
#[derive(Debug, Clone, Deserialize)]
pub struct TalkerConfig {
    #[serde(flatten)]
    pub decoder: DecoderConfig,
    pub num_code_groups: usize,
    pub text_hidden_size: usize,
    pub text_vocab_size: usize,
    pub codec_eos_token_id: u32,
    pub codec_think_id: u32,
    pub codec_nothink_id: u32,
    pub codec_think_bos_id: u32,
    pub codec_think_eos_id: u32,
    pub codec_pad_id: u32,
    pub codec_bos_id: u32,
    pub codec_language_id: BTreeMap<String, u32>,
    #[serde(default)]
    pub spk_id: BTreeMap<String, u32>,
    #[serde(default)]
    pub rope_scaling: Option<RopeScaling>,
    pub code_predictor_config: DecoderConfigWithGroups,
}

/// `talker_config.rope_scaling`: the multimodal RoPE layout. With text-only
/// positions (all three axes equal) it is plain RoPE, which is all the talker
/// ever sees.
#[derive(Debug, Clone, Deserialize)]
pub struct RopeScaling {
    #[serde(default)]
    pub mrope_section: Vec<usize>,
    #[serde(default)]
    pub interleaved: bool,
}

/// `code_predictor_config`.
#[derive(Debug, Clone, Deserialize)]
pub struct DecoderConfigWithGroups {
    #[serde(flatten)]
    pub decoder: DecoderConfig,
    pub num_code_groups: usize,
}

/// `speaker_encoder_config` (Base models only). Defaults from
/// `Qwen3TTSSpeakerEncoderConfig`.
#[derive(Debug, Clone, Deserialize)]
pub struct SpeakerEncoderConfig {
    #[serde(default = "d_mel_dim")]
    pub mel_dim: usize,
    #[serde(default = "d_enc_dim")]
    pub enc_dim: usize,
    #[serde(default = "d_enc_channels")]
    pub enc_channels: Vec<usize>,
    #[serde(default = "d_enc_kernel_sizes")]
    pub enc_kernel_sizes: Vec<usize>,
    #[serde(default = "d_enc_dilations")]
    pub enc_dilations: Vec<usize>,
    #[serde(default = "d_128")]
    pub enc_attention_channels: usize,
    #[serde(default = "d_8")]
    pub enc_res2net_scale: usize,
    #[serde(default = "d_128")]
    pub enc_se_channels: usize,
    #[serde(default = "d_sample_rate")]
    pub sample_rate: u32,
}

fn d_mel_dim() -> usize {
    128
}
fn d_enc_dim() -> usize {
    1024
}
fn d_enc_channels() -> Vec<usize> {
    vec![512, 512, 512, 512, 1536]
}
fn d_enc_kernel_sizes() -> Vec<usize> {
    vec![5, 3, 3, 3, 1]
}
fn d_enc_dilations() -> Vec<usize> {
    vec![1, 2, 3, 4, 1]
}
fn d_128() -> usize {
    128
}
fn d_8() -> usize {
    8
}
fn d_sample_rate() -> u32 {
    24000
}

/// `generation_config.json`: the sampling the model was released with.
#[derive(Debug, Clone, Deserialize)]
pub struct GenerationConfig {
    #[serde(default = "d_true")]
    pub do_sample: bool,
    #[serde(default = "d_50")]
    pub top_k: usize,
    #[serde(default = "d_one")]
    pub top_p: f32,
    #[serde(default = "d_temperature")]
    pub temperature: f32,
    #[serde(default = "d_repetition_penalty")]
    pub repetition_penalty: f32,
    #[serde(default = "d_true")]
    pub subtalker_dosample: bool,
    #[serde(default = "d_50")]
    pub subtalker_top_k: usize,
    #[serde(default = "d_one")]
    pub subtalker_top_p: f32,
    #[serde(default = "d_temperature")]
    pub subtalker_temperature: f32,
    #[serde(default = "d_max_new_tokens")]
    pub max_new_tokens: usize,
}

impl Default for GenerationConfig {
    /// The hard defaults of `Qwen3TTSModel._merge_generate_kwargs`.
    fn default() -> Self {
        Self {
            do_sample: true,
            top_k: 50,
            top_p: 1.0,
            temperature: 0.9,
            repetition_penalty: 1.05,
            subtalker_dosample: true,
            subtalker_top_k: 50,
            subtalker_top_p: 1.0,
            subtalker_temperature: 0.9,
            max_new_tokens: 2048,
        }
    }
}

impl GenerationConfig {
    /// Reads `generation_config.json`, or the defaults if there is none.
    pub fn from_file_or_default(path: &Path) -> Result<Self, Error> {
        match std::fs::read_to_string(path) {
            Ok(text) => serde_json::from_str(&text).map_err(|e| Error::Format(format!("{}: {e}", path.display()))),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(Error::io(path, e)),
        }
    }
}

fn d_true() -> bool {
    true
}
fn d_50() -> usize {
    50
}
fn d_one() -> f32 {
    1.0
}
fn d_temperature() -> f32 {
    0.9
}
fn d_repetition_penalty() -> f32 {
    1.05
}
fn d_max_new_tokens() -> usize {
    2048
}

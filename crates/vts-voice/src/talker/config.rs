// Ported from Qwen3-TTS (Apache-2.0):
// qwen_tts/core/models/configuration_qwen3_tts.py.
// Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team.

//! `config.json` and `generation_config.json` of a Qwen3-TTS 12 Hz model.
//!
//! Field names and defaults follow
//! `qwen_tts/core/models/configuration_qwen3_tts.py` (Qwen3-TTS, Apache-2.0).
//! Both are checked when read ([`ModelConfig::validate`],
//! [`GenerationConfig::validate`]): a damaged file is an error, not a panic
//! deep inside the model.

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
    /// Reads and [checks](Self::validate) `config.json`.
    pub fn from_file(path: &Path) -> Result<Self, Error> {
        let text = std::fs::read_to_string(path).map_err(|e| Error::io(path, e))?;
        Self::from_json(&text).map_err(|e| Error::Format(format!("{}: {e}", path.display())))
    }

    /// Parses and [checks](Self::validate) a `config.json` document.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let config: Self = serde_json::from_str(text).map_err(|e| e.to_string())?;
        config.validate()?;
        Ok(config)
    }

    /// The shapes and token ids the port indexes and divides by: heads
    /// that share key/value heads evenly, an even head width, every codec
    /// token inside the codec vocabulary and every text token inside the
    /// text vocabulary, a speaker encoder whose blocks split evenly.
    pub fn validate(&self) -> Result<(), String> {
        let tc = &self.talker_config;
        tc.decoder.validate("talker_config")?;
        tc.code_predictor_config.decoder.validate("code_predictor_config")?;
        if let Some(rope) = &tc.rope_scaling {
            rope.validate()?;
        }
        let codec = [
            ("codec_eos_token_id", tc.codec_eos_token_id),
            ("codec_think_id", tc.codec_think_id),
            ("codec_nothink_id", tc.codec_nothink_id),
            ("codec_think_bos_id", tc.codec_think_bos_id),
            ("codec_think_eos_id", tc.codec_think_eos_id),
            ("codec_pad_id", tc.codec_pad_id),
            ("codec_bos_id", tc.codec_bos_id),
        ];
        let languages = tc.codec_language_id.iter().map(|(k, v)| (k.as_str(), *v));
        for (name, id) in codec.into_iter().chain(languages) {
            if id as usize >= tc.decoder.vocab_size {
                return Err(format!("{name} {id} is outside the codec vocabulary of {}", tc.decoder.vocab_size));
            }
        }
        let text = [
            ("im_start_token_id", self.im_start_token_id),
            ("im_end_token_id", self.im_end_token_id),
            ("tts_pad_token_id", self.tts_pad_token_id),
            ("tts_bos_token_id", self.tts_bos_token_id),
            ("tts_eos_token_id", self.tts_eos_token_id),
        ];
        for (name, id) in text {
            if id as usize >= tc.text_vocab_size {
                return Err(format!("{name} {id} is outside the text vocabulary of {}", tc.text_vocab_size));
            }
        }
        if tc.text_hidden_size == 0 {
            return Err("talker_config: text_hidden_size is 0".into());
        }
        if let Some(se) = &self.speaker_encoder_config {
            se.validate()?;
        }
        Ok(())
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
    /// Sliding-window attention, which no released checkpoint uses and
    /// this port does not implement.
    #[serde(default)]
    pub use_sliding_window: bool,
    /// The positions the model was trained for (prompt and frames).
    #[serde(default)]
    pub max_position_embeddings: Option<usize>,
}

fn default_hidden_act() -> String {
    "silu".into()
}

impl DecoderConfig {
    /// What the decoder stack relies on (`what` names the section).
    pub fn validate(&self, what: &str) -> Result<(), String> {
        let (h, kv) = (self.num_attention_heads, self.num_key_value_heads);
        if h == 0 || kv == 0 || !h.is_multiple_of(kv) {
            return Err(format!("{what}: {h} attention heads cannot share {kv} key/value heads"));
        }
        if self.head_dim == 0 || !self.head_dim.is_multiple_of(2) {
            return Err(format!("{what}: head_dim {} must be even (RoPE)", self.head_dim));
        }
        if self.hidden_size == 0 || self.intermediate_size == 0 || self.vocab_size == 0 {
            return Err(format!("{what}: a zero width or vocabulary"));
        }
        if self.hidden_act != "silu" {
            return Err(format!("{what}: hidden_act {:?} is not supported (only silu)", self.hidden_act));
        }
        if self.use_sliding_window {
            return Err(format!("{what}: sliding-window attention is not supported"));
        }
        if !(self.rope_theta.is_finite() && self.rope_theta > 0.0)
            || !(self.rms_norm_eps.is_finite() && self.rms_norm_eps >= 0.0)
        {
            return Err(format!("{what}: rope_theta or rms_norm_eps is not usable"));
        }
        Ok(())
    }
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
    /// Only `default` (no frequency scaling) is implemented.
    #[serde(default)]
    pub rope_type: Option<String>,
    /// The older name of `rope_type`.
    #[serde(default, rename = "type")]
    pub kind: Option<String>,
}

impl RopeScaling {
    fn validate(&self) -> Result<(), String> {
        for t in [&self.rope_type, &self.kind].into_iter().flatten() {
            if t != "default" && t != "mrope" {
                return Err(format!("rope_scaling type {t:?} is not supported (only the default RoPE)"));
            }
        }
        Ok(())
    }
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

impl SpeakerEncoderConfig {
    fn validate(&self) -> Result<(), String> {
        let bad = |m: String| Err(format!("speaker_encoder_config: {m}"));
        let mel = super::mel::MelConfig::SPEAKER;
        if self.mel_dim != mel.n_mels || self.sample_rate != mel.sample_rate {
            return bad(format!(
                "{} mel bands at {} Hz (the encoder's spectrogram has {} at {} Hz)",
                self.mel_dim, self.sample_rate, mel.n_mels, mel.sample_rate
            ));
        }
        let ch = &self.enc_channels;
        if ch.len() < 3 || self.enc_kernel_sizes.len() != ch.len() || self.enc_dilations.len() != ch.len() {
            return bad("channel, kernel and dilation lists differ".into());
        }
        if self.enc_kernel_sizes.contains(&0) || self.enc_dilations.contains(&0) || ch.contains(&0) {
            return bad("a zero channel count, kernel or dilation".into());
        }
        let scale = self.enc_res2net_scale;
        if scale < 2 || ch[1..ch.len() - 1].iter().any(|c| !c.is_multiple_of(scale)) {
            return bad(format!("res2net scale {scale} does not split the channels {ch:?}"));
        }
        if self.enc_dim == 0 || self.enc_attention_channels == 0 || self.enc_se_channels == 0 {
            return bad("a zero width".into());
        }
        Ok(())
    }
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
/// A missing key, or one set to `null` (as Hugging Face files often have),
/// takes the reference's default.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(from = "RawGenerationConfig")]
pub struct GenerationConfig {
    pub do_sample: bool,
    pub top_k: usize,
    pub top_p: f32,
    pub temperature: f32,
    pub repetition_penalty: f32,
    pub subtalker_dosample: bool,
    pub subtalker_top_k: usize,
    pub subtalker_top_p: f32,
    pub subtalker_temperature: f32,
    pub max_new_tokens: usize,
}

/// [`GenerationConfig`] as the file has it: any key may be absent or null.
#[derive(Deserialize)]
struct RawGenerationConfig {
    #[serde(default)]
    do_sample: Option<bool>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    subtalker_dosample: Option<bool>,
    #[serde(default)]
    subtalker_top_k: Option<usize>,
    #[serde(default)]
    subtalker_top_p: Option<f32>,
    #[serde(default)]
    subtalker_temperature: Option<f32>,
    #[serde(default)]
    max_new_tokens: Option<usize>,
}

impl From<RawGenerationConfig> for GenerationConfig {
    fn from(r: RawGenerationConfig) -> Self {
        let d = Self::default();
        Self {
            do_sample: r.do_sample.unwrap_or(d.do_sample),
            top_k: r.top_k.unwrap_or(d.top_k),
            top_p: r.top_p.unwrap_or(d.top_p),
            temperature: r.temperature.unwrap_or(d.temperature),
            repetition_penalty: r.repetition_penalty.unwrap_or(d.repetition_penalty),
            subtalker_dosample: r.subtalker_dosample.unwrap_or(d.subtalker_dosample),
            subtalker_top_k: r.subtalker_top_k.unwrap_or(d.subtalker_top_k),
            subtalker_top_p: r.subtalker_top_p.unwrap_or(d.subtalker_top_p),
            subtalker_temperature: r.subtalker_temperature.unwrap_or(d.subtalker_temperature),
            max_new_tokens: r.max_new_tokens.unwrap_or(d.max_new_tokens),
        }
    }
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
    /// Reads and [checks](Self::validate) `generation_config.json`, or the
    /// defaults if there is none.
    pub fn from_file_or_default(path: &Path) -> Result<Self, Error> {
        let bad = |e: String| Error::Format(format!("{}: {e}", path.display()));
        match std::fs::read_to_string(path) {
            Ok(text) => {
                let config: Self = serde_json::from_str(&text).map_err(|e| bad(e.to_string()))?;
                config.validate().map_err(bad)?;
                Ok(config)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(Error::io(path, e)),
        }
    }

    /// Sampling settings that mean something: a positive, finite
    /// temperature and penalty, `top_p` in (0, 1], room for a frame. The
    /// reference refuses the same (transformers' logits warpers raise).
    pub fn validate(&self) -> Result<(), String> {
        check_sampling("", self.temperature, self.top_p)?;
        check_sampling("subtalker_", self.subtalker_temperature, self.subtalker_top_p)?;
        if !(self.repetition_penalty.is_finite() && self.repetition_penalty > 0.0) {
            return Err(format!("repetition_penalty {} must be a positive number", self.repetition_penalty));
        }
        if self.max_new_tokens < 2 {
            return Err(format!("max_new_tokens {} leaves no frame", self.max_new_tokens));
        }
        Ok(())
    }
}

/// A temperature and `top_p` that sampling can use.
pub(crate) fn check_sampling(prefix: &str, temperature: f32, top_p: f32) -> Result<(), String> {
    if !(temperature.is_finite() && temperature > 0.0) {
        return Err(format!(
            "{prefix}temperature {temperature} must be a positive number (greedy is do_sample: false)"
        ));
    }
    if !(top_p > 0.0 && top_p <= 1.0) {
        return Err(format!("{prefix}top_p {top_p} must be in (0, 1]"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn released() -> String {
        let dir = super::super::hub::find_snapshot("Qwen/Qwen3-TTS-12Hz-0.6B-Base");
        match dir {
            Ok(dir) => std::fs::read_to_string(dir.join("config.json")).unwrap(),
            Err(_) => String::new(),
        }
    }

    #[test]
    fn generation_config_takes_defaults_for_null_and_refuses_nonsense() {
        let g: GenerationConfig =
            serde_json::from_str(r#"{"top_k": null, "temperature": 0.7, "transformers_version": "4.57"}"#).unwrap();
        assert_eq!((g.top_k, g.temperature), (50, 0.7));
        assert_eq!(serde_json::from_str::<GenerationConfig>("{}").unwrap(), GenerationConfig::default());
        assert!(g.validate().is_ok() && GenerationConfig::default().validate().is_ok());
        for bad in [
            GenerationConfig { temperature: 0.0, ..GenerationConfig::default() },
            GenerationConfig { subtalker_temperature: -1.0, ..GenerationConfig::default() },
            GenerationConfig { temperature: f32::NAN, ..GenerationConfig::default() },
            GenerationConfig { top_p: 0.0, ..GenerationConfig::default() },
            GenerationConfig { repetition_penalty: 0.0, ..GenerationConfig::default() },
            GenerationConfig { max_new_tokens: 1, ..GenerationConfig::default() },
        ] {
            assert!(bad.validate().is_err(), "{bad:?}");
        }
    }

    #[test]
    fn damaged_model_configs_are_errors() {
        let text = released();
        if text.is_empty() {
            return eprintln!("skipped: needs Qwen3-TTS-12Hz-0.6B-Base");
        }
        assert!(ModelConfig::from_json(&text).is_ok());
        for (from, to, want) in [
            ("\"num_key_value_heads\": 8", "\"num_key_value_heads\": 0", "key/value heads"),
            ("\"codec_eos_token_id\": 2150", "\"codec_eos_token_id\": 9999", "codec_eos_token_id"),
            ("\"use_sliding_window\": false", "\"use_sliding_window\": true", "sliding-window"),
            ("\"rope_type\": \"default\"", "\"rope_type\": \"yarn\"", "yarn"),
            ("\"tts_pad_token_id\": 151671", "\"tts_pad_token_id\": 999999", "tts_pad_token_id"),
        ] {
            assert!(text.contains(from), "{from}");
            let error = ModelConfig::from_json(&text.replacen(from, to, 1)).unwrap_err();
            assert!(error.contains(want), "{to}: {error}");
        }
        let mut c = ModelConfig::from_json(&text).unwrap();
        c.speaker_encoder_config.as_mut().unwrap().enc_res2net_scale = 0;
        assert!(c.validate().unwrap_err().contains("res2net"));
    }
}

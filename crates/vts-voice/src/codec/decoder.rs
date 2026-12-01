// Ported from Qwen3-TTS (Apache-2.0):
// qwen_tts/core/tokenizer_12hz/modeling_qwen3_tts_tokenizer_v2.py
// (Qwen3TTSTokenizerV2Decoder: forward, chunked_decode;
// Qwen3TTSTokenizerV2Model.decode) and
// qwen_tts/inference/qwen3_tts_tokenizer.py (Qwen3TTSTokenizer.decode).
// Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team.

//! Codes to waveform.
//!
//! ```text
//! codes [Q, T] ─► dequantise ─► causal conv k3 ─► transformer (8 layers, window 72)
//!   ─► 2 × (transposed conv ×2 + ConvNeXt) ─► conv k7 ─► 4 decoder blocks (×8 ×5 ×4 ×3)
//!   ─► SnakeBeta ─► conv k7 ─► clamp ─► waveform [T × 1920] at 24 kHz
//! ```
//!
//! Every stage is causal, so the decoder can run a frame (or a few) at a
//! time with a [`DecoderState`] and give the same samples as one pass over
//! the whole sequence. [`CodecDecoder::decode`] instead follows the
//! reference exactly, restarting every 300 frames with 25 frames of left
//! context (see [`Restart`]).

use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;

use super::config::CodecConfig;
use super::nn::{
    Cache, CausalConv1d, CausalConvTranspose1d, ConvNeXtBlock, DecoderBlock, DecoderBlockCache, SnakeBeta,
};
use super::quantizer::Dequantizer;
use super::transformer::{KvCache, Transformer};
use super::weights::SafeTensorsFile;
use super::{Codes, Error, Result};

/// How the reference splits a long sequence (`chunked_decode`): it decodes
/// `chunk_frames` at a time from a fresh state, each chunk preceded by up to
/// `left_context_frames` frames whose audio is thrown away.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Restart {
    /// Frames per chunk (300 in the reference: 24 s).
    pub chunk_frames: usize,
    /// Frames re-decoded before each chunk (25 in the reference: 2 s).
    pub left_context_frames: usize,
}

impl Restart {
    /// The reference's `chunked_decode(chunk_size=300, left_context_size=25)`.
    pub const REFERENCE: Self = Self { chunk_frames: 300, left_context_frames: 25 };
}

/// Options for [`CodecDecoder::decode_with`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeOptions {
    /// Frames per forward pass. Only memory and speed depend on it, not the
    /// samples (up to float rounding).
    pub step_frames: usize,
    /// Restart like the reference (`Some`), or decode in one causal pass
    /// (`None`), which is what streaming gives.
    pub restart: Option<Restart>,
}

impl Default for DecodeOptions {
    /// The reference's chunking, run 4 frames (0.32 s) per pass: on CPU the
    /// working set then stays in cache, which beats larger passes.
    fn default() -> Self {
        Self { step_frames: 4, restart: Some(Restart::REFERENCE) }
    }
}

/// The 12 Hz speech tokenizer's decoder (`Qwen3TTSTokenizerV2Decoder`).
#[derive(Debug, Clone)]
pub struct CodecDecoder {
    config: CodecConfig,
    device: Device,
    dtype: DType,
    quantizer: Dequantizer,
    pre_conv: CausalConv1d,
    transformer: Transformer,
    upsample: Vec<(CausalConvTranspose1d, ConvNeXtBlock)>,
    head: CausalConv1d,
    blocks: Vec<DecoderBlock>,
    out_act: SnakeBeta,
    out_conv: CausalConv1d,
}

/// Everything the decoder carries from one call to the next: the left
/// context of every convolution and the transformer's key/value cache.
#[derive(Debug, Clone, Default)]
pub struct DecoderState {
    pre_conv: Cache,
    kv: KvCache,
    upsample: Vec<(Cache, Cache)>,
    head: Cache,
    blocks: Vec<DecoderBlockCache>,
    out_conv: Cache,
    frames: usize,
}

impl DecoderState {
    /// Frames decoded so far.
    pub fn frames(&self) -> usize {
        self.frames
    }
}

impl CodecDecoder {
    /// Loads the decoder from a `speech_tokenizer` directory (`config.json`
    /// and `model.safetensors`) in float32.
    pub fn load(dir: impl AsRef<Path>, device: &Device) -> Result<Self> {
        let dir = dir.as_ref();
        let config = CodecConfig::from_file(dir.join("config.json"))?;
        Self::load_with(config, dir.join("model.safetensors"), device, DType::F32)
    }

    /// Loads the decoder's tensors (`decoder.*`) from `weights` in `dtype`.
    pub fn load_with(config: CodecConfig, weights: impl AsRef<Path>, device: &Device, dtype: DType) -> Result<Self> {
        let file = SafeTensorsFile::open(weights)?;
        let tensors = file.load_prefix("decoder.", dtype, device)?;
        Self::from_var_builder(config, VarBuilder::from_tensors(tensors, dtype, device))
    }

    /// Builds the decoder from tensors named as in the checkpoint without the
    /// `decoder.` prefix.
    pub fn from_var_builder(config: CodecConfig, vb: VarBuilder) -> Result<Self> {
        let c = &config.decoder_config;
        c.validate()?;
        let quantizer = Dequantizer::load(vb.pp("quantizer"), c.num_quantizers, c.codebook_size, c.codebook_dim)?;
        let pre_conv = CausalConv1d::load(vb.pp("pre_conv"), c.codebook_dim, c.latent_dim, 3, 1, 1)?;
        let transformer = Transformer::load(vb.pp("pre_transformer"), c)?;
        let upsample = c
            .upsampling_ratios
            .iter()
            .enumerate()
            .map(|(i, &f)| {
                let vb = vb.pp("upsample").pp(i);
                Ok((
                    CausalConvTranspose1d::load(vb.pp(0), c.latent_dim, c.latent_dim, f, f)?,
                    ConvNeXtBlock::load(vb.pp(1), c.latent_dim)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let dvb = vb.pp("decoder");
        let head = CausalConv1d::load(dvb.pp(0), c.latent_dim, c.decoder_dim, 7, 1, 1)?;
        let blocks = c
            .upsample_rates
            .iter()
            .enumerate()
            .map(|(i, &r)| DecoderBlock::load(dvb.pp(i + 1), c.decoder_dim >> i, c.decoder_dim >> (i + 1), r))
            .collect::<Result<Vec<_>>>()?;
        let n = c.upsample_rates.len();
        let out_dim = c.decoder_dim >> n;
        let out_act = SnakeBeta::load(dvb.pp(n + 1), out_dim)?;
        let out_conv = CausalConv1d::load(dvb.pp(n + 2), out_dim, 1, 7, 1, 1)?;
        Ok(Self {
            device: vb.device().clone(),
            dtype: vb.dtype(),
            config,
            quantizer,
            pre_conv,
            transformer,
            upsample,
            head,
            blocks,
            out_act,
            out_conv,
        })
    }

    /// The tokenizer configuration.
    pub fn config(&self) -> &CodecConfig {
        &self.config
    }

    /// Output sample rate (24 kHz).
    pub fn sample_rate(&self) -> u32 {
        self.config.output_sample_rate
    }

    /// Waveform samples per code frame (1920).
    pub fn samples_per_frame(&self) -> usize {
        self.config.decoder_config.total_upsample()
    }

    /// Codes per frame (16).
    pub fn num_quantizers(&self) -> usize {
        self.config.decoder_config.num_quantizers
    }

    /// Entries per codebook (2048): every code must be below this.
    pub fn codebook_size(&self) -> usize {
        self.config.decoder_config.codebook_size
    }

    /// The device the weights live on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The weights' dtype.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// A state for decoding from the start of a sequence.
    pub fn new_state(&self) -> DecoderState {
        DecoderState::default()
    }

    /// Runs the network on `codes` (`[batch, quantizers, frames]`, integer)
    /// after whatever `state` has seen, giving `[batch, 1, frames * 1920]`
    /// samples in `[-1, 1]`. With a fresh state this is the reference's
    /// `Qwen3TTSTokenizerV2Decoder.forward`.
    pub fn forward(&self, codes: &Tensor, state: &mut DecoderState) -> Result<Tensor> {
        let (_, q, t) = codes.dims3()?;
        if q != self.num_quantizers() {
            return Err(Error::Codes(format!("expected {} codebooks, got {q}", self.num_quantizers())));
        }
        let h = self.quantizer.decode(codes)?;
        let h = self.pre_conv.forward(&h, &mut state.pre_conv)?;
        let h = self.transformer.forward(&h.transpose(1, 2)?.contiguous()?, &mut state.kv)?;
        let mut h = h.transpose(1, 2)?.contiguous()?;
        state.upsample.resize_with(self.upsample.len(), Default::default);
        for ((up, cnx), (c_up, c_cnx)) in self.upsample.iter().zip(state.upsample.iter_mut()) {
            h = up.forward(&h, c_up)?;
            h = cnx.forward(&h, c_cnx)?;
        }
        let mut h = self.head.forward(&h, &mut state.head)?;
        state.blocks.resize_with(self.blocks.len(), Default::default);
        for (block, cache) in self.blocks.iter().zip(state.blocks.iter_mut()) {
            h = block.forward(&h, cache)?;
        }
        let h = self.out_act.forward(&h)?;
        let h = self.out_conv.forward(&h, &mut state.out_conv)?;
        state.frames += t;
        Ok(h.clamp(-1f32, 1f32)?)
    }

    /// Decodes the next frames of a sequence: `codes.frames() * 1920` samples.
    pub fn decode_step(&self, state: &mut DecoderState, codes: &Codes) -> Result<Vec<f32>> {
        if codes.frames() == 0 {
            return Ok(Vec::new());
        }
        self.check(codes)?;
        let x = codes.to_tensor(&self.device)?;
        let y = self.forward(&x, state)?;
        Ok(y.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?)
    }

    /// Decodes a whole sequence exactly as the reference
    /// `Qwen3TTSTokenizer.decode` does: `codes.frames() * 1920` samples.
    pub fn decode(&self, codes: &Codes) -> Result<Vec<f32>> {
        self.decode_with(codes, &DecodeOptions::default())
    }

    /// Decodes a whole sequence with explicit chunking.
    pub fn decode_with(&self, codes: &Codes, opts: &DecodeOptions) -> Result<Vec<f32>> {
        self.check(codes)?;
        let n = codes.frames();
        let spf = self.samples_per_frame();
        let step = opts.step_frames.max(1);
        let mut out = Vec::with_capacity(n * spf);
        let run = |out: &mut Vec<f32>, from: usize, to: usize, skip: usize| -> Result<()> {
            let mut state = self.new_state();
            let mut at = from;
            while at < to {
                let end = (at + step).min(to);
                let wav = self.decode_step(&mut state, &codes.slice(at, end))?;
                let drop = skip.saturating_sub((at - from) * spf).min(wav.len());
                out.extend_from_slice(&wav[drop..]);
                at = end;
            }
            Ok(())
        };
        match opts.restart {
            None => run(&mut out, 0, n, 0)?,
            Some(r) => {
                let chunk = r.chunk_frames.max(1);
                let mut start = 0;
                while start < n {
                    let end = (start + chunk).min(n);
                    // As the reference: the full context only once there is more than it before.
                    let ctx = if start > r.left_context_frames { r.left_context_frames } else { start };
                    run(&mut out, start - ctx, end, ctx * spf)?;
                    start = end;
                }
            }
        }
        Ok(out)
    }

    /// A streaming decoder borrowing this model.
    pub fn stream(&self) -> Stream<'_> {
        Stream { decoder: self, state: self.new_state() }
    }

    fn check(&self, codes: &Codes) -> Result<()> {
        if codes.quantizers() != self.num_quantizers() {
            return Err(Error::Codes(format!(
                "expected {} codebooks, got {}",
                self.num_quantizers(),
                codes.quantizers()
            )));
        }
        if let Some(&bad) = codes.as_slice().iter().find(|&&c| c as usize >= self.codebook_size()) {
            return Err(Error::Codes(format!("code {bad} is outside the codebook of {}", self.codebook_size())));
        }
        Ok(())
    }
}

/// Frame-by-frame decoding: push codes as the talker makes them and get
/// their audio back at once.
#[derive(Debug)]
pub struct Stream<'a> {
    decoder: &'a CodecDecoder,
    state: DecoderState,
}

impl Stream<'_> {
    /// Decodes the next frames: `codes.frames() * 1920` samples.
    pub fn push(&mut self, codes: &Codes) -> Result<Vec<f32>> {
        self.decoder.decode_step(&mut self.state, codes)
    }

    /// Frames decoded so far.
    pub fn frames(&self) -> usize {
        self.state.frames
    }

    /// Starts a new sequence.
    pub fn reset(&mut self) {
        self.state = self.decoder.new_state();
    }
}

/// Finds a cached Qwen3-TTS 12 Hz `speech_tokenizer` directory.
///
/// Looks at `$VTS_SPEECH_TOKENIZER` first, then the Hugging Face hub cache
/// (`$HF_HUB_CACHE`, `$HF_HOME/hub`, `~/.cache/huggingface/hub`) for any
/// `Qwen/Qwen3-TTS-12Hz-*` snapshot. Every 12 Hz model ships the same
/// tokenizer.
pub fn find_speech_tokenizer() -> Option<PathBuf> {
    let ok = |d: &Path| d.join("config.json").is_file() && d.join("model.safetensors").is_file();
    if let Some(d) = std::env::var_os("VTS_SPEECH_TOKENIZER").map(PathBuf::from) {
        return ok(&d).then_some(d);
    }
    let mut hubs = Vec::new();
    if let Some(d) = std::env::var_os("HF_HUB_CACHE") {
        hubs.push(PathBuf::from(d));
    }
    if let Some(d) = std::env::var_os("HF_HOME") {
        hubs.push(PathBuf::from(d).join("hub"));
    }
    if let Some(d) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        hubs.push(PathBuf::from(d).join(".cache/huggingface/hub"));
    }
    for hub in hubs {
        let Ok(models) = std::fs::read_dir(&hub) else { continue };
        let mut models: Vec<PathBuf> = models
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("models--Qwen--Qwen3-TTS-12Hz-"))
            })
            .collect();
        models.sort();
        for model in models {
            let Ok(snaps) = std::fs::read_dir(model.join("snapshots")) else { continue };
            let mut snaps: Vec<PathBuf> = snaps.flatten().map(|e| e.path().join("speech_tokenizer")).collect();
            snaps.sort();
            if let Some(d) = snaps.into_iter().find(|d| ok(d)) {
                return Some(d);
            }
        }
    }
    None
}

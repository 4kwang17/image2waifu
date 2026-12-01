// Ported from Qwen3-TTS (Apache-2.0):
// qwen_tts/core/models/modeling_qwen3_tts.py.
// Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team.

//! The speaker encoder of the Base models: an ECAPA-TDNN that turns a clip of
//! speech into one vector (the "x-vector") the talker reads as its voice.
//!
//! Ported from `Qwen3TTSSpeakerEncoder`, `TimeDelayNetBlock`,
//! `Res2NetBlock`, `SqueezeExcitationBlock`, `SqueezeExcitationRes2NetBlock`,
//! `AttentiveStatisticsPooling` and `extract_speaker_embedding` in
//! `qwen_tts/core/models/modeling_qwen3_tts.py` (Qwen3-TTS, Apache-2.0).

use candle_core::{D, Device, Tensor};

use super::config::SpeakerEncoderConfig;
use super::mel::{MelConfig, log_mel, min_samples};
use super::weights::Weights;
use crate::Error;

/// `nn.Conv1d(padding="same", padding_mode="reflect")`.
struct Conv {
    weight: Tensor,
    bias: Tensor,
    kernel: usize,
    dilation: usize,
}

impl Conv {
    fn load(w: &Weights, name: &str, c_in: usize, c_out: usize, kernel: usize, dilation: usize) -> Result<Self, Error> {
        Ok(Self {
            weight: w.get(&format!("{name}.weight"), (c_out, c_in, kernel))?,
            bias: w.get(&format!("{name}.bias"), c_out)?,
            kernel,
            dilation,
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let total = self.dilation * (self.kernel - 1);
        let x = if total > 0 { reflect_pad(x, total / 2, total - total / 2)? } else { x.clone() };
        let y = x.conv1d(&self.weight, 0, 1, self.dilation, 1)?;
        y.broadcast_add(&self.bias.reshape((1, (), 1))?)
    }
}

/// Reflect-pads the last dimension of `(batch, channels, time)`.
fn reflect_pad(x: &Tensor, left: usize, right: usize) -> candle_core::Result<Tensor> {
    let n = x.dim(D::Minus1)?;
    if n < 2 {
        candle_core::bail!("reflect padding needs at least two frames, got {n}");
    }
    let period = 2 * (n as i64 - 1);
    let idx: Vec<u32> = (-(left as i64)..(n + right) as i64)
        .map(|i| {
            let mut j = i.rem_euclid(period);
            if j >= n as i64 {
                j = period - j;
            }
            j as u32
        })
        .collect();
    let idx = Tensor::from_vec(idx, n + left + right, x.device())?;
    x.index_select(&idx, 2)
}

/// Conv then ReLU.
struct Tdnn(Conv);

impl Tdnn {
    fn load(w: &Weights, c_in: usize, c_out: usize, kernel: usize, dilation: usize) -> Result<Self, Error> {
        Ok(Self(Conv::load(w, "conv", c_in, c_out, kernel, dilation)?))
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        self.0.forward(x)?.relu()
    }
}

struct SeRes2Block {
    tdnn1: Tdnn,
    res2: Vec<Tdnn>,
    scale: usize,
    tdnn2: Tdnn,
    se1: Conv,
    se2: Conv,
}

impl SeRes2Block {
    fn load(
        w: &Weights,
        cfg: &SpeakerEncoderConfig,
        c_in: usize,
        c_out: usize,
        k: usize,
        d: usize,
    ) -> Result<Self, Error> {
        let scale = cfg.enc_res2net_scale;
        let part = c_out / scale;
        let res2 = (0..scale - 1)
            .map(|i| Tdnn::load(&w.pp(format!("res2net_block.blocks.{i}")), part, part, k, d))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            tdnn1: Tdnn::load(&w.pp("tdnn1"), c_in, c_out, 1, 1)?,
            res2,
            scale,
            tdnn2: Tdnn::load(&w.pp("tdnn2"), c_out, c_out, 1, 1)?,
            se1: Conv::load(&w.pp("se_block"), "conv1", c_out, cfg.enc_se_channels, 1, 1)?,
            se2: Conv::load(&w.pp("se_block"), "conv2", cfg.enc_se_channels, c_out, 1, 1)?,
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let h = self.tdnn1.forward(x)?;
        let parts = h.chunk(self.scale, 1)?;
        let mut outs: Vec<Tensor> = Vec::with_capacity(self.scale);
        for (i, part) in parts.iter().enumerate() {
            let o = match i {
                0 => part.clone(),
                1 => self.res2[0].forward(part)?,
                _ => self.res2[i - 1].forward(&(part + &outs[i - 1])?)?,
            };
            outs.push(o);
        }
        let h = self.tdnn2.forward(&Tensor::cat(&outs, 1)?)?;
        let s = h.mean_keepdim(2)?;
        let s = candle_nn::ops::sigmoid(&self.se2.forward(&self.se1.forward(&s)?.relu()?)?)?;
        h.broadcast_mul(&s)? + x
    }
}

/// The ECAPA-TDNN speaker encoder.
pub struct SpeakerEncoder {
    first: Tdnn,
    blocks: Vec<SeRes2Block>,
    mfa: Tdnn,
    asp_tdnn: Tdnn,
    asp_conv: Conv,
    fc: Conv,
    sample_rate: u32,
    dim: usize,
    device: Device,
}

impl SpeakerEncoder {
    /// Loads only the speaker encoder of a Base checkpoint directory (its
    /// `config.json` and the `speaker_encoder.*` tensors of
    /// `model.safetensors`, about 0.1 GB of the file), in f32 on `device`:
    /// for comparing voices without loading the talker.
    pub fn load_checkpoint(dir: &std::path::Path, device: &Device) -> Result<Self, Error> {
        let config = super::ModelConfig::from_file(&dir.join("config.json"))?;
        let cfg = config.speaker_encoder_config.as_ref().ok_or_else(|| {
            Error::Unsupported(format!("{} has no speaker encoder (only Base models do)", dir.display()))
        })?;
        let file = super::weights::SafeTensors::open(&dir.join("model.safetensors"))?;
        let w = Weights::new(&file, candle_core::DType::F32, device, false);
        Self::load(&w.pp("speaker_encoder"), cfg)
    }

    /// Loads `speaker_encoder.*` (`w` is the `speaker_encoder` prefix).
    pub fn load(w: &Weights, cfg: &SpeakerEncoderConfig) -> Result<Self, Error> {
        let ch = &cfg.enc_channels;
        let (k, d) = (&cfg.enc_kernel_sizes, &cfg.enc_dilations);
        if ch.len() < 3 || k.len() != ch.len() || d.len() != ch.len() {
            return Err(Error::Format("speaker_encoder_config: channel, kernel and dilation lists differ".into()));
        }
        let n = ch.len();
        let first = Tdnn::load(&w.pp("blocks.0"), cfg.mel_dim, ch[0], k[0], d[0])?;
        let blocks = (1..n - 1)
            .map(|i| SeRes2Block::load(&w.pp(format!("blocks.{i}")), cfg, ch[i - 1], ch[i], k[i], d[i]))
            .collect::<Result<Vec<_>, _>>()?;
        let last = ch[n - 1];
        let mfa_in: usize = ch[1..n - 1].iter().sum();
        Ok(Self {
            first,
            blocks,
            mfa: Tdnn::load(&w.pp("mfa"), mfa_in, last, k[n - 1], d[n - 1])?,
            asp_tdnn: Tdnn::load(&w.pp("asp.tdnn"), last * 3, cfg.enc_attention_channels, 1, 1)?,
            asp_conv: Conv::load(&w.pp("asp"), "conv", cfg.enc_attention_channels, last, 1, 1)?,
            fc: Conv::load(w, "fc", last * 2, cfg.enc_dim, 1, 1)?,
            sample_rate: cfg.sample_rate,
            dim: cfg.enc_dim,
            device: w.device.clone(),
        })
    }

    /// Length of the embedding (the talker's hidden size).
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// The sample rate clips must have.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// The embedding of a mono clip at [`sample_rate`](Self::sample_rate).
    pub fn embed(&self, samples: &[f32]) -> Result<Vec<f32>, Error> {
        let cfg = MelConfig::SPEAKER;
        // Two spectrogram frames at least (the convolutions reflect-pad).
        let fewest = min_samples(&cfg, 2);
        if samples.len() < fewest {
            return Err(Error::Audio(format!(
                "the reference clip has {} samples; a speaker embedding needs at least {fewest}",
                samples.len()
            )));
        }
        if samples.iter().any(|s| !s.is_finite()) {
            return Err(Error::Audio("the reference clip holds a sample that is not a number".into()));
        }
        let (mel, frames) = log_mel(samples, &cfg);
        let mel = Tensor::from_vec(mel, (1, frames, cfg.n_mels), &self.device)?;
        let values: Vec<f32> = self.forward(&mel)?.flatten_all()?.to_vec1()?;
        if values.iter().any(|v| !v.is_finite()) {
            return Err(Error::Audio("the speaker embedding of this clip is not finite".into()));
        }
        Ok(values)
    }

    /// `(batch, frames, mels)` log-mel to `(batch, dim)`.
    pub fn forward(&self, mel: &Tensor) -> candle_core::Result<Tensor> {
        let x = mel.transpose(1, 2)?.contiguous()?;
        let mut h = self.first.forward(&x)?;
        let mut outs = Vec::with_capacity(self.blocks.len());
        for block in &self.blocks {
            h = block.forward(&h)?;
            outs.push(h.clone());
        }
        let h = self.mfa.forward(&Tensor::cat(&outs, 1)?)?;
        let pooled = self.pool(&h)?;
        self.fc.forward(&pooled)?.squeeze(2)
    }

    /// Attentive statistics pooling: `(b, c, t)` to `(b, 2c, 1)`.
    fn pool(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let t = x.dim(2)?;
        let uniform = Tensor::full(1.0 / t as f32, (1, 1, t), x.device())?.to_dtype(x.dtype())?;
        let (mean, std) = stats(x, &uniform)?;
        let ctx =
            Tensor::cat(&[x.clone(), mean.unsqueeze(2)?.repeat((1, 1, t))?, std.unsqueeze(2)?.repeat((1, 1, t))?], 1)?;
        let att = self.asp_conv.forward(&self.asp_tdnn.forward(&ctx)?.tanh()?)?;
        let att = candle_nn::ops::softmax_last_dim(&att)?;
        let (mean, std) = stats(x, &att)?;
        Tensor::cat(&[mean, std], 1)?.unsqueeze(2)
    }
}

/// Weighted mean and standard deviation over time (weights sum to 1).
fn stats(x: &Tensor, w: &Tensor) -> candle_core::Result<(Tensor, Tensor)> {
    let mean = x.broadcast_mul(w)?.sum(2)?;
    let dev = x.broadcast_sub(&mean.unsqueeze(2)?)?.sqr()?;
    let std = dev.broadcast_mul(w)?.sum(2)?.clamp(1e-12f32, f32::INFINITY)?.sqrt()?;
    Ok((mean, std))
}

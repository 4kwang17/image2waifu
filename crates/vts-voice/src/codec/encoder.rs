// Ported from transformers (Apache-2.0):
// src/transformers/models/mimi/modeling_mimi.py (MimiConv1d, MimiResnetBlock,
// MimiEncoder, MimiTransformerModel and its layers, MimiEuclideanCodebook,
// MimiResidualVectorQuantizer, MimiSplitResidualVectorQuantizer: the encode
// paths; MimiModel._encode_frame), as Qwen3-TTS uses it, and from Qwen3-TTS
// (Apache-2.0): qwen_tts/core/tokenizer_12hz/modeling_qwen3_tts_tokenizer_v2.py
// (Qwen3TTSTokenizerV2Encoder, Qwen3TTSTokenizerV2Model.encode).
// Copyright 2024 Kyutai, and the HuggingFace Inc. team.
// Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team.

//! Waveform to codes: the tokenizer's encoder, a Mimi model.
//!
//! ```text
//! 24 kHz mono ─► SEANet: conv k7 1 → 64, then per stride (4, 5, 6, 8): residual
//!   block, ELU, strided conv (channels ×2), then ELU, conv k3 1024 → 512   (25 Hz)
//!   ─► transformer (8 layers, causal, RoPE, LayerNorm, GELU MLP, layer scales)
//!   ─► conv k4 stride 2 (edge padding)                                      (12.5 Hz)
//!   ─► split RVQ encode: codebook 0 on its own projection; codebooks 1.. residual by
//!      residual on another; the first 16 codes per frame are kept
//! ```
//!
//! The encoder runs once per reference clip, so it decodes the whole clip in
//! one pass and does not stream.

use std::path::Path;

use candle_core::{D, DType, Device, Module, Tensor};
use candle_nn::{Linear, VarBuilder};

use super::config::{CodecConfig, EncoderConfig};
use super::nn::linear_no_bias;
use super::weights::SafeTensorsFile;
use super::{Codes, Error, Result};

/// How a convolution's input is padded beyond what the kernel needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pad {
    Zeros,
    /// Repeat the edge samples (`replicate`).
    Edge,
}

/// `MimiConv1d` with causal padding: `kernel - stride` on the left, and on
/// the right whatever makes the length a multiple of the stride.
#[derive(Debug, Clone)]
struct Conv {
    weight: Tensor,
    bias: Option<Tensor>,
    kernel: usize,
    stride: usize,
    dilation: usize,
    pad: Pad,
}

impl Conv {
    #[allow(clippy::too_many_arguments)]
    fn load(
        vb: VarBuilder,
        in_ch: usize,
        out_ch: usize,
        kernel: usize,
        stride: usize,
        dilation: usize,
        bias: bool,
        pad: Pad,
    ) -> Result<Self> {
        let vb = vb.pp("conv");
        let weight = vb.get((out_ch, in_ch, kernel), "weight")?;
        let bias = if bias { Some(vb.get(out_ch, "bias")?.reshape((1, out_ch, 1))?) } else { None };
        Ok(Self { weight, bias, kernel, stride, dilation, pad })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let len = x.dim(2)?;
        let k = (self.kernel - 1) * self.dilation + 1;
        let left = k - self.stride;
        // `_get_extra_padding_for_conv1d`: the last window must be whole.
        let right = len.div_ceil(self.stride) * self.stride - len;
        let xp = match self.pad {
            Pad::Zeros => x.pad_with_zeros(2, left, right)?,
            Pad::Edge => x.pad_with_same(2, left, right)?,
        };
        let y = xp.conv1d(&self.weight, 0, self.stride, self.dilation, 1)?;
        Ok(match &self.bias {
            Some(b) => y.broadcast_add(b)?,
            None => y,
        })
    }
}

/// `MimiResnetBlock`: ELU, conv k3 (dim → dim / compress), ELU, conv k1 back,
/// plus the input.
#[derive(Debug, Clone)]
struct ResBlock {
    conv1: Conv,
    conv2: Conv,
}

impl ResBlock {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.conv1.forward(&x.elu(1.0)?)?;
        let h = self.conv2.forward(&h.elu(1.0)?)?;
        Ok((x + h)?)
    }
}

#[derive(Debug, Clone)]
enum SeanetLayer {
    Conv(Conv),
    Res(ResBlock),
    Elu,
}

#[derive(Debug, Clone)]
struct TransformerLayer {
    norm1: (Tensor, Tensor),
    norm2: (Tensor, Tensor),
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    fc1: Linear,
    fc2: Linear,
    attn_scale: Tensor,
    mlp_scale: Tensor,
}

/// One group of residual codebooks (`MimiResidualVectorQuantizer.encode`).
#[derive(Debug, Clone)]
struct RvqEncoder {
    /// `input_proj` as `[dim, hidden]`.
    proj_t: Tensor,
    /// Per codebook: its rows `[size, dim]`, and `[dim + 2, size]` laid out
    /// for torch.cdist's single matrix product (see [`RvqEncoder::nearest`]).
    books: Vec<(Tensor, Tensor)>,
}

impl RvqEncoder {
    fn load(vb: VarBuilder, quantizers: usize, size: usize, dim: usize, hidden: usize) -> Result<Self> {
        let proj_t = vb.get((dim, hidden, 1), "input_proj.weight")?.squeeze(2)?.t()?.contiguous()?;
        let books = (0..quantizers)
            .map(|i| {
                let cb = vb.pp("layers").pp(i).pp("codebook");
                let usage = cb.get(size, "cluster_usage")?;
                let rows = cb.get((size, dim), "embed_sum")?.broadcast_div(&usage.maximum(1e-5)?.unsqueeze(1)?)?;
                let norm = rows.sqr()?.sum_keepdim(1)?;
                let aug = Tensor::cat(&[&rows, &Tensor::ones((size, 1), rows.dtype(), rows.device())?, &norm], 1)?;
                Ok((rows, aug.t()?.contiguous()?))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { proj_t, books })
    }

    /// The index of the nearest row of `aug`'s codebook for each row of `x`
    /// (`[n, dim]`), computed as torch.cdist does for large inputs: one
    /// product of `[-2x, |x|², 1]` and `[e, 1, |e|²]`, clamped at 0 and
    /// square-rooted, so near-ties round the same way.
    fn nearest(x: &Tensor, aug: &Tensor) -> Result<Tensor> {
        let n = x.dim(0)?;
        let xn = x.sqr()?.sum_keepdim(1)?;
        let xa = Tensor::cat(&[&(x * -2.0)?, &xn, &Tensor::ones((n, 1), x.dtype(), x.device())?], 1)?;
        let d = xa.matmul(aug)?.clamp(0f32, f32::INFINITY)?.sqrt()?;
        Ok(d.argmin(D::Minus1)?)
    }

    /// `x`: `[frames, hidden]` to codes `[frames, quantizers]` (u32), using
    /// the first `n` codebooks.
    fn encode(&self, x: &Tensor, n: usize) -> Result<Tensor> {
        let mut residual = x.matmul(&self.proj_t)?;
        let mut codes = Vec::with_capacity(n);
        for (rows, aug) in self.books.iter().take(n) {
            let idx = Self::nearest(&residual, aug)?;
            residual = (residual - rows.index_select(&idx, 0)?)?;
            codes.push(idx);
        }
        Ok(Tensor::stack(&codes, 1)?)
    }
}

/// The tokenizer's encoder (`Qwen3TTSTokenizerV2Encoder`, a `MimiModel`).
#[derive(Debug, Clone)]
pub struct CodecEncoder {
    config: EncoderConfig,
    device: Device,
    valid_quantizers: usize,
    samples_per_frame: usize,
    seanet: Vec<SeanetLayer>,
    layers: Vec<TransformerLayer>,
    downsample: Conv,
    semantic: RvqEncoder,
    acoustic: RvqEncoder,
    inv_freq: Vec<f32>,
}

impl CodecEncoder {
    /// Loads the encoder from a `speech_tokenizer` directory in float32.
    pub fn load(dir: impl AsRef<Path>, device: &Device) -> Result<Self> {
        let dir = dir.as_ref();
        let config = CodecConfig::from_file(dir.join("config.json"))?;
        let file = SafeTensorsFile::open(dir.join("model.safetensors"))?;
        let tensors = file.load_prefix("encoder.", DType::F32, device)?;
        Self::from_var_builder(&config, VarBuilder::from_tensors(tensors, DType::F32, device))
    }

    /// Builds the encoder from tensors named as in the checkpoint without the
    /// `encoder.` prefix.
    pub fn from_var_builder(config: &CodecConfig, vb: VarBuilder) -> Result<Self> {
        let c = config.encoder_config.clone();
        c.validate()?;
        if config.encoder_valid_num_quantizers <= c.num_semantic_quantizers
            || config.encoder_valid_num_quantizers > c.num_quantizers
        {
            return Err(Error::Config(format!(
                "encoder_valid_num_quantizers {} does not fit {} codebooks",
                config.encoder_valid_num_quantizers, c.num_quantizers
            )));
        }
        // MimiEncoder.
        let svb = vb.pp("encoder").pp("layers");
        let mut seanet = Vec::new();
        let conv = |i: usize, cin, cout, k, s, d| Conv::load(svb.pp(i), cin, cout, k, s, d, true, Pad::Zeros);
        seanet.push(SeanetLayer::Conv(conv(0, c.audio_channels, c.num_filters, c.kernel_size, 1, 1)?));
        let mut scale = 1;
        for &ratio in c.upsampling_ratios.iter().rev() {
            let dim = scale * c.num_filters;
            let hidden = dim / c.compress;
            for j in 0..c.num_residual_layers {
                let i = seanet.len();
                let block = svb.pp(i).pp("block");
                let d = c.dilation_growth_rate.pow(j as u32);
                seanet.push(SeanetLayer::Res(ResBlock {
                    conv1: Conv::load(block.pp(1), dim, hidden, c.residual_kernel_size, 1, d, true, Pad::Zeros)?,
                    conv2: Conv::load(block.pp(3), hidden, dim, 1, 1, 1, true, Pad::Zeros)?,
                }));
            }
            seanet.push(SeanetLayer::Elu);
            seanet.push(SeanetLayer::Conv(conv(seanet.len(), dim, dim * 2, ratio * 2, ratio, 1)?));
            scale *= 2;
        }
        seanet.push(SeanetLayer::Elu);
        seanet.push(SeanetLayer::Conv(conv(
            seanet.len(),
            scale * c.num_filters,
            c.hidden_size,
            c.last_kernel_size,
            1,
            1,
        )?));

        // MimiTransformerModel.
        let (h, hd, nh, nkv) = (c.hidden_size, c.head_dim(), c.num_attention_heads, c.num_key_value_heads);
        let layers = (0..c.num_hidden_layers)
            .map(|i| {
                let vb = vb.pp("encoder_transformer").pp("layers").pp(i);
                let a = vb.pp("self_attn");
                let norm = |n: &str| -> Result<(Tensor, Tensor)> {
                    Ok((vb.pp(n).get(h, "weight")?, vb.pp(n).get(h, "bias")?))
                };
                Ok(TransformerLayer {
                    norm1: norm("input_layernorm")?,
                    norm2: norm("post_attention_layernorm")?,
                    q: linear_no_bias(a.pp("q_proj"), h, nh * hd)?,
                    k: linear_no_bias(a.pp("k_proj"), h, nkv * hd)?,
                    v: linear_no_bias(a.pp("v_proj"), h, nkv * hd)?,
                    o: linear_no_bias(a.pp("o_proj"), nh * hd, h)?,
                    fc1: linear_no_bias(vb.pp("mlp").pp("fc1"), h, c.intermediate_size)?,
                    fc2: linear_no_bias(vb.pp("mlp").pp("fc2"), c.intermediate_size, h)?,
                    attn_scale: vb.get(h, "self_attn_layer_scale.scale")?,
                    mlp_scale: vb.get(h, "mlp_layer_scale.scale")?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let ratio = (c.encodec_frame_rate() / c.frame_rate) as usize;
        let downsample = Conv::load(vb.pp("downsample"), h, h, 2 * ratio, 2, 1, false, Pad::Edge)?;
        let q = vb.pp("quantizer");
        let semantic = RvqEncoder::load(
            q.pp("semantic_residual_vector_quantizer"),
            c.num_semantic_quantizers,
            c.codebook_size,
            c.codebook_dim,
            h,
        )?;
        // Only the acoustic codebooks the kept codes reach are needed.
        let acoustic = RvqEncoder::load(
            q.pp("acoustic_residual_vector_quantizer"),
            config.encoder_valid_num_quantizers - c.num_semantic_quantizers,
            c.codebook_size,
            c.codebook_dim,
            h,
        )?;
        let inv_freq = (0..hd / 2).map(|i| 1.0 / (c.rope_theta as f32).powf((2 * i) as f32 / hd as f32)).collect();
        Ok(Self {
            device: vb.device().clone(),
            valid_quantizers: config.encoder_valid_num_quantizers,
            samples_per_frame: config.encode_downsample_rate,
            config: c,
            seanet,
            layers,
            downsample,
            semantic,
            acoustic,
            inv_freq,
        })
    }

    /// Input sample rate (24 kHz).
    pub fn sample_rate(&self) -> u32 {
        self.config.sampling_rate
    }

    /// Codes per frame (16).
    pub fn num_quantizers(&self) -> usize {
        self.valid_quantizers
    }

    /// Encodes mono audio at [`sample_rate`](Self::sample_rate) into
    /// `ceil(len / 1920)` frames of codes, as `Qwen3TTSTokenizer.encode` does.
    pub fn encode(&self, samples: &[f32]) -> Result<Codes> {
        if samples.is_empty() {
            return Ok(Codes::empty(self.valid_quantizers));
        }
        let x = Tensor::from_slice(samples, (1, 1, samples.len()), &self.device)?;
        let mut h = x;
        for layer in &self.seanet {
            h = match layer {
                SeanetLayer::Conv(c) => c.forward(&h)?,
                SeanetLayer::Res(r) => r.forward(&h)?,
                SeanetLayer::Elu => h.elu(1.0)?,
            };
        }
        let h = self.transformer(&h.transpose(1, 2)?.contiguous()?)?;
        let h = self.downsample.forward(&h.transpose(1, 2)?.contiguous()?)?;
        // [1, hidden, frames] to [frames, hidden].
        let h = h.squeeze(0)?.t()?.contiguous()?;
        let semantic = self.semantic.encode(&h, self.config.num_semantic_quantizers)?;
        let acoustic = self.acoustic.encode(&h, self.valid_quantizers - self.config.num_semantic_quantizers)?;
        let codes = Tensor::cat(&[&semantic, &acoustic], 1)?;
        let frames = samples.len().div_ceil(self.samples_per_frame).min(codes.dim(0)?);
        Codes::from_tensor(&codes.narrow(0, 0, frames)?)
    }

    /// `MimiTransformerModel` over `[1, time, hidden]`: causal attention over
    /// the whole clip (the sdpa and eager paths ignore `sliding_window`).
    fn transformer(&self, x: &Tensor) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let c = &self.config;
        let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim());
        let half = self.inv_freq.len();
        let (mut cos, mut sin) = (Vec::with_capacity(t * half), Vec::with_capacity(t * half));
        for p in 0..t {
            for &f in &self.inv_freq {
                let a = f as f64 * p as f64;
                cos.push(a.cos() as f32);
                sin.push(a.sin() as f32);
            }
        }
        let cos = Tensor::from_vec(cos, (t, half), x.device())?;
        let sin = Tensor::from_vec(sin, (t, half), x.device())?;
        let mask: Vec<f32> = (0..t * t).map(|i| if i % t > i / t { f32::NEG_INFINITY } else { 0.0 }).collect();
        let mask = Tensor::from_vec(mask, (1, 1, t, t), x.device())?;
        let eps = c.norm_eps as f32;
        let mut h = x.clone();
        for l in &self.layers {
            let n = candle_nn::ops::layer_norm(&h, &l.norm1.0, &l.norm1.1, eps)?;
            let split = |y: Tensor, heads: usize| -> Result<Tensor> {
                Ok(y.reshape((b, t, heads, hd))?.transpose(1, 2)?.contiguous()?)
            };
            let q = candle_nn::rotary_emb::rope(&split(l.q.forward(&n)?, nh)?, &cos, &sin)?;
            let k = candle_nn::rotary_emb::rope(&split(l.k.forward(&n)?, nkv)?, &cos, &sin)?;
            let v = split(l.v.forward(&n)?, nkv)?;
            let (k, v) = if nh == nkv {
                (k, v)
            } else {
                let rep = nh / nkv;
                let r = |x: Tensor| -> Result<Tensor> {
                    Ok(x.unsqueeze(2)?.expand((b, nkv, rep, t, hd))?.reshape((b, nh, t, hd))?)
                };
                (r(k)?, r(v)?)
            };
            let scores = ((q.matmul(&k.t()?)? * (1.0 / (hd as f64).sqrt()))?).broadcast_add(&mask)?;
            let o = candle_nn::ops::softmax_last_dim(&scores)?.matmul(&v)?;
            let o = l.o.forward(&o.transpose(1, 2)?.reshape((b, t, nh * hd))?)?;
            h = (h + o.broadcast_mul(&l.attn_scale)?)?;
            let n = candle_nn::ops::layer_norm(&h, &l.norm2.0, &l.norm2.1, eps)?;
            let m = l.fc2.forward(&l.fc1.forward(&n)?.gelu_erf()?)?;
            h = (h + m.broadcast_mul(&l.mlp_scale)?)?;
        }
        Ok(h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn causal_padding_follows_mimi() {
        // kernel 4, stride 2, edge padding: 2 on the left, the right made whole.
        let w = Tensor::new(&[[[1f32, 0., 0., 0.]]], &Device::Cpu).unwrap();
        let conv = Conv { weight: w, bias: None, kernel: 4, stride: 2, dilation: 1, pad: Pad::Edge };
        let x = Tensor::new(&[[[5f32, 6., 7., 8., 9.]]], &Device::Cpu).unwrap();
        // Padded: 5 5 | 5 6 7 8 9 | 9 -> windows start at 0, 2, 4.
        let y = conv.forward(&x).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(y, [5., 5., 7.]);
        let conv = Conv { pad: Pad::Zeros, ..conv };
        let y = conv.forward(&x).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(y, [0., 5., 7.]);
    }

    #[test]
    fn nearest_row_by_euclidean_distance() {
        let rows = Tensor::new(&[[0f32, 0.], [1., 0.], [0., 2.]], &Device::Cpu).unwrap();
        let norm = rows.sqr().unwrap().sum_keepdim(1).unwrap();
        let ones = Tensor::ones((3, 1), DType::F32, &Device::Cpu).unwrap();
        let aug = Tensor::cat(&[&rows, &ones, &norm], 1).unwrap().t().unwrap().contiguous().unwrap();
        let x = Tensor::new(&[[0.9f32, 0.2], [0.1, 1.2], [-1., -1.]], &Device::Cpu).unwrap();
        let idx = RvqEncoder::nearest(&x, &aug).unwrap().to_vec1::<u32>().unwrap();
        assert_eq!(idx, [1, 2, 0]);
    }
}

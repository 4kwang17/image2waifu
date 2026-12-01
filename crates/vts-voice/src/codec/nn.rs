// Ported from Qwen3-TTS (Apache-2.0):
// qwen_tts/core/tokenizer_12hz/modeling_qwen3_tts_tokenizer_v2.py
// (Qwen3TTSTokenizerV2CausalConvNet, Qwen3TTSTokenizerV2CausalTransConvNet,
// Qwen3TTSTokenizerV2ConvNeXtBlock, SnakeBeta,
// Qwen3TTSTokenizerV2DecoderDecoderResidualUnit,
// Qwen3TTSTokenizerV2DecoderDecoderBlock).
// Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team.

//! The decoder's convolutional layers, written so they can run in pieces.
//!
//! Every layer is causal: an output sample depends only on input samples at
//! or before it. So instead of padding with zeros on the left as the
//! reference does, each layer keeps the tail of its previous input in a
//! cache (zeros before the first call). Feeding a sequence in pieces then
//! gives the same result as feeding it whole, which is what streaming needs.

use candle_core::{CpuStorage, CustomOp1, DType, Layout, Module, Shape, Tensor};
use candle_nn::{Linear, VarBuilder};
use rayon::prelude::*;

use super::Result;

/// The left context a causal layer carries between calls: `[batch, channels, n]`.
pub(crate) type Cache = Option<Tensor>;

/// Prepends the cached context (zeros on the first call) to `x` along time and
/// keeps the last `n` input steps as the new cache.
fn with_context(x: &Tensor, n: usize, cache: &mut Cache) -> Result<Tensor> {
    if n == 0 {
        return Ok(x.clone());
    }
    let (b, c, _) = x.dims3()?;
    let prev = match cache.take() {
        Some(p) => p,
        None => Tensor::zeros((b, c, n), x.dtype(), x.device())?,
    };
    let xp = Tensor::cat(&[&prev, x], 2)?;
    let len = xp.dim(2)?;
    *cache = Some(xp.narrow(2, len - n, n)?.contiguous()?);
    Ok(xp)
}

/// `Qwen3TTSTokenizerV2CausalConvNet` with stride 1 (all the decoder uses).
///
/// The reference pads `(kernel - 1) * dilation` zeros on the left; the cache
/// stands in for them.
#[derive(Debug, Clone)]
pub(crate) struct CausalConv1d {
    kind: ConvKind,
    /// `[1, out, 1]`.
    bias: Tensor,
    kernel: usize,
    dilation: usize,
}

#[derive(Debug, Clone)]
enum ConvKind {
    /// A full convolution as one matrix product: the kernel's taps laid side
    /// by side, `[1, out, kernel * in]` (tap-major), times the input's shifted
    /// copies stacked along channels. On CPU this is several times faster
    /// than candle's `conv1d` (im2col into time-major rows, then a transposing
    /// copy) at the decoder's shapes.
    Dense(Tensor),
    /// One group per channel: per-tap weights `[1, channels, 1]`, instead of a
    /// grouped convolution, which candle runs one group at a time.
    Depthwise(Vec<Tensor>),
}

impl CausalConv1d {
    /// Loads `conv.weight` / `conv.bias` under `vb`.
    pub(crate) fn load(
        vb: VarBuilder,
        in_ch: usize,
        out_ch: usize,
        kernel: usize,
        dilation: usize,
        groups: usize,
    ) -> Result<Self> {
        let vb = vb.pp("conv");
        let weight = vb.get((out_ch, in_ch / groups, kernel), "weight")?;
        let bias = vb.get(out_ch, "bias")?.reshape((1, out_ch, 1))?;
        let kind = if groups == 1 {
            ConvKind::Dense(weight.permute((0, 2, 1))?.reshape((1, out_ch, kernel * in_ch))?.contiguous()?)
        } else if groups == in_ch && in_ch == out_ch {
            let taps = (0..kernel)
                .map(|k| weight.narrow(2, k, 1)?.reshape((1, out_ch, 1)))
                .collect::<candle_core::Result<Vec<_>>>()?;
            ConvKind::Depthwise(taps)
        } else {
            return Err(super::Error::Config(format!("grouped convolution with {groups} groups is not supported")));
        };
        Ok(Self { kind, bias, kernel, dilation })
    }

    /// Input steps carried between calls.
    pub(crate) fn context(&self) -> usize {
        (self.kernel - 1) * self.dilation
    }

    /// `x`: `[batch, in, time]` to `[batch, out, time]`.
    pub(crate) fn forward(&self, x: &Tensor, cache: &mut Cache) -> Result<Tensor> {
        let ctx = self.context();
        let xp = with_context(x, ctx, cache)?;
        let t = xp.dim(2)? - ctx;
        let tap = |k: usize| xp.narrow(2, k * self.dilation, t);
        let y = match &self.kind {
            ConvKind::Dense(w) if self.kernel == 1 => w.broadcast_matmul(&xp)?,
            ConvKind::Dense(w) => {
                let taps = (0..self.kernel).map(tap).collect::<candle_core::Result<Vec<_>>>()?;
                w.broadcast_matmul(&Tensor::cat(&taps, 1)?)?
            }
            ConvKind::Depthwise(w) => {
                let mut acc = tap(0)?.broadcast_mul(&w[0])?;
                for (k, wk) in w.iter().enumerate().skip(1) {
                    acc = (acc + tap(k)?.broadcast_mul(wk)?)?;
                }
                acc
            }
        };
        Ok(y.broadcast_add(&self.bias)?)
    }
}

/// `Qwen3TTSTokenizerV2CausalTransConvNet`: a transposed convolution whose
/// output is cut to `stride` samples per input step.
///
/// The reference trims `kernel - stride` samples on the right, which are the
/// part that would need the next input step. Output step `n` mixes input
/// steps `n - history ..= n`, so the cache keeps the last `history` inputs.
#[derive(Debug, Clone)]
pub(crate) struct CausalConvTranspose1d {
    /// `[in, out, kernel]`.
    weight: Tensor,
    /// `[1, out, 1]`.
    bias: Tensor,
    stride: usize,
    history: usize,
}

impl CausalConvTranspose1d {
    /// Loads `conv.weight` / `conv.bias` under `vb`.
    pub(crate) fn load(vb: VarBuilder, in_ch: usize, out_ch: usize, kernel: usize, stride: usize) -> Result<Self> {
        let vb = vb.pp("conv");
        let weight = vb.get((in_ch, out_ch, kernel), "weight")?;
        let bias = vb.get(out_ch, "bias")?.reshape((1, out_ch, 1))?;
        if kernel < stride {
            return Err(super::Error::Config(format!(
                "transposed kernel {kernel} is shorter than its stride {stride}"
            )));
        }
        Ok(Self { weight, bias, stride, history: kernel.div_ceil(stride) - 1 })
    }

    /// `x`: `[batch, in, time]` to `[batch, out, time * stride]`.
    pub(crate) fn forward(&self, x: &Tensor, cache: &mut Cache) -> Result<Tensor> {
        let t = x.dim(2)?;
        let xp = with_context(x, self.history, cache)?;
        let y = xp.conv_transpose1d(&self.weight, 0, 0, self.stride, 1, 1)?;
        let y = y.narrow(2, self.history * self.stride, t * self.stride)?;
        Ok(y.broadcast_add(&self.bias)?)
    }
}

/// `SnakeBeta`: `x + sin²(x·eᵅ) / (eᵝ + 1e-9)`, per channel.
#[derive(Debug, Clone)]
pub(crate) struct SnakeBeta {
    /// `eᵅ` as `[1, channels, 1]`.
    alpha: Tensor,
    /// `1 / (eᵝ + 1e-9)` as `[1, channels, 1]`.
    inv_beta: Tensor,
    /// The same on the host, for the fused CPU kernel.
    fused: FusedSnake,
}

impl SnakeBeta {
    /// Loads `alpha` / `beta` (stored as logarithms) under `vb`.
    pub(crate) fn load(vb: VarBuilder, channels: usize) -> Result<Self> {
        let alpha = vb.get(channels, "alpha")?.exp()?.reshape((1, channels, 1))?;
        let inv_beta = (vb.get(channels, "beta")?.exp()? + 1e-9)?.recip()?.reshape((1, channels, 1))?;
        let host = |t: &Tensor| t.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>();
        let fused = FusedSnake { alpha: host(&alpha)?, inv_beta: host(&inv_beta)? };
        Ok(Self { alpha, inv_beta, fused })
    }

    /// `x`: `[batch, channels, time]`.
    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if x.device().is_cpu() && x.dtype() == DType::F32 {
            return Ok(x.contiguous()?.apply_op1_no_bwd(&self.fused)?);
        }
        self.forward_composed(x)
    }

    /// The same from candle's elementwise operations, for other devices.
    fn forward_composed(&self, x: &Tensor) -> Result<Tensor> {
        let s = x.broadcast_mul(&self.alpha)?.sin()?.sqr()?.broadcast_mul(&self.inv_beta)?;
        Ok((x + s)?)
    }
}

/// SnakeBeta in one parallel pass over the samples (the composed version
/// takes five passes, and the decoder runs it on tens of millions of samples
/// per second of audio).
#[derive(Debug, Clone)]
struct FusedSnake {
    alpha: Vec<f32>,
    inv_beta: Vec<f32>,
}

impl CustomOp1 for FusedSnake {
    fn name(&self) -> &'static str {
        "snake-beta"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> candle_core::Result<(CpuStorage, Shape)> {
        let (_, c, t) = layout.shape().dims3()?;
        if c != self.alpha.len() {
            candle_core::bail!("snake-beta: {c} channels, {} parameters", self.alpha.len())
        }
        let Some((start, end)) = layout.contiguous_offsets() else {
            candle_core::bail!("snake-beta: input must be contiguous")
        };
        let x = &storage.as_slice::<f32>()?[start..end];
        let mut y = vec![0f32; x.len()];
        // Rows of whole channels, enough per task to amortise scheduling.
        if let Some(rows) = 16384usize.checked_div(t) {
            let rows = rows.max(1);
            y.par_chunks_mut(rows * t).zip(x.par_chunks(rows * t)).enumerate().for_each(|(i, (ys, xs))| {
                for (r, (yr, xr)) in ys.chunks_mut(t).zip(xs.chunks(t)).enumerate() {
                    let ch = (i * rows + r) % c;
                    let (a, b) = (self.alpha[ch], self.inv_beta[ch]);
                    for (o, &v) in yr.iter_mut().zip(xr) {
                        let s = (v * a).sin();
                        *o = v + b * (s * s);
                    }
                }
            });
        }
        Ok((CpuStorage::F32(y), layout.shape().clone()))
    }
}

/// Loads a `nn.Linear` with bias.
pub(crate) fn linear(vb: VarBuilder, in_dim: usize, out_dim: usize) -> Result<Linear> {
    Ok(Linear::new(vb.get((out_dim, in_dim), "weight")?, Some(vb.get(out_dim, "bias")?)))
}

/// Loads a `nn.Linear` without bias.
pub(crate) fn linear_no_bias(vb: VarBuilder, in_dim: usize, out_dim: usize) -> Result<Linear> {
    Ok(Linear::new(vb.get((out_dim, in_dim), "weight")?, None))
}

/// `Qwen3TTSTokenizerV2ConvNeXtBlock`: causal depthwise convolution, layer
/// norm, a GELU MLP and a scaled residual.
#[derive(Debug, Clone)]
pub(crate) struct ConvNeXtBlock {
    dwconv: CausalConv1d,
    norm_weight: Tensor,
    norm_bias: Tensor,
    pwconv1: Linear,
    pwconv2: Linear,
    gamma: Tensor,
}

impl ConvNeXtBlock {
    pub(crate) fn load(vb: VarBuilder, dim: usize) -> Result<Self> {
        Ok(Self {
            dwconv: CausalConv1d::load(vb.pp("dwconv"), dim, dim, 7, 1, dim)?,
            norm_weight: vb.get(dim, "norm.weight")?,
            norm_bias: vb.get(dim, "norm.bias")?,
            pwconv1: linear(vb.pp("pwconv1"), dim, 4 * dim)?,
            pwconv2: linear(vb.pp("pwconv2"), 4 * dim, dim)?,
            gamma: vb.get(dim, "gamma")?,
        })
    }

    /// `x`: `[batch, dim, time]`.
    pub(crate) fn forward(&self, x: &Tensor, cache: &mut Cache) -> Result<Tensor> {
        let h = self.dwconv.forward(x, cache)?.transpose(1, 2)?.contiguous()?;
        let h = candle_nn::ops::layer_norm(&h, &self.norm_weight, &self.norm_bias, 1e-6)?;
        let h = self.pwconv1.forward(&h)?.gelu_erf()?;
        let h = self.pwconv2.forward(&h)?.broadcast_mul(&self.gamma)?;
        Ok((x + h.transpose(1, 2)?)?)
    }
}

/// `Qwen3TTSTokenizerV2DecoderDecoderResidualUnit`.
#[derive(Debug, Clone)]
pub(crate) struct ResidualUnit {
    act1: SnakeBeta,
    conv1: CausalConv1d,
    act2: SnakeBeta,
    conv2: CausalConv1d,
}

impl ResidualUnit {
    pub(crate) fn load(vb: VarBuilder, dim: usize, dilation: usize) -> Result<Self> {
        Ok(Self {
            act1: SnakeBeta::load(vb.pp("act1"), dim)?,
            conv1: CausalConv1d::load(vb.pp("conv1"), dim, dim, 7, dilation, 1)?,
            act2: SnakeBeta::load(vb.pp("act2"), dim)?,
            conv2: CausalConv1d::load(vb.pp("conv2"), dim, dim, 1, 1, 1)?,
        })
    }

    pub(crate) fn forward(&self, x: &Tensor, cache: &mut Cache) -> Result<Tensor> {
        let h = self.act1.forward(x)?;
        let h = self.conv1.forward(&h, cache)?;
        let h = self.act2.forward(&h)?;
        let h = self.conv2.forward(&h, &mut None)?;
        Ok((h + x)?)
    }
}

/// The dilations of the three residual units in each decoder block.
const DILATIONS: [usize; 3] = [1, 3, 9];

/// `Qwen3TTSTokenizerV2DecoderDecoderBlock`: SnakeBeta, an upsampling
/// transposed convolution, then three residual units.
#[derive(Debug, Clone)]
pub(crate) struct DecoderBlock {
    act: SnakeBeta,
    up: CausalConvTranspose1d,
    units: Vec<ResidualUnit>,
}

/// Caches of one [`DecoderBlock`].
#[derive(Debug, Clone, Default)]
pub(crate) struct DecoderBlockCache {
    up: Cache,
    units: [Cache; 3],
}

impl DecoderBlock {
    pub(crate) fn load(vb: VarBuilder, in_dim: usize, out_dim: usize, rate: usize) -> Result<Self> {
        let vb = vb.pp("block");
        let units = DILATIONS
            .iter()
            .enumerate()
            .map(|(i, &d)| ResidualUnit::load(vb.pp(i + 2), out_dim, d))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            act: SnakeBeta::load(vb.pp(0), in_dim)?,
            up: CausalConvTranspose1d::load(vb.pp(1), in_dim, out_dim, 2 * rate, rate)?,
            units,
        })
    }

    pub(crate) fn forward(&self, x: &Tensor, cache: &mut DecoderBlockCache) -> Result<Tensor> {
        let h = self.act.forward(x)?;
        let mut h = self.up.forward(&h, &mut cache.up)?;
        for (unit, c) in self.units.iter().zip(cache.units.iter_mut()) {
            h = unit.forward(&h, c)?;
        }
        Ok(h)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use candle_core::Device;

    use super::*;

    fn rand(shape: &[usize], seed: u64) -> Tensor {
        // A small deterministic generator keeps the tests reproducible.
        let n: usize = shape.iter().product();
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let v: Vec<f32> = (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect();
        Tensor::from_vec(v, shape, &Device::Cpu).unwrap()
    }

    fn vb(map: HashMap<String, Tensor>) -> VarBuilder<'static> {
        VarBuilder::from_tensors(map, DType::F32, &Device::Cpu)
    }

    fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
        (a - b).unwrap().abs().unwrap().flatten_all().unwrap().max(0).unwrap().to_scalar::<f32>().unwrap()
    }

    /// The reference: zero-pad on the left, then a plain convolution.
    fn reference_conv(x: &Tensor, w: &Tensor, b: &Tensor, dilation: usize, groups: usize) -> Tensor {
        let k = w.dim(2).unwrap();
        let pad = (k - 1) * dilation;
        let x = x.pad_with_zeros(2, pad, 0).unwrap();
        x.conv1d(w, 0, 1, dilation, groups).unwrap().broadcast_add(&b.reshape((1, (), 1)).unwrap()).unwrap()
    }

    #[test]
    fn causal_conv_matches_padding_and_streams() {
        for (groups, dilation) in [(1, 1), (1, 3), (6, 1), (6, 2)] {
            let (c, k) = (6, 7);
            let w = rand(&[c, c / groups, k], 1);
            let b = rand(&[c], 2);
            let map = [("conv.weight".to_string(), w.clone()), ("conv.bias".to_string(), b.clone())].into();
            let conv = CausalConv1d::load(vb(map), c, c, k, dilation, groups).unwrap();
            let x = rand(&[2, c, 40], 3);
            let want = reference_conv(&x, &w, &b, dilation, groups);
            let whole = conv.forward(&x, &mut None).unwrap();
            assert!(max_diff(&want, &whole) < 1e-5, "groups {groups} dilation {dilation}");
            // In uneven pieces, some shorter than the context.
            let mut cache = None;
            let mut parts = Vec::new();
            let mut at = 0;
            for len in [1, 3, 2, 11, 23] {
                parts.push(conv.forward(&x.narrow(2, at, len).unwrap(), &mut cache).unwrap());
                at += len;
            }
            let pieces = Tensor::cat(&parts, 2).unwrap();
            assert!(max_diff(&want, &pieces) < 1e-5, "groups {groups} dilation {dilation} streamed");
        }
    }

    #[test]
    fn causal_transposed_conv_matches_trim_and_streams() {
        for (k, s) in [(2, 2), (16, 8), (10, 5), (6, 3), (3, 2)] {
            let (ci, co) = (4, 3);
            let w = rand(&[ci, co, k], 4);
            let b = rand(&[co], 5);
            let map = [("conv.weight".to_string(), w.clone()), ("conv.bias".to_string(), b.clone())].into();
            let up = CausalConvTranspose1d::load(vb(map), ci, co, k, s).unwrap();
            let x = rand(&[1, ci, 12], 6);
            // The reference: a full transposed convolution, `kernel - stride` cut on the right.
            let full = x.conv_transpose1d(&w, 0, 0, s, 1, 1).unwrap();
            let want = full
                .narrow(2, 0, full.dim(2).unwrap() - (k - s))
                .unwrap()
                .broadcast_add(&b.reshape((1, co, 1)).unwrap())
                .unwrap();
            let whole = up.forward(&x, &mut None).unwrap();
            assert_eq!(whole.dims3().unwrap(), (1, co, 12 * s));
            assert!(max_diff(&want, &whole) < 1e-5, "k {k} s {s}");
            let mut cache = None;
            let a = up.forward(&x.narrow(2, 0, 5).unwrap(), &mut cache).unwrap();
            let b2 = up.forward(&x.narrow(2, 5, 1).unwrap(), &mut cache).unwrap();
            let c2 = up.forward(&x.narrow(2, 6, 6).unwrap(), &mut cache).unwrap();
            let pieces = Tensor::cat(&[a, b2, c2], 2).unwrap();
            assert!(max_diff(&want, &pieces) < 1e-5, "k {k} s {s} streamed");
        }
    }

    #[test]
    fn snake_beta_formula() {
        let alpha = Tensor::new(&[0.0f32, 0.5], &Device::Cpu).unwrap();
        let beta = Tensor::new(&[0.0f32, -1.0], &Device::Cpu).unwrap();
        let map = [("alpha".to_string(), alpha), ("beta".to_string(), beta)].into();
        let snake = SnakeBeta::load(vb(map), 2).unwrap();
        let x = Tensor::new(&[[[0.3f32, -1.2], [2.0, 0.7]]], &Device::Cpu).unwrap();
        let y = snake.forward(&x).unwrap().to_vec3::<f32>().unwrap();
        let f = |x: f32, a: f32, b: f32| x + (x * a.exp()).sin().powi(2) / (b.exp() + 1e-9);
        let want = [[f(0.3, 0.0, 0.0), f(-1.2, 0.0, 0.0)], [f(2.0, 0.5, -1.0), f(0.7, 0.5, -1.0)]];
        for (row, wrow) in y[0].iter().zip(want) {
            for (v, w) in row.iter().zip(wrow) {
                assert!((v - w).abs() < 1e-6, "{v} vs {w}");
            }
        }
        // The fused kernel against the composed one, over batches and many rows per task.
        let c = 5;
        let map = [("alpha".to_string(), rand(&[c], 7)), ("beta".to_string(), rand(&[c], 8))].into();
        let snake = SnakeBeta::load(vb(map), c).unwrap();
        for t in [1, 7, 3000, 20000] {
            let x = (rand(&[2, c, t], 9) * 6.0).unwrap();
            let d = max_diff(&snake.forward(&x).unwrap(), &snake.forward_composed(&x).unwrap());
            assert!(d < 1e-5, "t {t}: {d}");
        }
    }
}

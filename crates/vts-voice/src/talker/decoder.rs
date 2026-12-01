// Ported from Qwen3-TTS (Apache-2.0):
// qwen_tts/core/models/modeling_qwen3_tts.py.
// Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team.

//! The Qwen3 decoder stack shared by the talker and its code predictor.
//!
//! Ported from `qwen_tts/core/models/modeling_qwen3_tts.py` (Qwen3-TTS,
//! Apache-2.0): `Qwen3TTSRMSNorm`, `Qwen3TTSTalkerAttention` /
//! `Qwen3TTSAttention`, `Qwen3TTSTalkerTextMLP`, `Qwen3TTSTalkerDecoderLayer`
//! / `Qwen3TTSDecoderLayer`, `Qwen3TTSTalkerModel` /
//! `Qwen3TTSTalkerCodePredictorModel` and the default rotary embedding.
//!
//! The talker's rotary embedding is the multimodal ("M-RoPE", interleaved
//! sections `[24, 20, 20]`) kind, but the talker only ever sees text-like
//! positions, where the temporal, height and width indices are equal; then
//! every section rotates by the same angle and M-RoPE is exactly the plain
//! rotate-half RoPE implemented here.

use super::linear::Linear;
use candle_core::{D, DType, Device, Module, Tensor};

use super::config::DecoderConfig;
use super::weights::Weights;
use crate::Error;

/// Per-layer keys and values of the positions seen so far, in buffers with
/// room for more: a step writes its own position in place and attends to a
/// view of the filled part. (Concatenating instead copied the whole history
/// of every layer at every step, which grows with the utterance.)
#[derive(Default)]
pub struct KvCache {
    layers: Vec<Option<LayerCache>>,
}

/// One layer's keys and values, `(batch, kv heads, capacity, head dim)`,
/// filled up to `len`.
struct LayerCache {
    k: Tensor,
    v: Tensor,
    len: usize,
}

impl KvCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of cached positions.
    pub fn len(&self) -> usize {
        match self.layers.first() {
            Some(Some(c)) => c.len,
            _ => 0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Positions the buffers hold before they must grow.
    pub fn capacity(&self) -> usize {
        match self.layers.first() {
            Some(Some(c)) => c.k.dim(2).unwrap_or(0),
            _ => 0,
        }
    }

    fn append(&mut self, layer: usize, k: Tensor, v: Tensor) -> candle_core::Result<(Tensor, Tensor)> {
        if self.layers.len() <= layer {
            self.layers.resize_with(layer + 1, || None);
        }
        let entry = &mut self.layers[layer];
        let len = entry.as_ref().map_or(0, |c| c.len);
        let need = len + k.dim(2)?;
        let capacity = entry.as_ref().map_or(Ok(0), |c| c.k.dim(2))?;
        if need > capacity {
            // Double while small, then 1024 positions at a time: few copies,
            // little room unused.
            let grown = need.max(capacity + capacity.clamp(32, 1024)).next_multiple_of(32);
            let widen = |old: Option<&Tensor>, like: &Tensor| -> candle_core::Result<Tensor> {
                let (b, h, _, d) = like.dims4()?;
                let buffer = Tensor::zeros((b, h, grown, d), like.dtype(), like.device())?;
                if let Some(old) = old.filter(|_| len > 0) {
                    buffer.slice_set(&old.narrow(2, 0, len)?.contiguous()?, 2, 0)?;
                }
                Ok(buffer)
            };
            let k_buffer = widen(entry.as_ref().map(|c| &c.k), &k)?;
            let v_buffer = widen(entry.as_ref().map(|c| &c.v), &v)?;
            *entry = Some(LayerCache { k: k_buffer, v: v_buffer, len });
        }
        let Some(c) = entry.as_mut() else { candle_core::bail!("no cache for layer {layer}") };
        c.k.slice_set(&k.contiguous()?, 2, len)?;
        c.v.slice_set(&v.contiguous()?, 2, len)?;
        c.len = need;
        Ok((c.k.narrow(2, 0, need)?, c.v.narrow(2, 0, need)?))
    }
}

/// `weight * x / sqrt(mean(x²) + eps)` over the last dimension.
struct RmsNorm {
    weight: Tensor,
    eps: f32,
}

impl RmsNorm {
    fn load(w: &Weights, name: &str, size: usize, eps: f64) -> Result<Self, Error> {
        Ok(Self { weight: w.get(&format!("{name}.weight"), size)?, eps: eps as f32 })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        candle_nn::ops::rms_norm(&x.contiguous()?, &self.weight, self.eps)
    }
}

struct Attention {
    /// q, k and v projections stacked into one matrix.
    qkv: Linear,
    o_proj: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
}

impl Attention {
    fn load(w: &Weights, cfg: &DecoderConfig) -> Result<Self, Error> {
        cfg.validate("decoder").map_err(Error::Format)?;
        let (h, kv, hd, hidden) = (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.hidden_size);
        let q = w.linear("q_proj", hidden, h * hd, cfg.attention_bias)?;
        let k = w.linear("k_proj", hidden, kv * hd, cfg.attention_bias)?;
        let v = w.linear("v_proj", hidden, kv * hd, cfg.attention_bias)?;
        let weight = Tensor::cat(&[q.weight(), k.weight(), v.weight()], 0)?;
        let bias = match (q.bias(), k.bias(), v.bias()) {
            (Some(a), Some(b), Some(c)) => Some(Tensor::cat(&[a, b, c], 0)?),
            _ => None,
        };
        Ok(Self {
            qkv: Linear::new(weight, bias),
            o_proj: w.linear("o_proj", h * hd, hidden, cfg.attention_bias)?,
            q_norm: RmsNorm::load(w, "q_norm", hd, cfg.rms_norm_eps)?,
            k_norm: RmsNorm::load(w, "k_norm", hd, cfg.rms_norm_eps)?,
            heads: h,
            kv_heads: kv,
            head_dim: hd,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        rope: &(Tensor, Tensor),
        mask: Option<&Tensor>,
        cache: &mut KvCache,
        layer: usize,
    ) -> candle_core::Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let (h, kv, hd) = (self.heads, self.kv_heads, self.head_dim);
        let qkv = self.qkv.forward(x)?;
        let q = qkv.narrow(D::Minus1, 0, h * hd)?.reshape((b, t, h, hd))?;
        let k = qkv.narrow(D::Minus1, h * hd, kv * hd)?.reshape((b, t, kv, hd))?;
        let v = qkv.narrow(D::Minus1, (h + kv) * hd, kv * hd)?.reshape((b, t, kv, hd))?;
        let q = self.q_norm.forward(&q)?.transpose(1, 2)?.contiguous()?;
        let k = self.k_norm.forward(&k)?.transpose(1, 2)?.contiguous()?;
        let v = v.transpose(1, 2)?.contiguous()?;
        let q = candle_nn::rotary_emb::rope(&q, &rope.0, &rope.1)?;
        let k = candle_nn::rotary_emb::rope(&k, &rope.0, &rope.1)?;
        let (k, v) = cache.append(layer, k, v)?;

        // Grouped-query attention without repeating k and v: the `rep`
        // query heads that share a key head become extra rows (the mask
        // comes repeated to match, see `Decoder::forward_with`).
        let rep = h / kv;
        let q = q.reshape((b, kv, rep * t, hd))?;
        let scale = 1.0 / (hd as f64).sqrt();
        let mut att = (q.matmul(&k.t()?)? * scale)?;
        if let Some(mask) = mask {
            att = att.broadcast_add(mask)?;
        }
        // The softmax in f32 and the weights rounded once, as the reference
        // does (`softmax(..., dtype=torch.float32).to(query.dtype)`): candle's
        // bf16 softmax rounds each exponential (and on the CPU sums in bf16).
        let att = if att.dtype() == DType::F32 {
            candle_nn::ops::softmax_last_dim(&att)?
        } else {
            candle_nn::ops::softmax_last_dim(&att.to_dtype(DType::F32)?)?.to_dtype(att.dtype())?
        };
        let y = att.matmul(&v)?.reshape((b, h, t, hd))?.transpose(1, 2)?.reshape((b, t, h * hd))?;
        self.o_proj.forward(&y)
    }
}

struct Mlp {
    /// gate and up projections stacked into one matrix.
    gate_up: Linear,
    down: Linear,
    intermediate: usize,
}

impl Mlp {
    fn load(w: &Weights, cfg: &DecoderConfig) -> Result<Self, Error> {
        if cfg.hidden_act != "silu" {
            return Err(Error::Unsupported(format!("hidden_act {:?}", cfg.hidden_act)));
        }
        let (hidden, inter) = (cfg.hidden_size, cfg.intermediate_size);
        let gate = w.matrix("gate_proj.weight", (inter, hidden))?;
        let up = w.matrix("up_proj.weight", (inter, hidden))?;
        Ok(Self {
            gate_up: Linear::new(Tensor::cat(&[&gate, &up], 0)?, None),
            down: w.linear("down_proj", inter, hidden, false)?,
            intermediate: inter,
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let gu = self.gate_up.forward(x)?;
        let gate = gu.narrow(D::Minus1, 0, self.intermediate)?;
        let up = gu.narrow(D::Minus1, self.intermediate, self.intermediate)?;
        self.down.forward(&(candle_nn::ops::silu(&gate)? * up)?)
    }
}

struct Layer {
    input_norm: RmsNorm,
    attention: Attention,
    post_norm: RmsNorm,
    mlp: Mlp,
}

/// A stack of Qwen3 decoder layers with a final norm.
pub struct Decoder {
    layers: Vec<Layer>,
    norm: RmsNorm,
    /// RoPE's frequencies, `1 / θ^(2i / head_dim)` (computed in f32, as the
    /// reference does).
    inv_freq: Vec<f32>,
    /// cos and sin of positions `0..n` on the device, in the dtype last
    /// asked for, grown as positions are reached: one upload every few
    /// hundred positions instead of two on every step.
    rope_table: std::sync::Mutex<Option<RopeTable>>,
    /// Query heads per key/value head.
    group: usize,
    hidden: usize,
}

/// See [`Decoder::rope_table`].
struct RopeTable {
    cos: Tensor,
    sin: Tensor,
    positions: usize,
}

impl Decoder {
    /// Loads `layers.{i}.*` and `norm.weight` from `w` (the `model` prefix).
    pub fn load(w: &Weights, cfg: &DecoderConfig) -> Result<Self, Error> {
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let lw = w.pp(format!("layers.{i}"));
            layers.push(Layer {
                input_norm: RmsNorm::load(&lw, "input_layernorm", cfg.hidden_size, cfg.rms_norm_eps)?,
                attention: Attention::load(&lw.pp("self_attn"), cfg)?,
                post_norm: RmsNorm::load(&lw, "post_attention_layernorm", cfg.hidden_size, cfg.rms_norm_eps)?,
                mlp: Mlp::load(&lw.pp("mlp"), cfg)?,
            });
        }
        let theta = cfg.rope_theta as f32;
        let inv_freq = (0..cfg.head_dim / 2).map(|i| 1.0 / theta.powf((2 * i) as f32 / cfg.head_dim as f32)).collect();
        Ok(Self {
            layers,
            norm: RmsNorm::load(w, "norm", cfg.hidden_size, cfg.rms_norm_eps)?,
            inv_freq,
            rope_table: std::sync::Mutex::new(None),
            group: cfg.num_attention_heads / cfg.num_key_value_heads,
            hidden: cfg.hidden_size,
        })
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Runs `x` `(batch, t, hidden)` at the positions after those in
    /// `cache`, appending to it; returns the normed last hidden states.
    pub fn forward(&self, x: &Tensor, cache: &mut KvCache) -> candle_core::Result<Tensor> {
        self.forward_with(x, cache, |_, _| Ok(()))
    }

    /// [`forward`](Self::forward), handing each layer's input (index 0 to
    /// `layers - 1`) and the final normed output (index `layers`) to
    /// `inspect`; for parity checks.
    pub fn forward_with(
        &self,
        x: &Tensor,
        cache: &mut KvCache,
        mut inspect: impl FnMut(usize, &Tensor) -> candle_core::Result<()>,
    ) -> candle_core::Result<Tensor> {
        let (_, t, _) = x.dims3()?;
        let offset = cache.len();
        let rope = self.rope(offset, t, x.device(), x.dtype())?;
        // One mask for every layer, its rows repeated for the query heads
        // that share a key/value head.
        let mask = match t {
            1 => None,
            _ => Some(causal_mask(t, offset, x.device(), x.dtype())?.repeat((self.group, 1))?),
        };
        let mut h = x.clone();
        for (i, layer) in self.layers.iter().enumerate() {
            inspect(i, &h)?;
            let a = layer.attention.forward(&layer.input_norm.forward(&h)?, &rope, mask.as_ref(), cache, i)?;
            h = (h + a)?;
            let m = layer.mlp.forward(&layer.post_norm.forward(&h)?)?;
            h = (h + m)?;
        }
        let out = self.norm.forward(&h)?;
        inspect(self.layers.len(), &out)?;
        Ok(out)
    }

    /// cos and sin `(t, head_dim / 2)` for positions `offset..offset + t`,
    /// computed in f32 the way the reference does, rounded to `dtype`.
    fn rope(&self, offset: usize, t: usize, device: &Device, dtype: DType) -> candle_core::Result<(Tensor, Tensor)> {
        let end = offset + t;
        let mut table = self.rope_table.lock().unwrap_or_else(|e| e.into_inner());
        let fits = table
            .as_ref()
            .is_some_and(|r| r.positions >= end && r.cos.dtype() == dtype && r.cos.device().same_device(device));
        if !fits {
            // Room to grow: twice what is needed, at least 256 positions.
            let positions = end.saturating_mul(2).max(256);
            let (cos, sin) = rope_angles(&self.inv_freq, 0, positions);
            let half = self.inv_freq.len();
            *table = Some(RopeTable {
                cos: Tensor::from_vec(cos, (positions, half), device)?.to_dtype(dtype)?,
                sin: Tensor::from_vec(sin, (positions, half), device)?.to_dtype(dtype)?,
                positions,
            });
        }
        let Some(r) = table.as_ref() else { candle_core::bail!("no RoPE table") };
        Ok((r.cos.narrow(0, offset, t)?, r.sin.narrow(0, offset, t)?))
    }
}

/// cos and sin of `p · f` for positions `offset..offset + t` and each
/// frequency `f`, row-major `(t, freqs)`, in f32.
fn rope_angles(inv_freq: &[f32], offset: usize, t: usize) -> (Vec<f32>, Vec<f32>) {
    let mut cos = Vec::with_capacity(t * inv_freq.len());
    let mut sin = Vec::with_capacity(t * inv_freq.len());
    for p in offset..offset + t {
        for f in inv_freq {
            let a = p as f32 * f;
            cos.push(a.cos());
            sin.push(a.sin());
        }
    }
    (cos, sin)
}

/// `(t, offset + t)`: 0 where query `i` may see key `j`, −∞ after it.
fn causal_mask(t: usize, offset: usize, device: &Device, dtype: DType) -> candle_core::Result<Tensor> {
    let total = offset + t;
    let mask: Vec<f32> =
        (0..t).flat_map(|i| (0..total).map(move |j| if j > offset + i { f32::NEG_INFINITY } else { 0.0 })).collect();
    Tensor::from_vec(mask, (t, total), device)?.to_dtype(dtype)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cache_grows_in_place_and_keeps_every_position() {
        let dev = Device::Cpu;
        let mut cache = KvCache::new();
        let mut all_k: Vec<Tensor> = Vec::new();
        // A prompt of 40 positions, then one at a time past two regrowths.
        let mut steps = vec![40];
        steps.extend(std::iter::repeat_n(1, 100));
        for (i, t) in steps.into_iter().enumerate() {
            let k = Tensor::full(i as f32, (1, 2, t, 4), &dev).unwrap();
            let v = Tensor::full(-(i as f32), (1, 2, t, 4), &dev).unwrap();
            all_k.push(k.clone());
            let (ck, cv) = cache.append(0, k, v).unwrap();
            let want = Tensor::cat(&all_k, 2).unwrap();
            assert_eq!(ck.dims(), want.dims());
            let same = (ck - &want).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
            assert_eq!(same, 0.0, "step {i}");
            assert_eq!(cv.dim(2).unwrap(), cache.len());
        }
        assert_eq!(cache.len(), 140);
        assert!(cache.capacity() >= 140 && cache.capacity() <= 140 + 1024);
        // The attention products read the views as they are.
        let q = Tensor::ones((1, 2, 3, 4), DType::F32, &dev).unwrap();
        let (k, v) = cache
            .append(
                0,
                Tensor::zeros((1, 2, 1, 4), DType::F32, &dev).unwrap(),
                Tensor::zeros((1, 2, 1, 4), DType::F32, &dev).unwrap(),
            )
            .unwrap();
        let att = q.matmul(&k.t().unwrap()).unwrap();
        let out = att.matmul(&v).unwrap();
        let dense = q.matmul(&k.contiguous().unwrap().t().unwrap()).unwrap().matmul(&v.contiguous().unwrap()).unwrap();
        let diff = (out - dense).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
        assert_eq!(diff, 0.0);
    }

    #[test]
    fn rope_table_slices_equal_fresh_angles() {
        let inv_freq: Vec<f32> = (0..4).map(|i| 1.0 / 10_000f32.powf((2 * i) as f32 / 8.0)).collect();
        let decoder = Decoder {
            layers: Vec::new(),
            norm: RmsNorm { weight: Tensor::ones(8, DType::F32, &Device::Cpu).unwrap(), eps: 1e-6 },
            inv_freq: inv_freq.clone(),
            rope_table: std::sync::Mutex::new(None),
            group: 1,
            hidden: 8,
        };
        // Within the first table, after it grows, and in another dtype.
        for (offset, t, dtype) in [(0, 5, DType::F32), (300, 1, DType::F32), (1000, 3, DType::F32), (7, 2, DType::BF16)]
        {
            let (cos, sin) = decoder.rope(offset, t, &Device::Cpu, dtype).unwrap();
            assert_eq!((cos.dims2().unwrap(), cos.dtype()), ((t, 4), dtype));
            let (want_cos, want_sin) = rope_angles(&inv_freq, offset, t);
            let want_cos = Tensor::from_vec(want_cos, (t, 4), &Device::Cpu).unwrap().to_dtype(dtype).unwrap();
            let want_sin = Tensor::from_vec(want_sin, (t, 4), &Device::Cpu).unwrap().to_dtype(dtype).unwrap();
            let same = |a: &Tensor, b: &Tensor| {
                let (a, b) = (a.to_dtype(DType::F32).unwrap(), b.to_dtype(DType::F32).unwrap());
                (a - b).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap() == 0.0
            };
            assert!(same(&cos, &want_cos) && same(&sin, &want_sin), "{offset} {t} {dtype:?}");
        }
    }
}

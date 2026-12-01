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

/// Per-layer keys and values of the positions seen so far.
#[derive(Default)]
pub struct KvCache {
    layers: Vec<Option<(Tensor, Tensor)>>,
}

impl KvCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of cached positions.
    pub fn len(&self) -> usize {
        match self.layers.first() {
            Some(Some((k, _))) => k.dim(2).unwrap_or(0),
            _ => 0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn append(&mut self, layer: usize, k: Tensor, v: Tensor) -> candle_core::Result<(Tensor, Tensor)> {
        if self.layers.len() <= layer {
            self.layers.resize(layer + 1, None);
        }
        let kv = match self.layers[layer].take() {
            None => (k, v),
            Some((pk, pv)) => (Tensor::cat(&[&pk, &k], 2)?, Tensor::cat(&[&pv, &v], 2)?),
        };
        self.layers[layer] = Some(kv.clone());
        Ok(kv)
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
        // query heads that share a key head become extra rows.
        let rep = h / kv;
        let q = q.reshape((b, kv, rep * t, hd))?;
        let scale = 1.0 / (hd as f64).sqrt();
        let mut att = (q.matmul(&k.t()?)? * scale)?;
        if let Some(mask) = mask {
            let mask = if rep > 1 { mask.repeat((rep, 1))? } else { mask.clone() };
            att = att.broadcast_add(&mask)?;
        }
        let att = candle_nn::ops::softmax_last_dim(&att)?;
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
    head_dim: usize,
    rope_theta: f64,
    hidden: usize,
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
        Ok(Self {
            layers,
            norm: RmsNorm::load(w, "norm", cfg.hidden_size, cfg.rms_norm_eps)?,
            head_dim: cfg.head_dim,
            rope_theta: cfg.rope_theta,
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
        let mask = if t > 1 { Some(causal_mask(t, offset, x.device(), x.dtype())?) } else { None };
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
    /// computed in f32 the way the reference does.
    fn rope(&self, offset: usize, t: usize, device: &Device, dtype: DType) -> candle_core::Result<(Tensor, Tensor)> {
        let half = self.head_dim / 2;
        let theta = self.rope_theta as f32;
        let inv_freq: Vec<f32> = (0..half).map(|i| 1.0 / theta.powf((2 * i) as f32 / self.head_dim as f32)).collect();
        let mut cos = Vec::with_capacity(t * half);
        let mut sin = Vec::with_capacity(t * half);
        for p in offset..offset + t {
            for f in &inv_freq {
                let a = p as f32 * f;
                cos.push(a.cos());
                sin.push(a.sin());
            }
        }
        let cos = Tensor::from_vec(cos, (t, half), device)?.to_dtype(dtype)?;
        let sin = Tensor::from_vec(sin, (t, half), device)?.to_dtype(dtype)?;
        Ok((cos, sin))
    }
}

/// `(t, offset + t)`: 0 where query `i` may see key `j`, −∞ after it.
fn causal_mask(t: usize, offset: usize, device: &Device, dtype: DType) -> candle_core::Result<Tensor> {
    let total = offset + t;
    let mask: Vec<f32> =
        (0..t).flat_map(|i| (0..total).map(move |j| if j > offset + i { f32::NEG_INFINITY } else { 0.0 })).collect();
    Tensor::from_vec(mask, (t, total), device)?.to_dtype(dtype)
}

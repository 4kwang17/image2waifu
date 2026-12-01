// Ported from Qwen3-TTS (Apache-2.0):
// qwen_tts/core/tokenizer_12hz/modeling_qwen3_tts_tokenizer_v2.py
// (Qwen3TTSTokenizerV2DecoderTransformerModel and its layers: attention,
// MLP, RMSNorm, LayerScale, rotary embedding).
// Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team.

//! The decoder's transformer: eight pre-norm layers with sliding-window
//! causal attention (each frame sees itself and the 71 before it), RoPE, a
//! SwiGLU MLP and layer scales.
//!
//! A [`KvCache`] carries the keys and values of the last `window - 1` frames
//! between calls, so frames can be fed a few at a time.

use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{Linear, VarBuilder};

use super::Result;
use super::config::DecoderConfig;
use super::nn::{linear, linear_no_bias};

#[derive(Debug, Clone)]
struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
}

#[derive(Debug, Clone)]
struct Layer {
    attn: Attention,
    gate: Linear,
    up: Linear,
    down: Linear,
    input_norm: Tensor,
    post_norm: Tensor,
    attn_scale: Tensor,
    mlp_scale: Tensor,
}

/// `Qwen3TTSTokenizerV2DecoderTransformerModel`.
#[derive(Debug, Clone)]
pub(crate) struct Transformer {
    input_proj: Linear,
    output_proj: Linear,
    layers: Vec<Layer>,
    norm: Tensor,
    eps: f32,
    window: usize,
    /// RoPE inverse frequencies, `head_dim / 2` of them.
    inv_freq: Vec<f32>,
}

/// Keys and values of the frames a later frame can still attend to, and how
/// many frames came before.
#[derive(Debug, Clone, Default)]
pub(crate) struct KvCache {
    /// Frames already processed (the next frame's RoPE position).
    pos: usize,
    /// Per layer: `[batch, kv_heads, n, head_dim]` keys and values, `n < window`.
    kv: Vec<Option<(Tensor, Tensor)>>,
}

fn rms_norm(x: &Tensor, w: &Tensor, eps: f32) -> Result<Tensor> {
    Ok(candle_nn::ops::rms_norm(x, w, eps)?)
}

/// `repeat_kv`: shares each key/value head among `n` query heads.
fn repeat_kv(x: Tensor, n: usize) -> Result<Tensor> {
    if n == 1 {
        return Ok(x);
    }
    let (b, h, t, d) = x.dims4()?;
    Ok(x.unsqueeze(2)?.expand((b, h, n, t, d))?.reshape((b, h * n, t, d))?)
}

impl Transformer {
    /// Loads `pre_transformer` (pass `vb` already pointing at it).
    pub(crate) fn load(vb: VarBuilder, cfg: &DecoderConfig) -> Result<Self> {
        let (h, hd) = (cfg.hidden_size, cfg.head_dim());
        let (nh, nkv) = (cfg.num_attention_heads, cfg.num_key_value_heads);
        let proj = |vb: VarBuilder, i: usize, o: usize| {
            if cfg.attention_bias { linear(vb, i, o) } else { linear_no_bias(vb, i, o) }
        };
        let layers = (0..cfg.num_hidden_layers)
            .map(|i| {
                let vb = vb.pp("layers").pp(i);
                let a = vb.pp("self_attn");
                let m = vb.pp("mlp");
                Ok(Layer {
                    attn: Attention {
                        q: proj(a.pp("q_proj"), h, nh * hd)?,
                        k: proj(a.pp("k_proj"), h, nkv * hd)?,
                        v: proj(a.pp("v_proj"), h, nkv * hd)?,
                        o: proj(a.pp("o_proj"), nh * hd, h)?,
                        heads: nh,
                        kv_heads: nkv,
                        head_dim: hd,
                    },
                    gate: linear_no_bias(m.pp("gate_proj"), h, cfg.intermediate_size)?,
                    up: linear_no_bias(m.pp("up_proj"), h, cfg.intermediate_size)?,
                    down: linear_no_bias(m.pp("down_proj"), cfg.intermediate_size, h)?,
                    input_norm: vb.get(h, "input_layernorm.weight")?,
                    post_norm: vb.get(h, "post_attention_layernorm.weight")?,
                    attn_scale: vb.get(h, "self_attn_layer_scale.scale")?,
                    mlp_scale: vb.get(h, "mlp_layer_scale.scale")?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        // The reference's default RoPE: 1 / theta^(2i / d), computed in float32.
        let inv_freq = (0..hd / 2).map(|i| 1.0 / (cfg.rope_theta as f32).powf((2 * i) as f32 / hd as f32)).collect();
        Ok(Self {
            input_proj: linear(vb.pp("input_proj"), cfg.latent_dim, h)?,
            output_proj: linear(vb.pp("output_proj"), h, cfg.latent_dim)?,
            layers,
            norm: vb.get(h, "norm.weight")?,
            eps: cfg.rms_norm_eps as f32,
            window: cfg.sliding_window,
            inv_freq,
        })
    }

    /// RoPE tables for positions `pos..pos + t`: `[t, head_dim / 2]` each.
    ///
    /// The angles are formed in f64 so a long stream keeps its precision; the
    /// reference (which starts every call at 0) forms them in f32.
    fn rope(&self, pos: usize, t: usize, dtype: DType, device: &Device) -> Result<(Tensor, Tensor)> {
        let half = self.inv_freq.len();
        let mut cos = Vec::with_capacity(t * half);
        let mut sin = Vec::with_capacity(t * half);
        for p in pos..pos + t {
            for &f in &self.inv_freq {
                let a = f as f64 * p as f64;
                cos.push(a.cos() as f32);
                sin.push(a.sin() as f32);
            }
        }
        let cos = Tensor::from_vec(cos, (t, half), device)?.to_dtype(dtype)?;
        let sin = Tensor::from_vec(sin, (t, half), device)?.to_dtype(dtype)?;
        Ok((cos, sin))
    }

    /// The additive mask for `t` new frames after `cached` kept ones, or
    /// `None` when every new frame may see every key.
    fn mask(&self, cached: usize, t: usize, dtype: DType, device: &Device) -> Result<Option<Tensor>> {
        let total = cached + t;
        // Query i sits at key index cached + i; it sees keys j with
        // j <= cached + i and cached + i - j < window.
        if t == 1 && total <= self.window {
            return Ok(None);
        }
        let mut m = vec![0f32; t * total];
        for i in 0..t {
            let q = cached + i;
            for j in 0..total {
                if j > q || q - j >= self.window {
                    m[i * total + j] = f32::NEG_INFINITY;
                }
            }
        }
        Ok(Some(Tensor::from_vec(m, (1, 1, t, total), device)?.to_dtype(dtype)?))
    }

    /// `x`: `[batch, time, latent_dim]` to `[batch, time, latent_dim]`.
    pub(crate) fn forward(&self, x: &Tensor, cache: &mut KvCache) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        if cache.kv.len() != self.layers.len() {
            cache.kv = vec![None; self.layers.len()];
        }
        let (cos, sin) = self.rope(cache.pos, t, x.dtype(), x.device())?;
        let cached = cache.kv.first().and_then(|kv| kv.as_ref()).map_or(Ok(0), |(k, _)| k.dim(2))?;
        let mask = self.mask(cached, t, x.dtype(), x.device())?;
        let keep = self.window - 1;

        let mut h = self.input_proj.forward(x)?;
        for (layer, kv) in self.layers.iter().zip(cache.kv.iter_mut()) {
            let a = &layer.attn;
            let n = rms_norm(&h, &layer.input_norm, self.eps)?;
            let split = |y: Tensor, heads: usize| -> Result<Tensor> {
                Ok(y.reshape((b, t, heads, a.head_dim))?.transpose(1, 2)?.contiguous()?)
            };
            let q = split(a.q.forward(&n)?, a.heads)?;
            let k = split(a.k.forward(&n)?, a.kv_heads)?;
            let v = split(a.v.forward(&n)?, a.kv_heads)?;
            let q = candle_nn::rotary_emb::rope(&q, &cos, &sin)?;
            let k = candle_nn::rotary_emb::rope(&k, &cos, &sin)?;
            let (k, v) = match kv.take() {
                Some((pk, pv)) => (Tensor::cat(&[&pk, &k], 2)?, Tensor::cat(&[&pv, &v], 2)?),
                None => (k, v),
            };
            let total = k.dim(2)?;
            let kept = total.min(keep);
            *kv =
                Some((k.narrow(2, total - kept, kept)?.contiguous()?, v.narrow(2, total - kept, kept)?.contiguous()?));
            let rep = a.heads / a.kv_heads;
            let k = repeat_kv(k, rep)?;
            let v = repeat_kv(v, rep)?;
            let scale = 1.0 / (a.head_dim as f64).sqrt();
            let mut scores = (q.matmul(&k.t()?)? * scale)?;
            if let Some(m) = &mask {
                scores = scores.broadcast_add(m)?;
            }
            let probs = candle_nn::ops::softmax_last_dim(&scores)?;
            let o = probs.matmul(&v)?.transpose(1, 2)?.reshape((b, t, a.heads * a.head_dim))?;
            let o = a.o.forward(&o)?;
            h = (h + o.broadcast_mul(&layer.attn_scale)?)?;

            let n = rms_norm(&h, &layer.post_norm, self.eps)?;
            let mlp = layer.down.forward(&(layer.gate.forward(&n)?.silu()? * layer.up.forward(&n)?)?)?;
            h = (h + mlp.broadcast_mul(&layer.mlp_scale)?)?;
        }
        cache.pos += t;
        let h = rms_norm(&h, &self.norm, self.eps)?;
        Ok(self.output_proj.forward(&h)?)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use candle_core::D;

    use super::*;

    fn last(t: &Tensor) -> usize {
        t.dim(D::Minus1).unwrap()
    }

    fn rand(shape: &[usize], seed: u64) -> Tensor {
        let n: usize = shape.iter().product();
        let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(7);
        let v: Vec<f32> = (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect();
        Tensor::from_vec(v, shape, &Device::Cpu).unwrap()
    }

    fn tiny() -> (Transformer, DecoderConfig) {
        let cfg = DecoderConfig {
            latent_dim: 6,
            hidden_size: 8,
            intermediate_size: 12,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: Some(4),
            sliding_window: 5,
            ..DecoderConfig::default()
        };
        let mut map = HashMap::new();
        let mut seed = 1;
        let mut put = |name: String, shape: &[usize]| {
            seed += 1;
            map.insert(name, rand(shape, seed));
        };
        put("input_proj.weight".into(), &[8, 6]);
        put("input_proj.bias".into(), &[8]);
        put("output_proj.weight".into(), &[6, 8]);
        put("output_proj.bias".into(), &[6]);
        put("norm.weight".into(), &[8]);
        for l in 0..2 {
            let p = format!("layers.{l}.");
            put(format!("{p}self_attn.q_proj.weight"), &[16, 8]);
            put(format!("{p}self_attn.k_proj.weight"), &[8, 8]);
            put(format!("{p}self_attn.v_proj.weight"), &[8, 8]);
            put(format!("{p}self_attn.o_proj.weight"), &[8, 16]);
            put(format!("{p}mlp.gate_proj.weight"), &[12, 8]);
            put(format!("{p}mlp.up_proj.weight"), &[12, 8]);
            put(format!("{p}mlp.down_proj.weight"), &[8, 12]);
            for n in ["input_layernorm", "post_attention_layernorm", "self_attn_layer_scale", "mlp_layer_scale"] {
                let w = if n.ends_with("scale") { "scale" } else { "weight" };
                put(format!("{p}{n}.{w}"), &[8]);
            }
        }
        let vb = VarBuilder::from_tensors(map, DType::F32, &Device::Cpu);
        (Transformer::load(vb, &cfg).unwrap(), cfg)
    }

    #[test]
    fn mask_is_causal_and_windowed() {
        let (tr, _) = tiny();
        // Two cached keys, three new queries, window 5.
        let m = tr.mask(2, 3, DType::F32, &Device::Cpu).unwrap().unwrap();
        assert_eq!(last(&m), 5);
        let m = m.squeeze(0).unwrap().squeeze(0).unwrap().to_vec2::<f32>().unwrap();
        let seen: Vec<Vec<bool>> = m.iter().map(|r| r.iter().map(|v| v.is_finite()).collect()).collect();
        assert_eq!(seen[0], [true, true, true, false, false]);
        assert_eq!(seen[2], [true, true, true, true, true]);
        let m = tr.mask(0, 7, DType::F32, &Device::Cpu).unwrap().unwrap().squeeze(0).unwrap().squeeze(0).unwrap();
        let row6: Vec<bool> = m.to_vec2::<f32>().unwrap()[6].iter().map(|v| v.is_finite()).collect();
        assert_eq!(row6, [false, false, true, true, true, true, true]);
        assert!(tr.mask(3, 1, DType::F32, &Device::Cpu).unwrap().is_none());
    }

    #[test]
    fn feeding_in_pieces_matches_feeding_whole() {
        let (tr, _) = tiny();
        let x = rand(&[1, 13, 6], 99);
        let whole = tr.forward(&x, &mut KvCache::default()).unwrap();
        let mut cache = KvCache::default();
        let mut parts = Vec::new();
        let mut at = 0;
        for len in [1, 1, 4, 2, 5] {
            parts.push(tr.forward(&x.narrow(1, at, len).unwrap(), &mut cache).unwrap());
            at += len;
        }
        let pieces = Tensor::cat(&parts, 1).unwrap();
        let d = (whole - pieces).unwrap().abs().unwrap().flatten_all().unwrap().max(0).unwrap();
        assert!(d.to_scalar::<f32>().unwrap() < 1e-5);
    }
}

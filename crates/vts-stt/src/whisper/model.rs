//! The Whisper encoder and decoder on candle (`docs/design/stt.md`,
//! "Model").
//!
//! Ported from transformers (Apache-2.0,
//! <https://github.com/huggingface/transformers>):
//! `src/transformers/models/whisper/modeling_whisper.py` (`WhisperAttention`,
//! `WhisperEncoderLayer`, `WhisperDecoderLayer`, `WhisperEncoder`,
//! `WhisperDecoder`, the output projection tied to the token embedding).
//! Weight names are the transformers checkpoint's (`model.encoder.*`,
//! `model.decoder.*`).
//!
//! The decoder keeps a key/value cache of its own positions, and the
//! encoder's keys and values for every cross-attention layer are computed
//! once per utterance ([`CrossCache`]), so each step costs one position.

use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{Conv1d, Conv1dConfig, Embedding, LayerNorm};

use super::config::Config;
use super::linear::Linear;
use super::weights::Weights;
use crate::Error;

const LN_EPS: f64 = 1e-5;

fn layer_norm(w: &Weights, name: &str, dim: usize) -> Result<LayerNorm, Error> {
    let w = w.pp(name);
    Ok(LayerNorm::new(w.get("weight", dim)?, w.get("bias", dim)?, LN_EPS))
}

fn linear(w: &Weights, name: &str, in_dim: usize, out_dim: usize, bias: bool) -> Result<Linear, Error> {
    let w = w.pp(name);
    let weight = w.get("weight", (out_dim, in_dim))?;
    let bias = if bias { Some(w.get("bias", out_dim)?) } else { None };
    Ok(Linear::new(weight, bias))
}

/// Multi-head attention (`WhisperAttention`: the key projection has no
/// bias).
#[derive(Debug, Clone)]
struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    heads: usize,
    head_dim: usize,
}

impl Attention {
    fn load(w: &Weights, d: usize, heads: usize) -> Result<Self, Error> {
        Ok(Self {
            q: linear(w, "q_proj", d, d, true)?,
            k: linear(w, "k_proj", d, d, false)?,
            v: linear(w, "v_proj", d, d, true)?,
            out: linear(w, "out_proj", d, d, true)?,
            heads,
            head_dim: d / heads,
        })
    }

    /// `[b, t, d]` to `[b, heads, t, head_dim]`.
    fn split(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        x.reshape((b, t, self.heads, self.head_dim))?.transpose(1, 2)?.contiguous()
    }

    /// Keys and values of `x`, split into heads.
    fn keys_values(&self, x: &Tensor) -> candle_core::Result<(Tensor, Tensor)> {
        Ok((self.split(&self.k.forward(x)?)?, self.split(&self.v.forward(x)?)?))
    }

    /// Attention of `x`'s queries over `k`, `v` (`[b, heads, s, head_dim]`),
    /// with an additive `mask` broadcast over `[t, s]`.
    fn attend(&self, x: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>) -> candle_core::Result<Tensor> {
        let (b, t, d) = x.dims3()?;
        let scale = (self.head_dim as f64).powf(-0.5);
        let q = (self.split(&self.q.forward(x)?)? * scale)?;
        let mut scores = q.matmul(&k.t()?)?;
        if let Some(mask) = mask {
            scores = scores.broadcast_add(mask)?;
        }
        // The softmax in f32 whatever the working precision.
        let probs = if scores.dtype() == DType::F32 {
            candle_nn::ops::softmax_last_dim(&scores)?
        } else {
            candle_nn::ops::softmax_last_dim(&scores.to_dtype(DType::F32)?)?.to_dtype(scores.dtype())?
        };
        let y = probs.matmul(v)?.transpose(1, 2)?.reshape((b, t, d))?;
        self.out.forward(&y)
    }
}

#[derive(Debug, Clone)]
struct Mlp {
    fc1: Linear,
    fc2: Linear,
}

impl Mlp {
    fn load(w: &Weights, d: usize, ffn: usize) -> Result<Self, Error> {
        Ok(Self { fc1: linear(w, "fc1", d, ffn, true)?, fc2: linear(w, "fc2", ffn, d, true)? })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        self.fc2.forward(&self.fc1.forward(x)?.gelu_erf()?)
    }
}

#[derive(Debug, Clone)]
struct EncoderLayer {
    attn_norm: LayerNorm,
    attn: Attention,
    mlp_norm: LayerNorm,
    mlp: Mlp,
}

impl EncoderLayer {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let h = self.attn_norm.forward(x)?;
        let (k, v) = self.attn.keys_values(&h)?;
        let x = (x + self.attn.attend(&h, &k, &v, None)?)?;
        let h = self.mlp.forward(&self.mlp_norm.forward(&x)?)?;
        x + h
    }
}

/// The audio encoder: two convolutions (the second halves the frame rate to
/// 50 per second), positions, transformer layers.
#[derive(Debug, Clone)]
pub struct Encoder {
    conv1: Conv1d,
    conv2: Conv1d,
    positions: Tensor,
    layers: Vec<EncoderLayer>,
    norm: LayerNorm,
}

impl Encoder {
    fn load(w: &Weights, c: &Config) -> Result<Self, Error> {
        let d = c.d_model;
        let conv = |name: &str, in_dim: usize, stride: usize| -> Result<Conv1d, Error> {
            let cw = w.pp(name);
            let cfg = Conv1dConfig { padding: 1, stride, dilation: 1, groups: 1, cudnn_fwd_algo: None };
            Ok(Conv1d::new(cw.get("weight", (d, in_dim, 3))?, Some(cw.get("bias", d)?), cfg))
        };
        let layers = (0..c.encoder_layers)
            .map(|i| {
                let lw = w.pp(format!("layers.{i}"));
                Ok(EncoderLayer {
                    attn_norm: layer_norm(&lw, "self_attn_layer_norm", d)?,
                    attn: Attention::load(&lw.pp("self_attn"), d, c.encoder_attention_heads)?,
                    mlp_norm: layer_norm(&lw, "final_layer_norm", d)?,
                    mlp: Mlp::load(&lw, d, c.encoder_ffn_dim)?,
                })
            })
            .collect::<Result<_, Error>>()?;
        Ok(Self {
            conv1: conv("conv1", c.num_mel_bins, 1)?,
            conv2: conv("conv2", d, 2)?,
            positions: w.get("embed_positions.weight", (c.max_source_positions, d))?,
            layers,
            norm: layer_norm(w, "layer_norm", d)?,
        })
    }

    /// `mel` `[1, n_mels, frames]` (an even number of frames, at most 3000)
    /// to `[1, frames / 2, d_model]`.
    pub fn forward(&self, mel: &Tensor) -> candle_core::Result<Tensor> {
        let x = self.conv1.forward(mel)?.gelu_erf()?;
        let x = self.conv2.forward(&x)?.gelu_erf()?;
        let x = x.transpose(1, 2)?;
        let t = x.dim(1)?;
        let mut x = x.broadcast_add(&self.positions.narrow(0, 0, t)?)?;
        for layer in &self.layers {
            x = layer.forward(&x)?;
        }
        self.norm.forward(&x)
    }
}

#[derive(Debug, Clone)]
struct DecoderLayer {
    self_norm: LayerNorm,
    self_attn: Attention,
    cross_norm: LayerNorm,
    cross_attn: Attention,
    mlp_norm: LayerNorm,
    mlp: Mlp,
}

/// The encoder's keys and values for each decoder layer's cross-attention.
#[derive(Debug, Clone)]
pub struct CrossCache {
    kv: Vec<(Tensor, Tensor)>,
}

/// The decoder's own keys and values so far, per layer.
#[derive(Debug, Clone, Default)]
pub struct SelfCache {
    kv: Vec<Option<(Tensor, Tensor)>>,
    len: usize,
}

impl SelfCache {
    /// Positions already decoded.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// The text decoder.
#[derive(Debug, Clone)]
pub struct Decoder {
    tokens: Embedding,
    /// The output projection: the token embedding, transposed.
    head: Linear,
    positions: Tensor,
    layers: Vec<DecoderLayer>,
    norm: LayerNorm,
    max_positions: usize,
}

impl Decoder {
    fn load(w: &Weights, c: &Config) -> Result<Self, Error> {
        let d = c.d_model;
        let table = w.get("embed_tokens.weight", (c.vocab_size, d))?;
        let layers = (0..c.decoder_layers)
            .map(|i| {
                let lw = w.pp(format!("layers.{i}"));
                Ok(DecoderLayer {
                    self_norm: layer_norm(&lw, "self_attn_layer_norm", d)?,
                    self_attn: Attention::load(&lw.pp("self_attn"), d, c.decoder_attention_heads)?,
                    cross_norm: layer_norm(&lw, "encoder_attn_layer_norm", d)?,
                    cross_attn: Attention::load(&lw.pp("encoder_attn"), d, c.decoder_attention_heads)?,
                    mlp_norm: layer_norm(&lw, "final_layer_norm", d)?,
                    mlp: Mlp::load(&lw, d, c.decoder_ffn_dim)?,
                })
            })
            .collect::<Result<_, Error>>()?;
        Ok(Self {
            tokens: Embedding::new(table.clone(), d),
            head: Linear::new(table, None),
            positions: w.get("embed_positions.weight", (c.max_target_positions, d))?,
            layers,
            norm: layer_norm(w, "layer_norm", d)?,
            max_positions: c.max_target_positions,
        })
    }

    /// Positions the decoder holds (prompt and text together).
    pub fn max_positions(&self) -> usize {
        self.max_positions
    }

    /// The cross-attention keys and values of an encoder output.
    pub fn cross_cache(&self, audio: &Tensor) -> candle_core::Result<CrossCache> {
        let kv = self.layers.iter().map(|l| l.cross_attn.keys_values(audio)).collect::<candle_core::Result<_>>()?;
        Ok(CrossCache { kv })
    }

    /// Feeds `tokens` after the positions in `cache` and returns the logits
    /// (f32, `[n, vocab]`) at the positions `logits_at` names (indices into
    /// `tokens`).
    pub fn forward(
        &self,
        tokens: &[u32],
        cross: &CrossCache,
        cache: &mut SelfCache,
        logits_at: &[usize],
    ) -> candle_core::Result<Tensor> {
        let n = tokens.len();
        let start = cache.len;
        if start + n > self.max_positions {
            candle_core::bail!("the decoder holds {} positions, asked for {}", self.max_positions, start + n);
        }
        let device = self.positions.device();
        let ids = Tensor::new(tokens, device)?.unsqueeze(0)?;
        let mut x = self.tokens.forward(&ids)?.broadcast_add(&self.positions.narrow(0, start, n)?)?;
        let mask = if n > 1 { Some(causal_mask(n, start, x.dtype(), device)?) } else { None };
        if cache.kv.len() != self.layers.len() {
            cache.kv = vec![None; self.layers.len()];
        }
        for ((layer, slot), (ck, cv)) in self.layers.iter().zip(cache.kv.iter_mut()).zip(&cross.kv) {
            let h = layer.self_norm.forward(&x)?;
            let (k, v) = layer.self_attn.keys_values(&h)?;
            let (k, v) = match slot.take() {
                Some((pk, pv)) => (Tensor::cat(&[&pk, &k], 2)?, Tensor::cat(&[&pv, &v], 2)?),
                None => (k, v),
            };
            x = (x + layer.self_attn.attend(&h, &k, &v, mask.as_ref())?)?;
            *slot = Some((k, v));
            let h = layer.cross_norm.forward(&x)?;
            x = (x + layer.cross_attn.attend(&h, ck, cv, None)?)?;
            let h = layer.mlp.forward(&layer.mlp_norm.forward(&x)?)?;
            x = (x + h)?;
        }
        cache.len = start + n;
        let x = self.norm.forward(&x)?.squeeze(0)?;
        let idx = Tensor::new(logits_at.iter().map(|&i| i as u32).collect::<Vec<_>>().as_slice(), device)?;
        let picked = x.index_select(&idx, 0)?;
        self.head.forward(&picked)?.to_dtype(DType::F32)
    }
}

/// `[n, start + n]`: position `i` of the new tokens sees the cache and the
/// new tokens up to itself.
fn causal_mask(n: usize, start: usize, dtype: DType, device: &Device) -> candle_core::Result<Tensor> {
    let total = start + n;
    let mask: Vec<f32> =
        (0..n).flat_map(|i| (0..total).map(move |j| if j > start + i { f32::NEG_INFINITY } else { 0.0 })).collect();
    Tensor::from_vec(mask, (n, total), device)?.to_dtype(dtype)
}

/// The whole model.
#[derive(Debug, Clone)]
pub struct Whisper {
    pub encoder: Encoder,
    pub decoder: Decoder,
    pub config: Config,
}

impl Whisper {
    pub fn load(w: &Weights, config: &Config) -> Result<Self, Error> {
        let model = w.pp("model");
        Ok(Self {
            encoder: Encoder::load(&model.pp("encoder"), config)?,
            decoder: Decoder::load(&model.pp("decoder"), config)?,
            config: config.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mask_hides_later_tokens_only() {
        let m = causal_mask(3, 2, DType::F32, &Device::Cpu).unwrap().to_vec2::<f32>().unwrap();
        assert_eq!(m[0][..3], [0.0, 0.0, 0.0]);
        assert!(m[0][3].is_infinite() && m[0][4].is_infinite());
        assert_eq!(m[2], [0.0; 5]);
    }
}

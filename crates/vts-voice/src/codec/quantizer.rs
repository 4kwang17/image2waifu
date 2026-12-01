// Ported from Qwen3-TTS (Apache-2.0):
// qwen_tts/core/tokenizer_12hz/modeling_qwen3_tts_tokenizer_v2.py
// (EuclideanCodebook, VectorQuantization, ResidualVectorQuantization,
// ResidualVectorQuantizer, SplitResidualVectorQuantizer: the decode paths).
// Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team.

//! Dequantisation: codes back to the continuous vectors they stand for.
//!
//! The split residual vector quantiser has two groups: the first codebook
//! (semantic) and the other fifteen (acoustic). Each code picks a row of its
//! codebook; a group's rows are summed, projected by the group's own 1x1
//! convolution, and the two groups are added.

use candle_core::{DType, Tensor};
use candle_nn::VarBuilder;

use super::Result;

/// Semantic codebooks; the reference hard-codes one.
pub(crate) const SEMANTIC_QUANTIZERS: usize = 1;

/// One group of residual codebooks (`ResidualVectorQuantizer`).
#[derive(Debug, Clone)]
struct Group {
    /// All codebooks stacked: `[quantizers * codebook_size, dim]`.
    table: Tensor,
    /// The group's `output_proj` 1x1 convolution as `[dim, out]`.
    proj_t: Tensor,
    /// Where each codebook starts in `table`: `[1, quantizers, 1]` (u32),
    /// made once rather than on every pass.
    offsets: Tensor,
    quantizers: usize,
}

impl Group {
    fn load(vb: VarBuilder, quantizers: usize, codebook_size: usize, dim: usize, out: usize) -> Result<Self> {
        let tables = (0..quantizers)
            .map(|i| {
                let cb = vb.pp("vq.layers").pp(i).pp("_codebook");
                let usage = cb.get(codebook_size, "cluster_usage")?;
                let sum = cb.get((codebook_size, dim), "embedding_sum")?;
                // EuclideanCodebook.decode: embedding_sum / cluster_usage.clamp(min=1e-5).
                Ok(sum.broadcast_div(&usage.maximum(1e-5)?.unsqueeze(1)?)?)
            })
            .collect::<Result<Vec<_>>>()?;
        let table = Tensor::cat(&tables, 0)?;
        let proj_t = vb.get((out, dim, 1), "output_proj.weight")?.squeeze(2)?.t()?.contiguous()?;
        let offsets: Vec<u32> = (0..quantizers).map(|i| (i * codebook_size) as u32).collect();
        let offsets = Tensor::from_vec(offsets, (1, quantizers, 1), vb.device())?;
        Ok(Self { table, proj_t, offsets, quantizers })
    }

    /// `codes`: `[batch, quantizers, time]` (u32) to `[batch, time, out]`.
    fn decode(&self, codes: &Tensor) -> Result<Tensor> {
        let (b, q, t) = codes.dims3()?;
        debug_assert_eq!(q, self.quantizers);
        let idx = codes.broadcast_add(&self.offsets)?.flatten_all()?;
        let rows = self.table.index_select(&idx, 0)?;
        let dim = rows.dim(1)?;
        let summed = rows.reshape((b, q, t, dim))?.sum(1)?;
        Ok(summed.broadcast_matmul(&self.proj_t)?)
    }
}

/// `SplitResidualVectorQuantizer.decode`.
#[derive(Debug, Clone)]
pub(crate) struct Dequantizer {
    first: Group,
    rest: Group,
}

impl Dequantizer {
    /// Loads `rvq_first` and `rvq_rest` under `vb` (the decoder's `quantizer`).
    pub(crate) fn load(vb: VarBuilder, quantizers: usize, codebook_size: usize, codebook_dim: usize) -> Result<Self> {
        let dim = codebook_dim / 2;
        Ok(Self {
            first: Group::load(vb.pp("rvq_first"), SEMANTIC_QUANTIZERS, codebook_size, dim, codebook_dim)?,
            rest: Group::load(vb.pp("rvq_rest"), quantizers - SEMANTIC_QUANTIZERS, codebook_size, dim, codebook_dim)?,
        })
    }

    /// `codes`: `[batch, quantizers, time]` (u32, each below the codebook
    /// size) to `[batch, codebook_dim, time]`.
    pub(crate) fn decode(&self, codes: &Tensor) -> Result<Tensor> {
        let codes = codes.to_dtype(DType::U32)?;
        let q = codes.dim(1)?;
        let first = self.first.decode(&codes.narrow(1, 0, SEMANTIC_QUANTIZERS)?)?;
        let rest = self.rest.decode(&codes.narrow(1, SEMANTIC_QUANTIZERS, q - SEMANTIC_QUANTIZERS)?.contiguous()?)?;
        Ok((first + rest)?.transpose(1, 2)?.contiguous()?)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use candle_core::Device;

    use super::*;

    #[test]
    fn sums_rows_per_group_then_projects() {
        let dev = Device::Cpu;
        let (size, dim, out) = (3usize, 2usize, 4usize);
        let mut map = HashMap::new();
        for (g, n) in [("rvq_first", 1usize), ("rvq_rest", 2)] {
            for i in 0..n {
                let p = format!("{g}.vq.layers.{i}._codebook.");
                // Row r of codebook i in group g: (10 * i + r, 1), with usage 2 (so halved).
                let rows: Vec<f32> = (0..size).flat_map(|r| [(10 * i + r) as f32 * 2.0, 2.0]).collect();
                map.insert(format!("{p}embedding_sum"), Tensor::from_vec(rows, (size, dim), &dev).unwrap());
                map.insert(format!("{p}cluster_usage"), Tensor::full(2f32, size, &dev).unwrap());
            }
            // Projection: out[o] = (o + 1) * x[0] + x[1] for the first group, doubled for the rest.
            let scale = if g == "rvq_first" { 1.0 } else { 2.0 };
            let w: Vec<f32> = (0..out).flat_map(|o| [(o + 1) as f32 * scale, scale]).collect();
            map.insert(format!("{g}.output_proj.weight"), Tensor::from_vec(w, (out, dim, 1), &dev).unwrap());
        }
        let vb = VarBuilder::from_tensors(map, DType::F32, &dev);
        let dq = Dequantizer::load(vb, 3, size, 2 * dim).unwrap();
        // codebook_dim = 2 * dim = 4 = out.
        let codes = Tensor::new(&[[[2u32], [1], [0]]], &dev).unwrap(); // [1, 3, 1]
        let y = dq.decode(&codes).unwrap().to_vec3::<f32>().unwrap();
        // First: row 2 -> (2, 1). Rest: row 1 of book 0 + row 0 of book 1 -> (1 + 10, 2).
        for (o, v) in y[0].iter().enumerate() {
            let want = ((o + 1) as f32 * 2.0 + 1.0) + 2.0 * ((o + 1) as f32 * 11.0 + 2.0);
            assert!((v[0] - want).abs() < 1e-5, "{o}: {} vs {want}", v[0]);
        }
    }
}

//! A linear layer with a fast path for decoding one token at a time on the
//! CPU.
//!
//! Each decoding step multiplies one row by every weight matrix of the
//! decoder and by the vocabulary (51 865 rows). candle's general matrix
//! product packs the whole matrix even for one row; reading each weight row
//! once and taking its dot products with the few input rows runs near the
//! memory bandwidth instead. Longer inputs (the encoder, the prompt) and
//! other devices go through candle's matmul.

use candle_core::{CpuStorage, DType, Storage, Tensor};
use rayon::prelude::*;

/// Inputs with at most this many rows take the row-by-row path.
pub const GEMV_MAX_ROWS: usize = 4;

/// `y = x Wᵀ + b` with `W` of shape `(out, in)`.
#[derive(Debug, Clone)]
pub struct Linear {
    weight: Tensor,
    bias: Option<Tensor>,
}

impl Linear {
    pub fn new(weight: Tensor, bias: Option<Tensor>) -> Self {
        Self { weight, bias }
    }

    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    pub fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let y = match self.gemv(x)? {
            Some(y) => y,
            None => {
                let w = match *x.dims() {
                    [b1, b2, _, _] => self.weight.broadcast_left((b1, b2))?.t()?,
                    [b, _, _] => self.weight.broadcast_left(b)?.t()?,
                    _ => self.weight.t()?,
                };
                x.matmul(&w)?
            }
        };
        match &self.bias {
            Some(b) => y.broadcast_add(b),
            None => Ok(y),
        }
    }

    /// The row-by-row product, or `None` when it does not apply.
    fn gemv(&self, x: &Tensor) -> candle_core::Result<Option<Tensor>> {
        if !x.device().is_cpu() || x.dtype() != DType::F32 || self.weight.dtype() != DType::F32 {
            return Ok(None);
        }
        let (out_dim, in_dim) = self.weight.dims2()?;
        let dims = x.dims();
        if dims.last() != Some(&in_dim) {
            return Ok(None);
        }
        let m = x.elem_count() / in_dim;
        if m == 0 || m > GEMV_MAX_ROWS {
            return Ok(None);
        }
        let xs: Vec<f32> = x.flatten_all()?.to_vec1()?;
        let (storage, layout) = self.weight.storage_and_layout();
        let Some((start, end)) = layout.contiguous_offsets() else { return Ok(None) };
        let Storage::Cpu(CpuStorage::F32(w)) = &*storage else { return Ok(None) };
        let w = &w[start..end];
        // [out][m], filled in parallel over blocks of output rows.
        let mut by_row = vec![0f32; out_dim * m];
        by_row.par_chunks_mut(64 * m).enumerate().for_each(|(block, chunk)| {
            for (r, outs) in chunk.chunks_mut(m).enumerate() {
                let row = &w[(block * 64 + r) * in_dim..][..in_dim];
                for (i, o) in outs.iter_mut().enumerate() {
                    *o = dot(row, &xs[i * in_dim..][..in_dim]);
                }
            }
        });
        let mut y = vec![0f32; m * out_dim];
        for (r, outs) in by_row.chunks(m).enumerate() {
            for (i, &v) in outs.iter().enumerate() {
                y[i * out_dim + r] = v;
            }
        }
        drop(storage);
        let mut shape = dims.to_vec();
        *shape.last_mut().expect("at least one dimension") = out_dim;
        Ok(Some(Tensor::from_vec(y, shape, x.device())?))
    }
}

/// A dot product in eight lanes, so it vectorises.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b.as_chunks::<8>();
    for (x, y) in ca.iter().zip(cb) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    let mut sum = acc.iter().sum::<f32>();
    for (x, y) in ra.iter().zip(rb) {
        sum += x * y;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn the_row_path_matches_matmul() {
        let dev = Device::Cpu;
        let w = Tensor::randn(0f32, 1.0, (130, 77), &dev).unwrap();
        let b = Tensor::randn(0f32, 1.0, 130, &dev).unwrap();
        let lin = Linear::new(w.clone(), Some(b.clone()));
        for rows in [1, 3, 9] {
            let x = Tensor::randn(0f32, 1.0, (1, rows, 77), &dev).unwrap();
            let fast = lin.forward(&x).unwrap();
            let slow = x.matmul(&w.t().unwrap().broadcast_left(1).unwrap()).unwrap().broadcast_add(&b).unwrap();
            assert_eq!(fast.dims(), &[1, rows, 130]);
            let diff = (fast - slow).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
            assert!(diff < 1e-4, "{rows} rows: {diff}");
        }
    }
}

//! A linear layer tuned for generating one token at a time on the CPU.
//!
//! Generation feeds the talker and the code predictor one position per step,
//! so almost every product is a matrix times a single vector, and reading the
//! weights from memory is what bounds a step. Two things follow:
//!
//! - candle's general matrix product packs the whole weight matrix even for
//!   one input row, which runs at about a third of the memory bandwidth;
//!   [`Linear::forward`] instead reads each weight row once and takes its dot
//!   products with the (at most [`GEMV_MAX_ROWS`]) input rows.
//! - The checkpoints are bf16. Kept in bf16 and widened to f32 inside the
//!   dot product, the weights take half the memory and half the bandwidth,
//!   and every product is still the f32 product of the exact checkpoint
//!   values the reference multiplies (it widens them once, at load time).
//!
//! Longer inputs (the prompt), other devices and other precisions go
//! through candle's matmul.

use candle_core::{CpuStorage, DType, Module, Storage, Tensor};
use rayon::prelude::*;

/// Inputs with at most this many rows take the row-by-row path when the
/// weights are f32 (beyond it candle's blocked matmul is faster).
pub const GEMV_MAX_ROWS: usize = 8;

/// Inputs with at most this many rows take the row-by-row path when the
/// weights are bf16 (widening each row once for all of them); longer ones
/// (prompts) widen the matrix into a temporary and use candle's matmul,
/// whose blocked, FMA kernels win once there are enough rows to share.
pub const BF16_MAX_ROWS: usize = 16;

/// `y = x Wᵀ + b` with `W` of shape `(out, in)`. `W` may be bf16 while `x`
/// is f32 (on the CPU).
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

    pub fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }

    /// The matrix-vector path, or `None` when it does not apply.
    fn gemv(&self, x: &Tensor) -> candle_core::Result<Option<Tensor>> {
        if !x.device().is_cpu() || x.dtype() != DType::F32 {
            return Ok(None);
        }
        let (out_dim, in_dim) = self.weight.dims2()?;
        let dims = x.dims();
        if dims.last() != Some(&in_dim) {
            return Ok(None);
        }
        let m = x.elem_count() / in_dim;
        let limit = match self.weight.dtype() {
            DType::F32 => GEMV_MAX_ROWS,
            DType::BF16 => BF16_MAX_ROWS,
            _ => return Ok(None),
        };
        if m == 0 || m > limit {
            return Ok(None);
        }
        let xs: Vec<f32> = x.flatten_all()?.to_vec1()?;
        let (storage, layout) = self.weight.storage_and_layout();
        let Some((start, end)) = layout.contiguous_offsets() else { return Ok(None) };
        let per_row = match &*storage {
            Storage::Cpu(CpuStorage::F32(w)) => products(&w[start..end], &xs, out_dim, in_dim, m, |v| v),
            Storage::Cpu(CpuStorage::BF16(w)) => {
                products(&w[start..end], &xs, out_dim, in_dim, m, |v| f32::from_bits(u32::from(v.to_bits()) << 16))
            }
            _ => return Ok(None),
        };
        drop(storage);
        let bias: Option<Vec<f32>> = match &self.bias {
            Some(b) => Some(b.to_dtype(DType::F32)?.to_vec1()?),
            None => None,
        };
        let y = if m == 1 {
            // One input row (every generation step): the products are
            // already in output order.
            let mut y = per_row;
            if let Some(bias) = &bias {
                y.iter_mut().zip(bias).for_each(|(v, b)| *v += b);
            }
            y
        } else {
            let mut y = vec![0f32; m * out_dim];
            for r in 0..out_dim {
                let b = bias.as_ref().map_or(0.0, |b| b[r]);
                for i in 0..m {
                    y[i * out_dim + r] = per_row[r * m + i] + b;
                }
            }
            y
        };
        let mut shape = dims.to_vec();
        if let Some(last) = shape.last_mut() {
            *last = out_dim;
        }
        Ok(Some(Tensor::from_vec(y, shape, x.device())?))
    }
}

/// `out[r * m + i]` = weight row `r` · input row `i`, rows split over threads.
fn products<W: Copy + Sync>(
    w: &[W],
    xs: &[f32],
    out_dim: usize,
    in_dim: usize,
    m: usize,
    widen: impl Fn(W) -> f32 + Sync,
) -> Vec<f32> {
    const CHUNK: usize = 16;
    let mut out = vec![0f32; out_dim * m];
    out.par_chunks_mut(CHUNK * m).enumerate().for_each(|(c, out)| {
        let mut wide = if m > 1 { vec![0f32; in_dim] } else { Vec::new() };
        for (k, o) in out.chunks_mut(m).enumerate() {
            let r = c * CHUNK + k;
            let row = &w[r * in_dim..(r + 1) * in_dim];
            if m == 1 {
                // One pass over the row straight from memory.
                o[0] = dot(row, xs, &widen);
                continue;
            }
            // Widen the row once (it stays in L1) and reuse it for every
            // input row, four at a time.
            for (d, v) in wide.iter_mut().zip(row) {
                *d = widen(*v);
            }
            let mut i = 0;
            while i + 4 <= m {
                o[i..i + 4].copy_from_slice(&dot4(&wide, &xs[i * in_dim..(i + 4) * in_dim]));
                i += 4;
            }
            for (j, v) in o.iter_mut().enumerate().skip(i) {
                *v = dot(&wide, &xs[j * in_dim..(j + 1) * in_dim], &|v| v);
            }
        }
    });
    out
}

/// A dot product in sixteen lanes (which the compiler vectorises), with `a`
/// widened to f32 element by element.
#[inline(always)]
fn dot<W: Copy>(a: &[W], b: &[f32], widen: &impl Fn(W) -> f32) -> f32 {
    let mut acc = [0f32; 16];
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    for (x, y) in ca.iter().zip(cb) {
        for k in 0..16 {
            acc[k] += widen(x[k]) * y[k];
        }
    }
    let mut sum: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        sum += widen(*x) * y;
    }
    sum
}

/// `a` · each of the four consecutive rows of `x` (each `a.len()` long).
#[inline(always)]
fn dot4(a: &[f32], x: &[f32]) -> [f32; 4] {
    let n = a.len();
    let (x0, rest) = x.split_at(n);
    let (x1, rest) = rest.split_at(n);
    let (x2, x3) = rest.split_at(n);
    let (mut s0, mut s1, mut s2, mut s3) = ([0f32; 8], [0f32; 8], [0f32; 8], [0f32; 8]);
    let blocks = a
        .as_chunks::<8>()
        .0
        .iter()
        .zip(x0.as_chunks::<8>().0)
        .zip(x1.as_chunks::<8>().0)
        .zip(x2.as_chunks::<8>().0)
        .zip(x3.as_chunks::<8>().0);
    for ((((a, b0), b1), b2), b3) in blocks {
        for k in 0..8 {
            s0[k] += a[k] * b0[k];
            s1[k] += a[k] * b1[k];
            s2[k] += a[k] * b2[k];
            s3[k] += a[k] * b3[k];
        }
    }
    let tail = n - n % 8;
    let finish = |s: [f32; 8], xr: &[f32]| s.iter().sum::<f32>() + (tail..n).map(|t| a[t] * xr[t]).sum::<f32>();
    [finish(s0, x0), finish(s1, x1), finish(s2, x2), finish(s3, x3)]
}

/// A bf16 CPU tensor widened to f32 on all threads (candle's own
/// conversion is a single loop), or `None` if it is not one.
fn widen_bf16(w: &Tensor, to: DType) -> candle_core::Result<Option<Tensor>> {
    if to != DType::F32 || !w.device().is_cpu() {
        return Ok(None);
    }
    let (storage, layout) = w.storage_and_layout();
    let (Storage::Cpu(CpuStorage::BF16(v)), Some((start, end))) = (&*storage, layout.contiguous_offsets()) else {
        return Ok(None);
    };
    let src = &v[start..end];
    let mut out = vec![0f32; src.len()];
    out.par_chunks_mut(1 << 16).zip(src.par_chunks(1 << 16)).for_each(|(o, s)| {
        for (d, v) in o.iter_mut().zip(s) {
            *d = f32::from_bits(u32::from(v.to_bits()) << 16);
        }
    });
    drop(storage);
    Ok(Some(Tensor::from_vec(out, w.dims(), w.device())?))
}

impl Module for Linear {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        if let Some(y) = self.gemv(x)? {
            return Ok(y);
        }
        let weight = if self.weight.dtype() == x.dtype() {
            self.weight.clone()
        } else if let Some(w) = widen_bf16(&self.weight, x.dtype())? {
            w
        } else {
            self.weight.to_dtype(x.dtype())?
        };
        let bias = match &self.bias {
            Some(b) if b.dtype() != x.dtype() => Some(b.to_dtype(x.dtype())?),
            b => b.clone(),
        };
        candle_nn::Linear::new(weight, bias).forward(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
        (a - b).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap()
    }

    #[test]
    fn gemv_matches_matmul() {
        let dev = Device::Cpu;
        let w = Tensor::randn(0f32, 1.0, (37, 70), &dev).unwrap();
        let b = Tensor::randn(0f32, 1.0, 37, &dev).unwrap();
        let lin = Linear::new(w.clone(), Some(b.clone()));
        for rows in [1usize, 3, 8, 9] {
            let x = Tensor::randn(0f32, 1.0, (1, rows, 70), &dev).unwrap();
            let fast = lin.forward(&x).unwrap();
            let slow = candle_nn::Linear::new(w.clone(), Some(b.clone())).forward(&x).unwrap();
            assert_eq!(fast.dims(), slow.dims());
            assert!(max_diff(&fast, &slow) < 1e-4, "{rows} rows");
        }
    }

    #[test]
    fn bf16_weights_give_the_f32_product_of_their_values() {
        let dev = Device::Cpu;
        let w = Tensor::randn(0f32, 1.0, (33, 48), &dev).unwrap().to_dtype(DType::BF16).unwrap();
        let exact = w.to_dtype(DType::F32).unwrap();
        let lin = Linear::new(w, None);
        for rows in [1usize, 5, 12] {
            let x = Tensor::randn(0f32, 1.0, (rows, 48), &dev).unwrap();
            let fast = lin.forward(&x).unwrap();
            let slow = x.matmul(&exact.t().unwrap()).unwrap();
            assert_eq!(fast.dtype(), DType::F32);
            assert!(max_diff(&fast, &slow) < 1e-4, "{rows} rows");
        }
    }
}

//! Codec tokens: what the talker writes and the decoder reads.

use std::path::Path;

use candle_core::{DType, Device, Tensor};

use super::{Error, Result};

/// Codec tokens, frame-major: `frames` frames of `quantizers` codes each,
/// the layout of the reference's `audio_codes` (`(frames, quantizers)`).
/// Code `q` of a frame indexes codebook `q`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Codes {
    quantizers: usize,
    data: Vec<u32>,
}

impl Codes {
    /// Wraps frame-major codes; `data.len()` must be a multiple of `quantizers`.
    pub fn new(quantizers: usize, data: Vec<u32>) -> Result<Self> {
        if quantizers == 0 || !data.len().is_multiple_of(quantizers) {
            return Err(Error::Codes(format!("{} codes do not split into frames of {quantizers}", data.len())));
        }
        Ok(Self { quantizers, data })
    }

    /// No frames yet.
    pub fn empty(quantizers: usize) -> Self {
        Self { quantizers: quantizers.max(1), data: Vec::new() }
    }

    /// Number of frames (12.5 per second).
    pub fn frames(&self) -> usize {
        self.data.len() / self.quantizers
    }

    /// Codes per frame.
    pub fn quantizers(&self) -> usize {
        self.quantizers
    }

    /// All codes, frame-major.
    pub fn as_slice(&self) -> &[u32] {
        &self.data
    }

    /// Frame `i`'s codes.
    pub fn frame(&self, i: usize) -> &[u32] {
        &self.data[i * self.quantizers..(i + 1) * self.quantizers]
    }

    /// Appends one frame.
    pub fn push_frame(&mut self, frame: &[u32]) -> Result<()> {
        if frame.len() != self.quantizers {
            return Err(Error::Codes(format!("a frame has {} codes, not {}", self.quantizers, frame.len())));
        }
        self.data.extend_from_slice(frame);
        Ok(())
    }

    /// Frames `start..end`.
    pub fn slice(&self, start: usize, end: usize) -> Self {
        Self { quantizers: self.quantizers, data: self.data[start * self.quantizers..end * self.quantizers].to_vec() }
    }

    /// From an integer tensor of shape `(frames, quantizers)`. Negative codes
    /// (the reference pads batches with -1) are rejected, and so are
    /// floating-point tensors (which would be cut to integers silently).
    pub fn from_tensor(t: &Tensor) -> Result<Self> {
        let (frames, q) = t.dims2()?;
        if t.dtype().is_float() {
            return Err(Error::Codes(format!("codes must be integers, not {:?}", t.dtype())));
        }
        let v = t.to_dtype(DType::I64)?.flatten_all()?.to_vec1::<i64>()?;
        let data = v
            .into_iter()
            .map(|c| u32::try_from(c).map_err(|_| Error::Codes(format!("code {c} is not a codebook index"))))
            .collect::<Result<Vec<_>>>()?;
        debug_assert_eq!(data.len(), frames * q);
        Self::new(q, data)
    }

    /// As the decoder's input: `[1, quantizers, frames]` u32 on `device`.
    pub fn to_tensor(&self, device: &Device) -> Result<Tensor> {
        let t = Tensor::from_slice(&self.data, (self.frames(), self.quantizers), device)?;
        Ok(t.t()?.unsqueeze(0)?.contiguous()?)
    }

    /// Reads a `.npy` array of shape `(frames, quantizers)`, as `numpy.save`
    /// writes the reference's `audio_codes`.
    pub fn read_npy(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_tensor(&Tensor::read_npy(path.as_ref())?)
    }

    /// Writes a `.npy` int64 array of shape `(frames, quantizers)`.
    pub fn write_npy(&self, path: impl AsRef<Path>) -> Result<()> {
        let v: Vec<i64> = self.data.iter().map(|&c| c as i64).collect();
        Tensor::from_vec(v, (self.frames(), self.quantizers), &Device::Cpu)?.write_npy(path.as_ref())?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_slices_and_tensor_layout() {
        let mut c = Codes::new(3, vec![1, 2, 3, 4, 5, 6]).unwrap();
        assert_eq!(c.frames(), 2);
        assert_eq!(c.frame(1), [4, 5, 6]);
        c.push_frame(&[7, 8, 9]).unwrap();
        assert!(c.push_frame(&[1]).is_err());
        assert_eq!(c.slice(1, 3).as_slice(), [4, 5, 6, 7, 8, 9]);
        // [1, quantizers, frames]: codebook 0 over time is 1, 4, 7.
        let t = c.to_tensor(&Device::Cpu).unwrap().to_vec3::<u32>().unwrap();
        assert_eq!(t[0][0], [1, 4, 7]);
        assert_eq!(t[0][2], [3, 6, 9]);
        assert!(Codes::new(3, vec![1, 2]).is_err());
    }

    #[test]
    fn tensor_round_trip_rejects_padding() {
        let t = Tensor::new(&[[0i64, 5], [2047, 3]], &Device::Cpu).unwrap();
        let c = Codes::from_tensor(&t).unwrap();
        assert_eq!(c.as_slice(), [0, 5, 2047, 3]);
        let t = Tensor::new(&[[0i64, 5], [-1, -1]], &Device::Cpu).unwrap();
        assert!(Codes::from_tensor(&t).is_err());
        let t = Tensor::new(&[[0.7f32, 5.2], [3.9, 1.0]], &Device::Cpu).unwrap();
        assert!(Codes::from_tensor(&t).unwrap_err().to_string().contains("integers"));
    }
}

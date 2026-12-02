//! Reading tensors out of a `.safetensors` file one at a time.
//!
//! candle's loaders either memory-map the file (an `unsafe` call this
//! workspace forbids) or read it whole first, which would hold the stored
//! copy of a large checkpoint next to the converted one. Reading each
//! tensor on its own keeps the peak at the final weights plus one tensor.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use candle_core::{DType, Device, Shape, Tensor};
use serde::Deserialize;

use crate::Error;

#[derive(Deserialize)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

/// An open safetensors file.
pub struct SafeTensors {
    path: PathBuf,
    file: Mutex<File>,
    data_start: u64,
    file_len: u64,
    entries: HashMap<String, Entry>,
}

impl SafeTensors {
    /// Opens a file and reads its header.
    pub fn open(path: &Path) -> Result<Self, Error> {
        let mut file = File::open(path).map_err(|e| Error::io(path, e))?;
        let mut len = [0u8; 8];
        file.read_exact(&mut len).map_err(|e| Error::io(path, e))?;
        let len = u64::from_le_bytes(len);
        let file_len = file.metadata().map_err(|e| Error::io(path, e))?.len();
        if len > 100 << 20 || len.saturating_add(8) > file_len {
            return Err(Error::Format(format!("{}: a safetensors header of {len} bytes does not fit", path.display())));
        }
        let mut header = vec![0u8; len as usize];
        file.read_exact(&mut header).map_err(|e| Error::io(path, e))?;
        let mut raw: HashMap<String, serde_json::Value> = serde_json::from_slice(&header)
            .map_err(|e| Error::Format(format!("{}: safetensors header: {e}", path.display())))?;
        raw.remove("__metadata__");
        let mut entries = HashMap::with_capacity(raw.len());
        for (name, value) in raw {
            let entry: Entry = serde_json::from_value(value)
                .map_err(|e| Error::Format(format!("{}: tensor {name}: {e}", path.display())))?;
            entries.insert(name, entry);
        }
        Ok(Self { path: path.to_owned(), file: Mutex::new(file), data_start: 8 + len, file_len, entries })
    }

    /// Whether the file holds a tensor of this name.
    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// The stored precision of a tensor.
    pub fn dtype(&self, name: &str) -> Result<DType, Error> {
        stored_dtype(name, &self.entry(name)?.dtype)
    }

    fn entry(&self, name: &str) -> Result<&Entry, Error> {
        self.entries.get(name).ok_or_else(|| Error::Format(format!("{}: no tensor {name}", self.path.display())))
    }

    /// Reads a tensor of the expected shape, converted to `dtype`, onto
    /// `device`.
    pub fn get<S: Into<Shape>>(&self, name: &str, shape: S, dtype: DType, device: &Device) -> Result<Tensor, Error> {
        let shape = shape.into();
        let entry = self.entry(name)?;
        if entry.shape.as_slice() != shape.dims() {
            return Err(Error::Format(format!("{name}: shape {:?}, expected {:?}", entry.shape, shape.dims())));
        }
        let stored = stored_dtype(name, &entry.dtype)?;
        let len = self.byte_len(name, entry, stored)?;
        let mut bytes = vec![0u8; len];
        {
            let mut file = self.file.lock().map_err(|_| Error::Format("safetensors reader poisoned".into()))?;
            file.seek(SeekFrom::Start(self.data_start + entry.data_offsets[0]))
                .map_err(|e| Error::io(&self.path, e))?;
            file.read_exact(&mut bytes).map_err(|e| Error::io(&self.path, e))?;
        }
        if dtype == DType::F32 && matches!(stored, DType::BF16 | DType::F16) {
            // Widened straight from the bytes, so the narrow copy never
            // exists as a tensor.
            let pairs = bytes.as_chunks::<2>().0;
            let values: Vec<f32> = if stored == DType::BF16 {
                pairs.iter().map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16)).collect()
            } else {
                pairs.iter().map(|b| half_to_f32(u16::from_le_bytes(*b))).collect()
            };
            drop(bytes);
            return Ok(Tensor::from_vec(values, entry.shape.as_slice(), device)?);
        }
        let tensor = Tensor::from_raw_buffer(&bytes, stored, &entry.shape, &Device::Cpu)?;
        Ok(tensor.to_dtype(dtype)?.to_device(device)?)
    }

    /// The byte length of a tensor's data, checked against the header and
    /// the file before anything is allocated: a corrupt header is an error,
    /// not a panic or an allocation the size of its claim.
    fn byte_len(&self, name: &str, entry: &Entry, stored: DType) -> Result<usize, Error> {
        let bad = |m: &str| Error::Format(format!("{}: {name}: {m}", self.path.display()));
        let [start, end] = entry.data_offsets;
        if start > end {
            return Err(bad("bad offsets"));
        }
        if self.data_start.checked_add(end).is_none_or(|e| e > self.file_len) {
            return Err(bad("data past the end of the file"));
        }
        let count =
            entry.shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)).ok_or_else(|| bad("too large"))?;
        let want = count.checked_mul(stored.size_in_bytes()).ok_or_else(|| bad("too large"))?;
        if want as u64 != end - start {
            return Err(bad("the offsets do not hold the shape"));
        }
        Ok(want)
    }
}

/// IEEE 754 half precision to f32.
fn half_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1f);
    let frac = u32::from(h & 0x3ff);
    let bits = match (exp, frac) {
        (0, 0) => sign,
        (0, _) => {
            // Subnormal: normalise.
            let shift = frac.leading_zeros() - 21;
            let frac = (frac << shift) & 0x3ff;
            sign | ((127 - 15 + 1 - shift) << 23) | (frac << 13)
        }
        (0x1f, 0) => sign | 0x7f80_0000,
        (0x1f, _) => sign | 0x7fc0_0000 | (frac << 13),
        _ => sign | ((exp + 127 - 15) << 23) | (frac << 13),
    };
    f32::from_bits(bits)
}

fn stored_dtype(name: &str, dtype: &str) -> Result<DType, Error> {
    match dtype {
        "BF16" => Ok(DType::BF16),
        "F16" => Ok(DType::F16),
        "F32" => Ok(DType::F32),
        other => Err(Error::Format(format!("{name}: unsupported dtype {other}"))),
    }
}

/// A view of a [`SafeTensors`] under a name prefix, like candle's
/// `VarBuilder::pp`.
#[derive(Clone)]
pub struct Weights<'a> {
    file: &'a SafeTensors,
    prefix: String,
    pub dtype: DType,
    pub device: &'a Device,
}

impl<'a> Weights<'a> {
    pub fn new(file: &'a SafeTensors, dtype: DType, device: &'a Device) -> Self {
        Self { file, prefix: String::new(), dtype, device }
    }

    /// The same file under `prefix.name.`.
    pub fn pp(&self, name: impl std::fmt::Display) -> Weights<'a> {
        Weights { prefix: format!("{}{name}.", self.prefix), ..self.clone() }
    }

    fn full(&self, name: &str) -> String {
        format!("{}{name}", self.prefix)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.file.contains(&self.full(name))
    }

    /// A tensor of the expected shape in the working dtype.
    pub fn get<S: Into<Shape>>(&self, name: &str, shape: S) -> Result<Tensor, Error> {
        self.file.get(&self.full(name), shape, self.dtype, self.device)
    }

    /// A tensor in f32 whatever the working dtype (layer norms).
    pub fn get_f32<S: Into<Shape>>(&self, name: &str, shape: S) -> Result<Tensor, Error> {
        self.file.get(&self.full(name), shape, DType::F32, self.device)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halves_widen_exactly() {
        for (bits, want) in [
            (0x0000u16, 0.0f32),
            (0x3c00, 1.0),
            (0xc000, -2.0),
            (0x3555, 0.333_251_95),
            (0x7bff, 65504.0),
            (0x0001, 5.960_464_5e-8),
            (0x03ff, 6.097_555e-5),
            (0x7c00, f32::INFINITY),
        ] {
            assert_eq!(half_to_f32(bits), want, "{bits:#06x}");
        }
        assert!(half_to_f32(0x7e00).is_nan());
        // Every half agrees with candle's conversion.
        for bits in (0..=u16::MAX).step_by(7) {
            let t = Tensor::from_raw_buffer(&bits.to_le_bytes(), DType::F16, &[1], &Device::Cpu).unwrap();
            let c = t.to_dtype(DType::F32).unwrap().to_vec1::<f32>().unwrap()[0];
            let h = half_to_f32(bits);
            assert!(c == h || (c.is_nan() && h.is_nan()), "{bits:#06x}: {c} vs {h}");
        }
    }

    #[test]
    fn corrupt_offsets_and_shapes_are_errors() {
        let dir = std::env::temp_dir().join(format!("vts-stt-weights-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bad.safetensors");
        let write = |entry: &str| {
            let header = format!("{{\"a\": {entry}}}");
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend_from_slice(header.as_bytes());
            bytes.extend_from_slice(&[0; 8]);
            std::fs::write(&path, bytes).unwrap();
        };
        write(r#"{"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}"#);
        let ok = SafeTensors::open(&path).unwrap().get("a", 2, DType::F32, &Device::Cpu).unwrap();
        assert_eq!(ok.to_vec1::<f32>().unwrap(), [0.0, 0.0]);
        for (entry, shape, want) in [
            (r#"{"dtype": "F32", "shape": [2], "data_offsets": [8, 0]}"#, vec![2], "bad offsets"),
            (r#"{"dtype": "F32", "shape": [1], "data_offsets": [0, 18446744073709551615]}"#, vec![1], "past the end"),
            (
                r#"{"dtype": "BF16", "shape": [4611686018427387904, 8], "data_offsets": [0, 8]}"#,
                vec![4611686018427387904, 8],
                "too large",
            ),
            (r#"{"dtype": "F32", "shape": [3], "data_offsets": [0, 8]}"#, vec![3], "do not hold"),
            (r#"{"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}"#, vec![1, 2], "expected"),
        ] {
            write(entry);
            let file = SafeTensors::open(&path).unwrap();
            let error = file.get("a", shape, DType::F32, &Device::Cpu).unwrap_err().to_string();
            assert!(error.contains(want), "{entry}: {error}");
        }
        let mut bytes = 1000u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"{}");
        std::fs::write(&path, bytes).unwrap();
        assert!(SafeTensors::open(&path).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

//! Reading tensors out of a `.safetensors` file one at a time.
//!
//! candle's own loaders either memory-map the file (an `unsafe` call this
//! crate forbids) or read the whole file into memory first, which for the
//! 1.7B model means 3.8 GB of bf16 bytes held next to the 7 GB of f32 weights
//! made from them. Reading each tensor on its own keeps the peak at the final
//! weights plus one tensor.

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
        if len > 100 << 20 || 8 + len > file_len {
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

    /// Names of all tensors, in no particular order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    /// The stored shape of a tensor.
    pub fn shape(&self, name: &str) -> Result<&[usize], Error> {
        Ok(&self.entry(name)?.shape)
    }

    /// The stored precision of a tensor.
    pub fn dtype(&self, name: &str) -> Result<DType, Error> {
        stored_dtype(name, &self.entry(name)?.dtype)
    }

    fn entry(&self, name: &str) -> Result<&Entry, Error> {
        self.entries.get(name).ok_or_else(|| Error::Format(format!("{}: no tensor {name}", self.path.display())))
    }

    /// Reads a tensor, converted to `dtype`, onto `device`.
    pub fn get(&self, name: &str, dtype: DType, device: &Device) -> Result<Tensor, Error> {
        let entry = self.entry(name)?;
        let stored = stored_dtype(name, &entry.dtype)?;
        let [start, end] = entry.data_offsets;
        // Checked before anything is allocated or read: a corrupt header
        // is an error, not a panic or an allocation the size of its claim.
        let len = crate::codec::tensor_bytes((start, end), &entry.shape, stored, self.data_start, self.file_len)
            .map_err(|m| Error::Format(format!("{}: {name}: {m}", self.path.display())))?;
        let mut bytes = vec![0u8; len];
        {
            let mut file = self.file.lock().map_err(|_| Error::Format("safetensors reader poisoned".into()))?;
            file.seek(SeekFrom::Start(self.data_start + start)).map_err(|e| Error::io(&self.path, e))?;
            file.read_exact(&mut bytes).map_err(|e| Error::io(&self.path, e))?;
        }
        if stored == DType::BF16 && dtype == DType::F32 {
            // The common case, done straight from the bytes so the bf16 copy
            // never exists as a tensor.
            let values: Vec<f32> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
                .collect();
            drop(bytes);
            return Ok(Tensor::from_vec(values, entry.shape.as_slice(), device)?);
        }
        let tensor = Tensor::from_raw_buffer(&bytes, stored, &entry.shape, &Device::Cpu)?;
        Ok(tensor.to_dtype(dtype)?.to_device(device)?)
    }

    /// [`get`](Self::get), checking the shape.
    pub fn get_shaped<S: Into<Shape>>(
        &self,
        name: &str,
        shape: S,
        dtype: DType,
        device: &Device,
    ) -> Result<Tensor, Error> {
        let shape = shape.into();
        let entry = self.entry(name)?;
        if entry.shape.as_slice() != shape.dims() {
            return Err(Error::Format(format!("{name}: shape {:?}, expected {:?}", entry.shape, shape.dims())));
        }
        self.get(name, dtype, device)
    }
}

fn stored_dtype(name: &str, dtype: &str) -> Result<DType, Error> {
    match dtype {
        "BF16" => Ok(DType::BF16),
        "F16" => Ok(DType::F16),
        "F32" => Ok(DType::F32),
        "I64" => Ok(DType::I64),
        "U32" => Ok(DType::U32),
        other => Err(Error::Format(format!("{name}: unsupported dtype {other}"))),
    }
}

/// A view of a [`SafeTensors`] under a name prefix, like candle's
/// `VarBuilder::pp`.
#[derive(Clone)]
pub struct Weights<'a> {
    file: &'a SafeTensors,
    prefix: String,
    /// The precision of activations and of every vector (norms, biases).
    pub dtype: DType,
    pub device: &'a Device,
    /// Keep bf16 matrices in bf16 when computing in f32 on the CPU (see
    /// [`super::linear`]).
    pub compact: bool,
}

impl<'a> Weights<'a> {
    pub fn new(file: &'a SafeTensors, dtype: DType, device: &'a Device, compact: bool) -> Self {
        Self { file, prefix: String::new(), dtype, device, compact }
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
        self.file.get_shaped(&self.full(name), shape, self.dtype, self.device)
    }

    /// A weight matrix or embedding table: kept in bf16 if it is stored so
    /// and the weights are compact, else in the working dtype. On a GPU a
    /// compact matrix is widened to f32 for each product (see
    /// [`super::linear`]), which lets the 1.7B models compute in f32 on an
    /// 8 GB card.
    pub fn matrix<S: Into<Shape>>(&self, name: &str, shape: S) -> Result<Tensor, Error> {
        let full = self.full(name);
        let keep = self.compact && self.dtype == DType::F32 && self.file.dtype(&full)? == DType::BF16;
        self.file.get_shaped(&full, shape, if keep { DType::BF16 } else { self.dtype }, self.device)
    }

    /// The stored shape of a tensor.
    pub fn shape(&self, name: &str) -> Result<Vec<usize>, Error> {
        Ok(self.file.shape(&self.full(name))?.to_vec())
    }

    /// `name.weight` `[out, in]` (and `name.bias` `[out]` if `bias`) as a
    /// linear layer.
    pub fn linear(
        &self,
        name: &str,
        in_dim: usize,
        out_dim: usize,
        bias: bool,
    ) -> Result<super::linear::Linear, Error> {
        let w = self.matrix(&format!("{name}.weight"), (out_dim, in_dim))?;
        let b = if bias { Some(self.get(&format!("{name}.bias"), out_dim)?) } else { None };
        Ok(super::linear::Linear::new(w, b))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corrupt_offsets_and_shapes_are_errors() {
        let dir = std::env::temp_dir().join(format!("vts-voice-talker-weights-{}", std::process::id()));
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
        let ok = SafeTensors::open(&path).unwrap().get("a", DType::F32, &Device::Cpu).unwrap();
        assert_eq!(ok.to_vec1::<f32>().unwrap(), [0.0, 0.0]);
        for (entry, want) in [
            (r#"{"dtype": "F32", "shape": [2], "data_offsets": [8, 0]}"#, "bad offsets"),
            (r#"{"dtype": "F32", "shape": [1], "data_offsets": [0, 18446744073709551615]}"#, "past the end"),
            (r#"{"dtype": "BF16", "shape": [4611686018427387904, 8], "data_offsets": [0, 8]}"#, "too large"),
            (r#"{"dtype": "F32", "shape": [3], "data_offsets": [0, 8]}"#, "do not hold"),
        ] {
            write(entry);
            let file = SafeTensors::open(&path).unwrap();
            let error = file.get("a", DType::F32, &Device::Cpu).unwrap_err().to_string();
            assert!(error.contains(want), "{entry}: {error}");
        }
        let mut bytes = 1000u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"{}");
        std::fs::write(&path, bytes).unwrap();
        assert!(SafeTensors::open(&path).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

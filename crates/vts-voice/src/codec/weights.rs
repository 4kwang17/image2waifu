//! Reads part of a `.safetensors` file.
//!
//! The tokenizer file holds both the encoder and the decoder (680 MB in
//! float32). Decoding needs only the decoder, so this reads the header and
//! then just the tensors under one name prefix, without memory-mapping
//! (which would need `unsafe`) and without reading the whole file.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};
use serde::Deserialize;

use super::{Error, Result};

/// The largest header we accept (the format's own limit is 100 MB).
const MAX_HEADER: u64 = 100 << 20;

#[derive(Debug, Clone, Deserialize)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: (u64, u64),
}

/// An open `.safetensors` file whose header has been read.
#[derive(Debug)]
pub struct SafeTensorsFile {
    path: PathBuf,
    data_start: u64,
    file_len: u64,
    entries: HashMap<String, Entry>,
}

impl SafeTensorsFile {
    /// Opens `path` and reads its header.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut f = File::open(&path).map_err(|e| Error::io(&path, e))?;
        let mut n = [0u8; 8];
        f.read_exact(&mut n).map_err(|e| Error::io(&path, e))?;
        let n = u64::from_le_bytes(n);
        let file_len = f.metadata().map_err(|e| Error::io(&path, e))?.len();
        if n > MAX_HEADER || 8 + n > file_len {
            return Err(Error::Weights(format!("{}: a header of {n} bytes does not fit", path.display())));
        }
        let mut header = vec![0u8; n as usize];
        f.read_exact(&mut header).map_err(|e| Error::io(&path, e))?;
        let raw: HashMap<String, serde_json::Value> = serde_json::from_slice(&header)
            .map_err(|e| Error::Weights(format!("{}: bad header: {e}", path.display())))?;
        let mut entries = HashMap::with_capacity(raw.len());
        for (name, value) in raw {
            if name == "__metadata__" {
                continue;
            }
            let entry: Entry = serde_json::from_value(value)
                .map_err(|e| Error::Weights(format!("{}: bad entry {name}: {e}", path.display())))?;
            entries.insert(name, entry);
        }
        Ok(Self { path, data_start: 8 + n, file_len, entries })
    }

    /// Names of every tensor in the file.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    /// Loads every tensor whose name starts with `prefix`, keyed by the rest of
    /// its name, converted to `dtype` on `device`.
    pub fn load_prefix(&self, prefix: &str, dtype: DType, device: &Device) -> Result<HashMap<String, Tensor>> {
        let mut wanted: Vec<(&String, &Entry)> =
            self.entries.iter().filter(|(name, _)| name.starts_with(prefix)).collect();
        if wanted.is_empty() {
            return Err(Error::Weights(format!("{}: no tensors under {prefix:?}", self.path.display())));
        }
        // Read in file order so the disk sees one forward sweep.
        wanted.sort_by_key(|(_, e)| e.data_offsets.0);
        let mut f = File::open(&self.path).map_err(|e| Error::io(&self.path, e))?;
        let mut out = HashMap::with_capacity(wanted.len());
        let mut buf = Vec::new();
        for (name, e) in wanted {
            let src = parse_dtype(&e.dtype)
                .ok_or_else(|| Error::Weights(format!("{name}: unsupported dtype {}", e.dtype)))?;
            let len = tensor_bytes(e.data_offsets, &e.shape, src, self.data_start, self.file_len)
                .map_err(|m| Error::Weights(format!("{name}: {m}")))?;
            buf.resize(len, 0);
            f.seek(SeekFrom::Start(self.data_start + e.data_offsets.0)).map_err(|err| Error::io(&self.path, err))?;
            f.read_exact(&mut buf).map_err(|err| Error::io(&self.path, err))?;
            let t = Tensor::from_raw_buffer(&buf, src, &e.shape, &Device::Cpu)?.to_dtype(dtype)?.to_device(device)?;
            out.insert(name[prefix.len()..].to_string(), t);
        }
        Ok(out)
    }
}

/// The byte length of a tensor stored at `offsets` (relative to
/// `data_start`) with `shape` and `dtype`, checked before anything is
/// allocated: the offsets must be in order, inside the file, and hold
/// exactly the shape's bytes. The error says what is wrong.
pub(crate) fn tensor_bytes(
    (start, end): (u64, u64),
    shape: &[usize],
    dtype: DType,
    data_start: u64,
    file_len: u64,
) -> std::result::Result<usize, String> {
    let len = end.checked_sub(start).ok_or("bad offsets")?;
    if data_start.checked_add(end).is_none_or(|e| e > file_len) {
        return Err(format!("bytes {start}..{end} run past the end of the file"));
    }
    let want = shape
        .iter()
        .try_fold(dtype.size_in_bytes(), |n, &d| n.checked_mul(d))
        .ok_or_else(|| format!("shape {shape:?} is too large"))?;
    if u64::try_from(want).ok() != Some(len) {
        return Err(format!("{len} bytes do not hold {shape:?} {dtype:?}"));
    }
    usize::try_from(len).map_err(|_| "too large for this machine".into())
}

fn parse_dtype(s: &str) -> Option<DType> {
    Some(match s {
        "F32" => DType::F32,
        "F16" => DType::F16,
        "BF16" => DType::BF16,
        "F64" => DType::F64,
        "I64" => DType::I64,
        "U32" => DType::U32,
        "U8" => DType::U8,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_only_the_prefix() {
        let dir = std::env::temp_dir().join(format!("vts-voice-weights-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.safetensors");
        let a = Tensor::new(&[[1f32, 2., 3.], [4., 5., 6.]], &Device::Cpu).unwrap();
        let b = Tensor::new(&[7f32, 8.], &Device::Cpu).unwrap();
        let c = Tensor::new(&[9f32], &Device::Cpu).unwrap();
        let map: HashMap<String, Tensor> =
            [("dec.a".to_string(), a), ("dec.b".to_string(), b), ("enc.c".to_string(), c)].into();
        candle_core::safetensors::save(&map, &path).unwrap();

        let f = SafeTensorsFile::open(&path).unwrap();
        assert_eq!(f.names().count(), 3);
        let got = f.load_prefix("dec.", DType::F32, &Device::Cpu).unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(got["a"].to_vec2::<f32>().unwrap(), vec![vec![1., 2., 3.], vec![4., 5., 6.]]);
        assert_eq!(got["b"].to_vec1::<f32>().unwrap(), vec![7., 8.]);
        assert!(f.load_prefix("nope.", DType::F32, &Device::Cpu).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A file with one tensor `a` described by `entry` (JSON) and `data`.
    pub(crate) fn crafted(path: &Path, entry: &str, data: &[u8]) {
        let header = format!("{{\"a\": {entry}}}");
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(data);
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn corrupt_offsets_and_shapes_are_errors() {
        let dir = std::env::temp_dir().join(format!("vts-voice-weights-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bad.safetensors");
        for (entry, want) in [
            (r#"{"dtype": "F32", "shape": [2], "data_offsets": [8, 0]}"#, "bad offsets"),
            (r#"{"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}"#, "past the end"),
            (r#"{"dtype": "F32", "shape": [1], "data_offsets": [0, 18446744073709551615]}"#, "past the end"),
            (r#"{"dtype": "F32", "shape": [4611686018427387904, 8], "data_offsets": [0, 8]}"#, "too large"),
            (r#"{"dtype": "F32", "shape": [3], "data_offsets": [0, 8]}"#, "do not hold"),
        ] {
            crafted(&path, entry, &[0; 8]);
            let f = SafeTensorsFile::open(&path).unwrap();
            let error = f.load_prefix("a", DType::F32, &Device::Cpu).unwrap_err().to_string();
            assert!(error.contains(want), "{entry}: {error}");
        }
        // A header longer than the file.
        let mut bytes = 1000u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"{}");
        std::fs::write(&path, bytes).unwrap();
        assert!(SafeTensorsFile::open(&path).unwrap_err().to_string().contains("does not fit"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

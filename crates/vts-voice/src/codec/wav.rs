//! A small RIFF/WAVE reader and writer.
//!
//! Reads integer PCM (8, 16, 24 and 32 bit), IEEE float (32 and 64 bit) and
//! the extensible header; writes 16-bit PCM or 32-bit float. Bytes in, bytes
//! out, so the browser build needs no filesystem.

use std::path::Path;

use super::{Error, Result};

const PCM: u16 = 1;
const FLOAT: u16 = 3;
const EXTENSIBLE: u16 = 0xFFFE;

/// How samples are stored when writing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleFormat {
    /// 16-bit signed integers; samples are clamped to `[-1, 1]`.
    Pcm16,
    /// 32-bit IEEE float, stored as is.
    Float32,
}

/// Decoded audio: interleaved samples in `[-1, 1]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Wav {
    /// Samples per second per channel.
    pub sample_rate: u32,
    /// Interleaved channels.
    pub channels: u16,
    /// `frames * channels` samples.
    pub samples: Vec<f32>,
}

impl Wav {
    /// One channel.
    pub fn mono(sample_rate: u32, samples: Vec<f32>) -> Self {
        Self { sample_rate, channels: 1, samples }
    }

    /// Samples per channel.
    pub fn frames(&self) -> usize {
        self.samples.len() / usize::from(self.channels.max(1))
    }

    /// Length in seconds.
    pub fn duration_secs(&self) -> f64 {
        self.frames() as f64 / f64::from(self.sample_rate.max(1))
    }

    /// The channels averaged into one.
    pub fn to_mono(&self) -> Vec<f32> {
        let c = usize::from(self.channels.max(1));
        if c == 1 {
            return self.samples.clone();
        }
        self.samples.chunks_exact(c).map(|f| f.iter().sum::<f32>() / c as f32).collect()
    }

    /// Reads a file.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|e| Error::io(path, e))?;
        Self::from_bytes(&bytes).map_err(|e| Error::Wav(format!("{}: {e}", path.display())))
    }

    /// Writes a file.
    pub fn write(&self, path: impl AsRef<Path>, format: SampleFormat) -> Result<()> {
        let path = path.as_ref();
        std::fs::write(path, self.to_bytes(format)).map_err(|e| Error::io(path, e))
    }

    /// Encodes a complete file.
    pub fn to_bytes(&self, format: SampleFormat) -> Vec<u8> {
        let (tag, bits) = match format {
            SampleFormat::Pcm16 => (PCM, 16u16),
            SampleFormat::Float32 => (FLOAT, 32u16),
        };
        let block = self.channels * bits / 8;
        let data_len = self.samples.len() * usize::from(bits / 8);
        let mut out = Vec::with_capacity(44 + data_len);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&((36 + data_len) as u32).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&self.channels.to_le_bytes());
        out.extend_from_slice(&self.sample_rate.to_le_bytes());
        out.extend_from_slice(&(self.sample_rate * u32::from(block)).to_le_bytes());
        out.extend_from_slice(&block.to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data_len as u32).to_le_bytes());
        match format {
            SampleFormat::Pcm16 => {
                for &s in &self.samples {
                    let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            SampleFormat::Float32 => {
                for &s in &self.samples {
                    out.extend_from_slice(&s.to_le_bytes());
                }
            }
        }
        out
    }

    /// Decodes a complete file.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let bad = |m: &str| Error::Wav(m.to_string());
        if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
            return Err(bad("not a RIFF/WAVE file"));
        }
        let mut fmt: Option<(u16, u16, u32, u16)> = None;
        let mut at = 12;
        while at + 8 <= bytes.len() {
            let id = &bytes[at..at + 4];
            let len = u32::from_le_bytes([bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]]) as usize;
            let body = at + 8;
            // A truncated last chunk (common for streamed files) keeps what is there.
            let end = body.saturating_add(len).min(bytes.len());
            let chunk = &bytes[body..end];
            match id {
                b"fmt " => {
                    if chunk.len() < 16 {
                        return Err(bad("short fmt chunk"));
                    }
                    let u16_at = |i: usize| u16::from_le_bytes([chunk[i], chunk[i + 1]]);
                    let mut tag = u16_at(0);
                    let channels = u16_at(2);
                    let rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                    let bits = u16_at(14);
                    if tag == EXTENSIBLE {
                        if chunk.len() < 26 {
                            return Err(bad("short extensible fmt chunk"));
                        }
                        // The sub-format GUID starts with the plain format tag.
                        tag = u16_at(24);
                    }
                    fmt = Some((tag, channels, rate, bits));
                }
                b"data" => {
                    let (tag, channels, sample_rate, bits) = fmt.ok_or_else(|| bad("data before fmt"))?;
                    if channels == 0 {
                        return Err(bad("zero channels"));
                    }
                    if sample_rate == 0 {
                        return Err(bad("a sample rate of 0 Hz"));
                    }
                    let samples = decode_samples(chunk, tag, bits)?;
                    return Ok(Self { sample_rate, channels, samples });
                }
                _ => {}
            }
            at = body.saturating_add(len).saturating_add(len & 1);
        }
        Err(bad("no data chunk"))
    }
}

fn decode_samples(data: &[u8], tag: u16, bits: u16) -> Result<Vec<f32>> {
    let s: Vec<f32> = match (tag, bits) {
        (PCM, 8) => data.iter().map(|&b| (f32::from(b) - 128.0) / 128.0).collect(),
        (PCM, 16) => data.as_chunks::<2>().0.iter().map(|&b| f32::from(i16::from_le_bytes(b)) / 32768.0).collect(),
        (PCM, 24) => data
            .as_chunks::<3>()
            .0
            .iter()
            .map(|b| (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32 / 8_388_608.0)
            .collect(),
        (PCM, 32) => data.as_chunks::<4>().0.iter().map(|&b| i32::from_le_bytes(b) as f32 / 2_147_483_648.0).collect(),
        (FLOAT, 32) => data.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect(),
        (FLOAT, 64) => data.as_chunks::<8>().0.iter().map(|&b| f64::from_le_bytes(b) as f32).collect(),
        _ => return Err(Error::Wav(format!("unsupported format {tag} with {bits} bits"))),
    };
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_round_trip_is_exact() {
        let w = Wav { sample_rate: 24000, channels: 2, samples: vec![0.0, -0.5, 0.25, 1.5, -1.0, 0.125] };
        let back = Wav::from_bytes(&w.to_bytes(SampleFormat::Float32)).unwrap();
        assert_eq!(back, w);
        assert_eq!(back.frames(), 3);
        assert_eq!(back.to_mono(), [-0.25, 0.875, -0.4375]);
    }

    #[test]
    fn pcm16_round_trip_within_a_step() {
        let w = Wav::mono(16000, vec![0.0, 0.5, -0.5, 1.0, -1.0, 2.0]);
        let bytes = w.to_bytes(SampleFormat::Pcm16);
        assert_eq!(bytes.len(), 44 + 12);
        let back = Wav::from_bytes(&bytes).unwrap();
        assert_eq!(back.sample_rate, 16000);
        for (a, b) in back.samples.iter().zip([0.0, 0.5, -0.5, 1.0, -1.0, 1.0]) {
            assert!((a - b).abs() < 1.0 / 16000.0, "{a} vs {b}");
        }
        // A header claiming 0 Hz has no duration to speak of.
        let silent = Wav::mono(0, vec![0.0, 0.5]).to_bytes(SampleFormat::Pcm16);
        assert!(Wav::from_bytes(&silent).unwrap_err().to_string().contains("0 Hz"));
    }

    #[test]
    fn skips_unknown_chunks_and_reads_24_bit_extensible() {
        let mut b = Vec::new();
        b.extend_from_slice(b"RIFF\0\0\0\0WAVE");
        b.extend_from_slice(b"LIST");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&[1, 2, 3, 0]); // odd length plus pad byte
        b.extend_from_slice(b"fmt ");
        b.extend_from_slice(&40u32.to_le_bytes());
        b.extend_from_slice(&EXTENSIBLE.to_le_bytes());
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&48000u32.to_le_bytes());
        b.extend_from_slice(&(48000u32 * 3).to_le_bytes());
        b.extend_from_slice(&3u16.to_le_bytes());
        b.extend_from_slice(&24u16.to_le_bytes());
        b.extend_from_slice(&22u16.to_le_bytes());
        b.extend_from_slice(&24u16.to_le_bytes());
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&PCM.to_le_bytes());
        b.extend_from_slice(&[0; 14]);
        b.extend_from_slice(b"data");
        b.extend_from_slice(&6u32.to_le_bytes());
        b.extend_from_slice(&[0x00, 0x00, 0x40, 0x00, 0x00, 0xC0]); // 0.5, -0.5
        let w = Wav::from_bytes(&b).unwrap();
        assert_eq!(w.sample_rate, 48000);
        assert_eq!(w.samples, [0.5, -0.5]);
        assert!(Wav::from_bytes(b"RIFF").is_err());
    }
}

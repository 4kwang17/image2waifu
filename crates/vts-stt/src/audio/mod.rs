//! Audio in: WAV files and resampling to the recogniser's 16 kHz
//! (`docs/design/stt.md`, "Audio input").

pub mod resample;

use std::path::Path;

pub use resample::{Resampler, resample};

use crate::{Error, SAMPLE_RATE};

/// The highest sample rate taken (384 kHz, the fastest audio interfaces).
pub const MAX_SAMPLE_RATE: u32 = 384_000;

/// Refuses a sample rate that is not audio: 0, or above
/// [`MAX_SAMPLE_RATE`].
pub fn check_rate(rate: u32) -> Result<(), Error> {
    if rate == 0 || rate > MAX_SAMPLE_RATE {
        return Err(Error::Audio(format!("a sample rate of {rate} Hz (1 to {MAX_SAMPLE_RATE} Hz is audio)")));
    }
    Ok(())
}

/// Mono audio.
#[derive(Debug, Clone, PartialEq)]
pub struct Audio {
    /// Samples in `[-1, 1]`.
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

impl Audio {
    pub fn new(samples: Vec<f32>, sample_rate: u32) -> Self {
        Self { samples, sample_rate }
    }

    pub fn duration_secs(&self) -> f64 {
        self.samples.len() as f64 / f64::from(self.sample_rate.max(1))
    }

    /// Reads a WAV file (8 to 32-bit integer or 32-bit float PCM, at a
    /// sample rate [`check_rate`] takes), averaging its channels.
    pub fn read_wav(path: impl AsRef<Path>) -> Result<Self, Error> {
        let path = path.as_ref();
        let bad = |e: hound::Error| match e {
            hound::Error::IoError(io) => Error::io(path, io),
            other => Error::Audio(format!("{}: {other}", path.display())),
        };
        let reader = hound::WavReader::open(path).map_err(bad)?;
        let spec = reader.spec();
        check_rate(spec.sample_rate).map_err(|e| Error::Audio(format!("{}: {e}", path.display())))?;
        if spec.channels == 0 {
            return Err(Error::Audio(format!("{}: no channels", path.display())));
        }
        let channels = usize::from(spec.channels);
        let interleaved: Vec<f32> = match spec.sample_format {
            hound::SampleFormat::Float => reader.into_samples::<f32>().collect::<Result<_, _>>().map_err(bad)?,
            hound::SampleFormat::Int => {
                let scale = 1.0 / (1u64 << (spec.bits_per_sample.clamp(1, 32) - 1)) as f32;
                reader
                    .into_samples::<i32>()
                    .map(|s| s.map(|v| v as f32 * scale))
                    .collect::<Result<_, _>>()
                    .map_err(bad)?
            }
        };
        let samples = if channels == 1 {
            interleaved
        } else {
            interleaved.chunks_exact(channels).map(|f| f.iter().sum::<f32>() / channels as f32).collect()
        };
        if let Some(i) = samples.iter().position(|s| !s.is_finite()) {
            return Err(Error::Audio(format!("{}: sample {i} is {}", path.display(), samples[i])));
        }
        Ok(Self { samples, sample_rate: spec.sample_rate })
    }

    /// Writes a mono 32-bit float WAV file (exact samples).
    pub fn write_wav(&self, path: impl AsRef<Path>) -> Result<(), Error> {
        let path = path.as_ref();
        let bad = |e: hound::Error| match e {
            hound::Error::IoError(io) => Error::io(path, io),
            other => Error::Audio(format!("{}: {other}", path.display())),
        };
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: self.sample_rate,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut w = hound::WavWriter::create(path, spec).map_err(bad)?;
        for &s in &self.samples {
            w.write_sample(s).map_err(bad)?;
        }
        w.finalize().map_err(bad)
    }

    /// The same audio at `rate`.
    pub fn resampled(&self, rate: u32) -> Self {
        Self { samples: resample(&self.samples, self.sample_rate, rate), sample_rate: rate }
    }

    /// The same audio at the recogniser's 16 kHz.
    pub fn to_16k(&self) -> Self {
        self.resampled(SAMPLE_RATE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_round_trips_and_integer_files_scale() {
        let dir = std::env::temp_dir().join(format!("vts-stt-wav-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let a = Audio::new(vec![0.0, 0.25, -0.5, 1.0], 22_050);
        a.write_wav(dir.join("f.wav")).unwrap();
        assert_eq!(Audio::read_wav(dir.join("f.wav")).unwrap(), a);
        // A stereo 16-bit file is averaged and scaled to [-1, 1].
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 8000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::create(dir.join("i.wav"), spec).unwrap();
        for s in [16384i16, 0, -32768, -32768] {
            w.write_sample(s).unwrap();
        }
        w.finalize().unwrap();
        let b = Audio::read_wav(dir.join("i.wav")).unwrap();
        assert_eq!(b.sample_rate, 8000);
        assert_eq!(b.samples, vec![0.25, -1.0]);
        assert!(Audio::read_wav(dir.join("missing.wav")).unwrap_err().to_string().contains("missing.wav"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A 16-bit mono WAV with any header sample rate (hound refuses to
    /// write a rate of 0, so the header is written by hand).
    fn wav_with_rate(path: &Path, rate: u32) {
        let data: Vec<u8> = [0i16, 1000, -1000, 0].iter().flat_map(|s| s.to_le_bytes()).collect();
        let mut b = Vec::new();
        b.extend(b"RIFF");
        b.extend((36 + data.len() as u32).to_le_bytes());
        b.extend(b"WAVEfmt ");
        b.extend(16u32.to_le_bytes());
        b.extend(1u16.to_le_bytes()); // PCM
        b.extend(1u16.to_le_bytes()); // mono
        b.extend(rate.to_le_bytes());
        b.extend(rate.wrapping_mul(2).to_le_bytes());
        b.extend(2u16.to_le_bytes());
        b.extend(16u16.to_le_bytes());
        b.extend(b"data");
        b.extend((data.len() as u32).to_le_bytes());
        b.extend(data);
        std::fs::write(path, b).unwrap();
    }

    #[test]
    fn rates_that_are_not_audio_are_refused_not_panicked_on() {
        let dir = std::env::temp_dir().join(format!("vts-stt-rate-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for rate in [0, 999_999_999] {
            let path = dir.join(format!("r{rate}.wav"));
            wav_with_rate(&path, rate);
            let e = Audio::read_wav(&path).unwrap_err();
            assert!(matches!(e, Error::Audio(_)) && e.to_string().contains("sample rate"), "{rate}: {e}");
        }
        wav_with_rate(&dir.join("ok.wav"), 44_100);
        let ok = Audio::read_wav(dir.join("ok.wav")).unwrap();
        assert_eq!((ok.sample_rate, ok.to_16k().samples.len()), (44_100, 2));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

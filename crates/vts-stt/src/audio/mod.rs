//! Audio in: WAV files and resampling to the recogniser's 16 kHz
//! (`docs/design/stt.md`, "Audio input").

pub mod resample;

use std::path::Path;

pub use resample::{Resampler, resample};

use crate::{Error, SAMPLE_RATE};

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

    /// Reads a WAV file (8 to 32-bit integer or 32-bit float PCM),
    /// averaging its channels.
    pub fn read_wav(path: impl AsRef<Path>) -> Result<Self, Error> {
        let path = path.as_ref();
        let bad = |e: hound::Error| match e {
            hound::Error::IoError(io) => Error::io(path, io),
            other => Error::Audio(format!("{}: {other}", path.display())),
        };
        let reader = hound::WavReader::open(path).map_err(bad)?;
        let spec = reader.spec();
        let channels = usize::from(spec.channels.max(1));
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
}

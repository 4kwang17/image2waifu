//! Microphone capture through cpal (`docs/design/stt.md`, "Audio input"):
//! the default input device (or one named), its default configuration,
//! channels averaged to mono, every integer and float sample format as f32.
//! The samples go to a callback with the device's rate; [`crate::listener`]
//! resamples them to 16 kHz.

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{ErrorKind, FromSample, I24, Sample, SampleFormat, SizedSample, U24};

use crate::Error;

/// An open input stream; capture stops when it is dropped.
pub struct Microphone {
    _stream: cpal::Stream,
    /// The device's name.
    pub name: String,
    /// Samples per second the callback receives.
    pub sample_rate: u32,
    pub channels: u16,
}

impl std::fmt::Debug for Microphone {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Microphone")
            .field("name", &self.name)
            .field("sample_rate", &self.sample_rate)
            .field("channels", &self.channels)
            .finish()
    }
}

fn device_name(device: &cpal::Device) -> String {
    device
        .description()
        .map(|d| d.name().to_owned())
        .or_else(|_| device.id().map(|id| id.to_string()))
        .unwrap_or_else(|_| "unknown device".into())
}

/// Names of the input devices (`id: name`), the default first.
pub fn input_devices() -> Result<Vec<String>, Error> {
    let host = cpal::default_host();
    let default = host.default_input_device().and_then(|d| d.id().ok()).map(|id| id.to_string());
    let mut out = Vec::new();
    for device in host.input_devices().map_err(|e| Error::Device(e.to_string()))? {
        let id = device.id().map(|id| id.to_string()).unwrap_or_default();
        let line = format!("{id}: {}", device_name(&device));
        if default.as_deref() == Some(id.as_str()) {
            out.insert(0, line);
        } else {
            out.push(line);
        }
    }
    Ok(out)
}

/// A failure of a running input stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamError {
    pub message: String,
    /// The stream is gone (the device unplugged, the sound server stopped):
    /// no more samples will come. Otherwise (an overrun, say) capture goes
    /// on.
    pub fatal: bool,
}

/// Opens the input device whose id or name contains `device` (the default
/// input when `None`) and starts capture. `on_samples` gets mono f32 and
/// their rate ([`Microphone::sample_rate`], from the first callback on) on
/// the audio thread (keep it short); `on_error` gets stream errors.
pub fn open(
    device: Option<&str>,
    on_samples: impl FnMut(&[f32], u32) + Send + 'static,
    on_error: impl FnMut(StreamError) + Send + 'static,
) -> Result<Microphone, Error> {
    let host = cpal::default_host();
    let device = match device {
        None => host.default_input_device().ok_or_else(|| Error::Device("no default input device".into()))?,
        Some(want) => host
            .input_devices()
            .map_err(|e| Error::Device(e.to_string()))?
            .find(|d| {
                let id = d.id().map(|id| id.to_string()).unwrap_or_default();
                id == want || id.contains(want) || device_name(d).contains(want)
            })
            .ok_or_else(|| {
                Error::Device(format!("no input device matches {want:?} (`vts listen --devices` lists them)"))
            })?,
    };
    let name = device_name(&device);
    let config = device.default_input_config().map_err(|e| Error::Device(format!("{name}: {e}")))?;
    let channels = config.channels();
    let sample_rate = config.sample_rate();
    let stream_config = config.config();
    let stream = match config.sample_format() {
        SampleFormat::F32 => build::<f32>(&device, &stream_config, on_samples, on_error),
        SampleFormat::F64 => build::<f64>(&device, &stream_config, on_samples, on_error),
        SampleFormat::I8 => build::<i8>(&device, &stream_config, on_samples, on_error),
        SampleFormat::I16 => build::<i16>(&device, &stream_config, on_samples, on_error),
        SampleFormat::I24 => build::<I24>(&device, &stream_config, on_samples, on_error),
        SampleFormat::I32 => build::<i32>(&device, &stream_config, on_samples, on_error),
        SampleFormat::I64 => build::<i64>(&device, &stream_config, on_samples, on_error),
        SampleFormat::U8 => build::<u8>(&device, &stream_config, on_samples, on_error),
        SampleFormat::U16 => build::<u16>(&device, &stream_config, on_samples, on_error),
        SampleFormat::U24 => build::<U24>(&device, &stream_config, on_samples, on_error),
        SampleFormat::U32 => build::<u32>(&device, &stream_config, on_samples, on_error),
        SampleFormat::U64 => build::<u64>(&device, &stream_config, on_samples, on_error),
        // DSD bitstreams (and whatever cpal adds) are not microphone audio.
        other => return Err(Error::Device(format!("{name}: sample format {other} is not supported"))),
    }
    .map_err(|e| Error::Device(format!("{name}: {e}")))?;
    stream.play().map_err(|e| Error::Device(format!("{name}: {e}")))?;
    Ok(Microphone { _stream: stream, name, sample_rate, channels })
}

fn build<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    mut on_samples: impl FnMut(&[f32], u32) + Send + 'static,
    mut on_error: impl FnMut(StreamError) + Send + 'static,
) -> Result<cpal::Stream, cpal::Error>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let channels = usize::from(config.channels.max(1));
    let rate = config.sample_rate;
    let mut mono = Vec::new();
    device.build_input_stream::<T, _, _>(
        *config,
        move |data: &[T], _| {
            mono.clear();
            mono.extend(
                data.chunks_exact(channels)
                    .map(|frame| frame.iter().map(|&s| f32::from_sample(s)).sum::<f32>() / channels as f32),
            );
            on_samples(&mono, rate);
        },
        move |e: cpal::Error| on_error(StreamError { fatal: is_fatal(e.kind()), message: e.to_string() }),
        None,
    )
}

/// Whether a stream error ends capture: the device or the sound server is
/// gone, or the stream must be rebuilt.
fn is_fatal(kind: ErrorKind) -> bool {
    matches!(kind, ErrorKind::DeviceNotAvailable | ErrorKind::HostUnavailable | ErrorKind::StreamInvalidated)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_lost_device_or_stream_ends_capture() {
        assert!(is_fatal(ErrorKind::DeviceNotAvailable));
        assert!(is_fatal(ErrorKind::StreamInvalidated));
        assert!(!is_fatal(ErrorKind::Xrun));
        assert!(!is_fatal(ErrorKind::DeviceChanged));
    }

    #[test]
    fn every_integer_and_float_format_converts() {
        // The formats `open` builds streams for, at full scale.
        let i24 = |v| I24::new(v).expect("in range");
        assert!((f32::from_sample(i24(-(1 << 23))) + 1.0).abs() < 1e-6);
        assert!((f32::from_sample(i24((1 << 23) - 1)) - 1.0).abs() < 1e-6);
        assert!(f32::from_sample(<U24 as Sample>::EQUILIBRIUM).abs() < 1e-6);
        assert!((f32::from_sample(u32::MAX) - 1.0).abs() < 1e-6);
        assert!((f32::from_sample(i64::MIN) + 1.0).abs() < 1e-6);
        assert!(f32::from_sample(<u64 as Sample>::EQUILIBRIUM).abs() < 1e-6);
    }
}

//! The sound device: a cpal output stream that takes the playout's samples
//! in its callback and stamps the playback clock with the delay cpal
//! reports until they are heard. The device runs at the voice's 24 kHz
//! when it offers that rate (PipeWire and PulseAudio through ALSA do),
//! else at its own rate with the voice resampled (Catmull-Rom). The stream
//! lives on a thread of its own (cpal streams cannot move between threads
//! on every platform); dropping the [`DeviceOutput`] stops it.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread::JoinHandle;
use std::time::Duration;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{
    ErrorKind, FromSample, OutputCallbackInfo, SampleFormat, SizedSample, SupportedStreamConfig,
    SupportedStreamConfigRange,
};

use crate::LiveError;
use crate::playout::Playout;

/// The default output device, playing a playout.
pub struct DeviceOutput {
    stop: Arc<AtomicBool>,
    failed: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    description: String,
}

impl std::fmt::Debug for DeviceOutput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceOutput").field("description", &self.description).finish()
    }
}

impl DeviceOutput {
    /// Opens the system's default output and starts playing `playout` at
    /// `volume` (0..1).
    pub fn open(playout: Playout, volume: f32) -> Result<Self, LiveError> {
        let stop = Arc::new(AtomicBool::new(false));
        let failed = Arc::new(AtomicBool::new(false));
        let (ready, opened) = mpsc::channel();
        let thread = {
            let (stop, failed) = (stop.clone(), failed.clone());
            std::thread::Builder::new()
                .name("vts-live audio".into())
                .spawn(move || match build(playout, volume.clamp(0.0, 1.0), failed) {
                    Ok((stream, description)) => {
                        let _ = ready.send(Ok(description));
                        while !stop.load(Ordering::SeqCst) {
                            std::thread::park_timeout(Duration::from_millis(100));
                        }
                        drop(stream);
                    }
                    Err(e) => {
                        let _ = ready.send(Err(e));
                    }
                })
                .map_err(|e| LiveError::Audio(format!("cannot start the audio thread: {e}")))?
        };
        match opened.recv_timeout(Duration::from_secs(10)) {
            Ok(Ok(description)) => Ok(Self { stop, failed, thread: Some(thread), description }),
            Ok(Err(e)) => {
                let _ = thread.join();
                Err(LiveError::Audio(e))
            }
            Err(_) => {
                stop.store(true, Ordering::SeqCst);
                Err(LiveError::Audio("the audio output did not open within 10 s".into()))
            }
        }
    }

    /// The device and its format, e.g. `default, 24000 Hz, 2 ch, f32`.
    pub fn description(&self) -> &str {
        &self.description
    }

    /// Whether the stream broke (a device unplugged, the sound server
    /// restarted): open a new output.
    pub fn failed(&self) -> bool {
        self.failed.load(Ordering::SeqCst)
    }
}

impl Drop for DeviceOutput {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(thread) = self.thread.take() {
            thread.thread().unpark();
            let _ = thread.join();
        }
    }
}

/// The sample formats the output writes.
const FORMATS: [SampleFormat; 7] = [
    SampleFormat::F32,
    SampleFormat::F64,
    SampleFormat::I16,
    SampleFormat::I32,
    SampleFormat::U16,
    SampleFormat::U8,
    SampleFormat::I8,
];

/// The voice's own rate if the device offers it in a format the output
/// writes (no resampling), mono or stereo, f32 and stereo preferred.
fn at_rate(configs: impl Iterator<Item = SupportedStreamConfigRange>, rate: u32) -> Option<SupportedStreamConfig> {
    configs
        .filter(|c| c.channels() <= 2 && c.min_sample_rate() <= rate && rate <= c.max_sample_rate())
        .filter(|c| FORMATS.contains(&c.sample_format()))
        .max_by_key(|c| (c.sample_format() == SampleFormat::F32, c.channels() == 2))
        .map(|c| c.with_sample_rate(rate))
}

fn build(playout: Playout, volume: f32, failed: Arc<AtomicBool>) -> Result<(cpal::Stream, String), String> {
    let host = cpal::default_host();
    let device = host.default_output_device().ok_or("no audio output device")?;
    let rate = playout.sample_rate();
    let name = device.description().map(|d| d.name().to_owned()).unwrap_or_else(|_| "default".into());
    // The voice's own rate if the device has it, else (or if that does not
    // open) the device's default.
    let preferred = device.supported_output_configs().ok().and_then(|configs| at_rate(configs, rate));
    if let Some(config) = preferred {
        match open(&device, &name, config, playout.clone(), volume, failed.clone()) {
            Ok(opened) => return Ok(opened),
            Err(e) => eprintln!("vts-live: the audio output at {rate} Hz: {e}; trying its default format"),
        }
    }
    let config = device.default_output_config().map_err(|e| format!("the audio output has no format: {e}"))?;
    open(&device, &name, config, playout, volume, failed)
}

fn open(
    device: &cpal::Device,
    name: &str,
    config: SupportedStreamConfig,
    playout: Playout,
    volume: f32,
    failed: Arc<AtomicBool>,
) -> Result<(cpal::Stream, String), String> {
    let description =
        format!("{name}, {} Hz, {} ch, {}", config.sample_rate(), config.channels(), config.sample_format());
    let stream = match config.sample_format() {
        SampleFormat::F32 => stream::<f32>(device, config, playout, volume, failed),
        SampleFormat::F64 => stream::<f64>(device, config, playout, volume, failed),
        SampleFormat::I16 => stream::<i16>(device, config, playout, volume, failed),
        SampleFormat::I32 => stream::<i32>(device, config, playout, volume, failed),
        SampleFormat::U16 => stream::<u16>(device, config, playout, volume, failed),
        SampleFormat::U8 => stream::<u8>(device, config, playout, volume, failed),
        SampleFormat::I8 => stream::<i8>(device, config, playout, volume, failed),
        other => Err(format!("the audio output's sample format {other} is not supported")),
    }?;
    stream.play().map_err(|e| format!("cannot start the audio output: {e}"))?;
    Ok((stream, description))
}

/// One output sample: the voice at `volume`, kept within full scale (the
/// resampler's interpolation can overshoot it a little).
fn to_device<T: SizedSample + FromSample<f32>>(sample: f32, volume: f32) -> T {
    T::from_sample((sample * volume).clamp(-1.0, 1.0))
}

fn stream<T: SizedSample + FromSample<f32>>(
    device: &cpal::Device,
    config: SupportedStreamConfig,
    playout: Playout,
    volume: f32,
    failed: Arc<AtomicBool>,
) -> Result<cpal::Stream, String> {
    let channels = usize::from(config.channels()).max(1);
    let mut resampler = Resampler::new(playout.sample_rate(), config.sample_rate());
    let mut mono = Vec::new();
    device
        .build_output_stream::<T, _, _>(
            config.config(),
            move |data: &mut [T], info: &OutputCallbackInfo| {
                let frames = data.len() / channels;
                let stamp = info.timestamp();
                let delay = stamp.playback.checked_duration_since(stamp.callback).map_or(0.0, |d| d.as_secs_f64());
                mono.resize(frames, 0.0);
                resampler.fill(&mut mono, &playout, delay);
                for (frame, &sample) in data.chunks_mut(channels).zip(&mono) {
                    frame.fill(to_device(sample, volume));
                }
            },
            // An underrun, a route change (the stream follows it) or a
            // refused real-time priority leave the stream playing.
            move |error: cpal::Error| match error.kind() {
                ErrorKind::Xrun | ErrorKind::DeviceChanged | ErrorKind::RealtimeDenied => {}
                _ => {
                    eprintln!("vts-live: audio output: {error}");
                    failed.store(true, Ordering::SeqCst);
                }
            },
            None,
        )
        .map_err(|e| format!("cannot open the audio output: {e}"))
}

/// Converts the playout's rate to the device's (Catmull-Rom
/// interpolation; enough for a voice between 24 and 48 kHz).
pub(crate) struct Resampler {
    /// Source samples per output sample.
    step: f64,
    /// Where the next output falls between `history[1]` and `history[2]`.
    frac: f64,
    history: [f32; 4],
    source: Vec<f32>,
}

impl Resampler {
    pub(crate) fn new(from: u32, to: u32) -> Self {
        Self { step: f64::from(from) / f64::from(to.max(1)), frac: 0.0, history: [0.0; 4], source: Vec::new() }
    }

    /// Fills `out` (at the output rate) from the playout, rendering the
    /// source samples it needs in one go so the playback clock's stamp
    /// covers this block.
    pub(crate) fn fill(&mut self, out: &mut [f32], playout: &Playout, delay: f64) {
        if (self.step - 1.0).abs() < 1e-9 {
            playout.render(out, delay);
            return;
        }
        if out.is_empty() {
            return;
        }
        // The source samples this block takes, counted with the very
        // arithmetic of the loop below (a closed form can round the other
        // way and take one too many or too few: a click, a lost sample).
        let mut frac = self.frac;
        let mut needed = 0;
        for _ in 0..out.len() {
            while frac >= 1.0 {
                needed += 1;
                frac -= 1.0;
            }
            frac += self.step;
        }
        self.source.resize(needed, 0.0);
        playout.render(&mut self.source, delay);
        let mut next = 0;
        for slot in out.iter_mut() {
            while self.frac >= 1.0 {
                self.history.rotate_left(1);
                self.history[3] = self.source.get(next).copied().unwrap_or(0.0);
                next += 1;
                self.frac -= 1.0;
            }
            *slot = catmull_rom(self.history, self.frac as f32);
            self.frac += self.step;
        }
        debug_assert_eq!(next, needed);
    }
}

fn catmull_rom([p0, p1, p2, p3]: [f32; 4], t: f32) -> f32 {
    0.5 * (2.0 * p1
        + (p2 - p0) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t * t
        + (3.0 * p1 - p0 - 3.0 * p2 + p3) * t * t * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::ManualClock;

    #[test]
    fn resampling_keeps_a_tone_and_takes_every_source_sample_once() {
        let playout = Playout::new(24_000, Arc::new(ManualClock::new()));
        let tone: Vec<f32> =
            (0..24_000).map(|i| (i as f32 * 2.0 * std::f32::consts::PI * 440.0 / 24_000.0).sin() * 0.5).collect();
        playout.push(&tone);
        let mut resampler = Resampler::new(24_000, 48_000);
        let mut out = Vec::new();
        let mut block = vec![0.0; 480];
        for _ in 0..100 {
            resampler.fill(&mut block, &playout, 0.0);
            out.extend_from_slice(&block);
        }
        // The output, three source samples late (the interpolator's
        // history), is the tone at 48 kHz.
        let worst = (1000..47_000)
            .map(|i| {
                let t = (i as f32 / 2.0) - 3.0;
                let expected = (t * 2.0 * std::f32::consts::PI * 440.0 / 24_000.0).sin() * 0.5;
                (out[i] - expected).abs()
            })
            .fold(0.0f32, f32::max);
        assert!(worst < 0.01, "{worst}");
        assert!((23_990..=24_000).contains(&playout.consumed()), "{}", playout.consumed());
    }

    /// A block whose closed-form count of source samples rounds the other
    /// way from the interpolation loop (24 to 44.1 kHz, the phase a few
    /// ulps from a whole sample): the block renders exactly the samples the
    /// loop takes, so none is lost or stuffed with a zero.
    #[test]
    fn resampling_takes_exactly_the_samples_it_interpolates() {
        let step = 24_000f64 / 44_100f64;
        let taken = |mut frac: f64, n: usize| {
            let mut taken = 0;
            for _ in 0..n {
                while frac >= 1.0 {
                    taken += 1;
                    frac -= 1.0;
                }
                frac += step;
            }
            taken
        };
        for (bits, n) in [(0x3fed_2b89_9406_f74a_u64, 3), (0x3fd7_829c_bc14_e5df, 4), (0x3fea_5713_280d_ee92, 5)] {
            let frac = f64::from_bits(bits);
            assert_ne!(taken(frac, n), (frac + (n - 1) as f64 * step).floor() as usize, "a case where they differ");
            let playout = Playout::new(24_000, Arc::new(ManualClock::new()));
            playout.push(&[0.25; 100]);
            let mut resampler = Resampler::new(24_000, 44_100);
            resampler.frac = frac;
            let mut block = vec![0.0; n];
            resampler.fill(&mut block, &playout, 0.0);
            assert_eq!(playout.consumed() as usize, taken(frac, n));
        }
    }

    #[test]
    fn the_preferred_format_is_one_the_output_writes() {
        use cpal::SupportedBufferSize::Unknown;
        let range = |channels, format| SupportedStreamConfigRange::new(channels, 8_000, 96_000, Unknown, format);
        // A device offering 24-bit stereo beside 16-bit mono: 16-bit mono.
        let config = at_rate([range(2, SampleFormat::I24), range(1, SampleFormat::I16)].into_iter(), 24_000);
        assert_eq!(config.map(|c| (c.channels(), c.sample_format())), Some((1, SampleFormat::I16)));
        let config = at_rate([range(2, SampleFormat::I16), range(2, SampleFormat::F32)].into_iter(), 24_000);
        assert_eq!(config.map(|c| (c.channels(), c.sample_format())), Some((2, SampleFormat::F32)));
        assert!(at_rate([range(2, SampleFormat::I24)].into_iter(), 24_000).is_none(), "the default then");
        // Interpolation overshoot is kept within full scale.
        assert_eq!(to_device::<i16>(1.2, 1.0), i16::MAX);
        assert_eq!(to_device::<f32>(-1.3, 1.0), -1.0);
        assert_eq!(to_device::<f32>(0.5, 0.5), 0.25);
    }

    /// Opens the real default output and plays 0.3 s of a quiet tone.
    /// Only with `VTS_TEST_AUDIO=1` (it makes a sound).
    #[test]
    fn the_default_device_plays_and_keeps_the_clock() {
        if std::env::var_os("VTS_TEST_AUDIO").is_none_or(|v| v != "1") {
            return eprintln!("skipped: set VTS_TEST_AUDIO=1 to play a quiet tone");
        }
        let playout = Playout::new(24_000, Arc::new(crate::clock::SystemClock::new()));
        let output = DeviceOutput::open(playout.clone(), 0.05).expect("an audio output");
        eprintln!("audio output: {}", output.description());
        let tone: Vec<f32> =
            (0..7200).map(|i| (i as f32 * 2.0 * std::f32::consts::PI * 330.0 / 24_000.0).sin() * 0.3).collect();
        let pushed = std::time::Instant::now();
        playout.push(&tone);
        let (mut first, mut last) = (None, 0);
        while pushed.elapsed() < Duration::from_secs(2) && last < 7200 {
            let heard = playout.heard();
            assert!(heard >= last, "the clock never runs back");
            if heard > 0 && first.is_none() {
                first = Some(pushed.elapsed());
            }
            last = heard;
            std::thread::sleep(Duration::from_millis(5));
        }
        let done = pushed.elapsed();
        eprintln!("first heard after {first:?}, all 0.3 s after {done:?}");
        assert_eq!(last, 7200, "the whole tone was heard");
        assert!(done < Duration::from_millis(900), "{done:?}");
        assert!(!output.failed());
    }
}

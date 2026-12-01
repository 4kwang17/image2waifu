//! Playing clips on the system's audio output (rodio over cpal: ALSA or
//! PipeWire/PulseAudio through ALSA on Linux, CoreAudio, WASAPI), and the
//! clips themselves with a waveform outline to draw.
//!
//! The output opens on the first play, not at start, so the wizard runs on
//! machines without sound; a missing device is an error message, never a
//! crash. When the output fails later (unplugged, the sound server
//! restarted, the machine resumed from sleep), the next play opens it
//! again instead of feeding a dead one.

use std::num::NonZero;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use eframe::egui;

/// Columns in a clip's waveform outline.
const PEAKS: usize = 400;

/// Mono samples and their outline.
#[derive(Debug, Clone, PartialEq)]
pub struct Clip {
    pub samples: Arc<Vec<f32>>,
    pub sample_rate: u32,
    /// The largest |sample| of each of [`PEAKS`] equal stretches.
    pub peaks: Vec<f32>,
}

impl Clip {
    pub fn new(samples: Vec<f32>, sample_rate: u32) -> Self {
        let peaks = peaks(&samples, PEAKS);
        Self { samples: Arc::new(samples), sample_rate, peaks }
    }

    pub fn duration(&self) -> Duration {
        Duration::from_secs_f64(self.samples.len() as f64 / f64::from(self.sample_rate.max(1)))
    }
}

/// The largest |sample| in each of `n` equal stretches of `samples`.
pub fn peaks(samples: &[f32], n: usize) -> Vec<f32> {
    if samples.is_empty() || n == 0 {
        return Vec::new();
    }
    (0..n)
        .map(|i| {
            let (start, end) = (i * samples.len() / n, ((i + 1) * samples.len() / n).max(i * samples.len() / n + 1));
            samples[start.min(samples.len() - 1)..end.min(samples.len())].iter().fold(0.0f32, |m, s| m.max(s.abs()))
        })
        .collect()
}

/// The audio output and what plays on it.
#[derive(Default)]
pub struct Player {
    sink: Option<rodio::MixerDeviceSink>,
    /// Set by the output's error callback: the stream behind `sink` has
    /// failed and nothing it plays will finish.
    failed: Arc<AtomicBool>,
    playing: Option<(u64, rodio::Player)>,
}

impl Player {
    /// Plays `clip` from the start, stopping what played before. `id` names
    /// the clip for [`position`](Self::position).
    pub fn play(&mut self, id: u64, clip: &Clip) -> anyhow::Result<()> {
        self.stop();
        if self.output_failed() {
            // Open a new output: the failed one plays nothing.
            self.sink = None;
            self.failed = Arc::new(AtomicBool::new(false));
        }
        if self.sink.is_none() {
            let mut sink = open_output(&self.failed)?;
            sink.log_on_drop(false);
            self.sink = Some(sink);
        }
        let Some(sink) = &self.sink else { return Ok(()) };
        let rate = NonZero::new(clip.sample_rate).ok_or_else(|| anyhow::anyhow!("the clip has no sample rate"))?;
        let source = rodio::buffer::SamplesBuffer::new(NonZero::<u16>::MIN, rate, clip.samples.as_slice().to_vec());
        let player = rodio::Player::connect_new(sink.mixer());
        player.append(source);
        self.playing = Some((id, player));
        Ok(())
    }

    pub fn stop(&mut self) {
        if let Some((_, player)) = self.playing.take() {
            player.stop();
        }
    }

    /// How far clip `id` has played, while it plays (never on a failed
    /// output, whose clips would otherwise seem to play forever).
    pub fn position(&self, id: u64) -> Option<Duration> {
        match &self.playing {
            Some((playing, player)) if *playing == id && !player.empty() && !self.output_failed() => {
                Some(player.get_pos())
            }
            _ => None,
        }
    }

    /// Whether anything is playing.
    pub fn busy(&self) -> bool {
        !self.output_failed() && self.playing.as_ref().is_some_and(|(_, p)| !p.empty())
    }

    fn output_failed(&self) -> bool {
        self.failed.load(Ordering::Relaxed)
    }
}

/// The default output (or, failing it, another), telling `failed` when its
/// stream breaks.
fn open_output(failed: &Arc<AtomicBool>) -> anyhow::Result<rodio::MixerDeviceSink> {
    let flag = failed.clone();
    let on_error = move |e: rodio::CpalError| {
        eprintln!("audio output: {e}");
        flag.store(true, Ordering::Relaxed);
    };
    let default = rodio::DeviceSinkBuilder::from_default_device()
        .and_then(|b| b.with_error_callback(on_error.clone()).open_sink_or_fallback());
    match default {
        Ok(sink) => Ok(sink),
        // As rodio's own `open_default_sink`: then any other real output.
        Err(first) => {
            let devices = rodio::cpal::traits::HostTrait::output_devices(&rodio::cpal::default_host())
                .map_err(|e| anyhow::anyhow!("cannot open the audio output: {first} ({e})"))?;
            devices
                .filter(|d| {
                    rodio::DeviceTrait::description(d).is_ok_and(|desc| desc.driver().is_some_and(|dr| dr != "null"))
                })
                .find_map(|d| {
                    rodio::DeviceSinkBuilder::from_device(d)
                        .and_then(|b| b.with_error_callback(on_error.clone()).open_sink_or_fallback())
                        .ok()
                })
                .ok_or_else(|| anyhow::anyhow!("cannot open the audio output: {first}"))
        }
    }
}

/// A play/stop button and the clip's waveform with the playhead; returns
/// whether the button was clicked.
pub fn clip_row(ui: &mut egui::Ui, clip: &Clip, position: Option<Duration>) -> bool {
    let mut clicked = false;
    ui.horizontal(|ui| {
        let label = if position.is_some() { "■ Stop" } else { "▶ Play" };
        clicked = ui.button(label).clicked();
        ui.monospace(format!("{:.1} s", clip.duration().as_secs_f32()));
        let width = ui.available_width().max(60.0);
        let (rect, _) = ui.allocate_exact_size(egui::vec2(width, 34.0), egui::Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 3.0, ui.visuals().extreme_bg_color);
        let colour = ui.visuals().selection.bg_fill;
        let n = clip.peaks.len().max(1) as f32;
        for (i, peak) in clip.peaks.iter().enumerate() {
            let x = rect.left() + (i as f32 + 0.5) * rect.width() / n;
            let half = (peak.min(1.0) * rect.height() * 0.48).max(0.5);
            painter.line_segment(
                [egui::pos2(x, rect.center().y - half), egui::pos2(x, rect.center().y + half)],
                egui::Stroke::new((rect.width() / n).max(1.0), colour),
            );
        }
        if let Some(position) = position {
            let t = (position.as_secs_f32() / clip.duration().as_secs_f32().max(1e-3)).clamp(0.0, 1.0);
            let x = rect.left() + t * rect.width();
            painter.line_segment(
                [egui::pos2(x, rect.top()), egui::pos2(x, rect.bottom())],
                egui::Stroke::new(2.0, ui.visuals().strong_text_color()),
            );
        }
    });
    clicked
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_outline_keeps_each_stretch_s_peak() {
        let samples = [0.1, -0.5, 0.2, 0.0, 0.9, -0.3];
        assert_eq!(peaks(&samples, 3), [0.5, 0.2, 0.9]);
        assert_eq!(peaks(&samples, 12).len(), 12, "more columns than samples repeat them");
        assert!(peaks(&[], 5).is_empty());
        let clip = Clip::new(vec![0.0; 24_000], 24_000);
        assert_eq!(clip.duration(), Duration::from_secs(1));
    }

    #[test]
    fn a_failed_output_plays_nothing_and_is_replaced() {
        // A player whose output never pulls samples (as when the device is
        // gone): the clip never empties.
        let (stuck, _queue) = rodio::Player::new();
        let rate = NonZero::new(24_000).unwrap();
        stuck.append(rodio::buffer::SamplesBuffer::new(NonZero::<u16>::MIN, rate, vec![0.0f32; 2400]));
        let mut player = Player { sink: None, failed: Arc::new(AtomicBool::new(false)), playing: Some((3, stuck)) };
        assert!(player.position(3).is_some() && player.busy(), "playing, as far as it knows");
        // The output's error callback fires: nothing plays any more, so the
        // button can play again instead of showing Stop for ever.
        player.failed.store(true, Ordering::Relaxed);
        assert_eq!(player.position(3), None);
        assert!(!player.busy());
        player.stop();
        assert!(player.playing.is_none());
    }

    /// With `VTS_TEST_AUDIO=1`: plays a short, quiet tone on the default
    /// output when the machine has one; without one, playing is an error,
    /// not a panic. (Off by default so the suite makes no sound.)
    #[test]
    fn a_clip_plays_on_the_default_output() {
        if std::env::var_os("VTS_TEST_AUDIO").is_none() {
            return eprintln!("skipped: set VTS_TEST_AUDIO=1 to play a tone");
        }
        let tone: Vec<f32> =
            (0..12_000).map(|i| 0.05 * (i as f32 * 440.0 * std::f32::consts::TAU / 24_000.0).sin()).collect();
        let clip = Clip::new(tone, 24_000);
        let mut player = Player::default();
        match player.play(7, &clip) {
            Ok(()) => {
                assert!(player.position(7).is_some() && player.position(8).is_none());
                let start = std::time::Instant::now();
                while player.busy() && start.elapsed() < Duration::from_secs(5) {
                    std::thread::sleep(Duration::from_millis(20));
                }
                assert!(!player.busy(), "half a second of tone finished playing");
            }
            Err(error) => eprintln!("no audio output here: {error}"),
        }
    }
}

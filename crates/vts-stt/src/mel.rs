//! The log-mel spectrogram Whisper reads (`docs/design/stt.md`, "Front end").
//!
//! Ported from transformers (Apache-2.0,
//! <https://github.com/huggingface/transformers>):
//! `src/transformers/models/whisper/feature_extraction_whisper.py`
//! (`_torch_extract_fbank_features`, the padding to 30 s in `__call__`) and
//! `src/transformers/audio_utils.py` (`mel_filter_bank`, `hertz_to_mel`,
//! `mel_to_hertz`, `_create_triangular_filter_bank`: the Slaney mel scale and
//! area normalisation, which follow librosa's `filters.mel`).
//!
//! 16 kHz audio is zero-padded (or cut) to 30 s, framed with a 400-sample
//! periodic Hann window every 160 samples (a centred STFT, reflect-padded),
//! turned into power spectra, projected onto `n_mels` triangular filters
//! (0 to 8 kHz), and compressed: `log10(max(mel, 1e-10))`, floored at the
//! clip's maximum minus 8, then `(x + 4) / 4`. The last STFT frame is
//! dropped, so 30 s give 3000 frames.

use std::sync::Arc;

use realfft::{RealFftPlanner, RealToComplex};

/// Samples per second Whisper hears.
pub const SAMPLE_RATE: usize = 16_000;
/// STFT window and FFT length.
pub const N_FFT: usize = 400;
/// Samples between frames (10 ms).
pub const HOP_LENGTH: usize = 160;
/// Samples in one 30 s window, what every input is padded or cut to.
pub const CHUNK_SAMPLES: usize = 30 * SAMPLE_RATE;
/// Frames in one window.
pub const CHUNK_FRAMES: usize = CHUNK_SAMPLES / HOP_LENGTH;
/// Frequency bins of one power spectrum.
const N_BINS: usize = N_FFT / 2 + 1;

/// The front end for one filter count (80 for Whisper small, 128 for the
/// large-v3 family).
pub struct LogMel {
    n_mels: usize,
    /// `[n_mels][N_BINS]`, the transpose of transformers' `mel_filters`.
    filters: Vec<f32>,
    /// For each filter, the range of bins where it is not zero.
    spans: Vec<(usize, usize)>,
    window: Vec<f32>,
    fft: Arc<dyn RealToComplex<f32>>,
}

impl std::fmt::Debug for LogMel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LogMel").field("n_mels", &self.n_mels).finish_non_exhaustive()
    }
}

impl LogMel {
    pub fn new(n_mels: usize) -> Self {
        let filters = mel_filters(n_mels);
        let spans = (0..n_mels)
            .map(|m| {
                let row = &filters[m * N_BINS..(m + 1) * N_BINS];
                let lo = row.iter().position(|&w| w != 0.0).unwrap_or(0);
                let hi = row.iter().rposition(|&w| w != 0.0).map_or(lo, |i| i + 1);
                (lo, hi)
            })
            .collect();
        // torch.hann_window(400): periodic.
        let window = (0..N_FFT)
            .map(|n| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / N_FFT as f64).cos()) as f32)
            .collect();
        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(N_FFT);
        Self { n_mels, filters, spans, window, fft }
    }

    pub fn n_mels(&self) -> usize {
        self.n_mels
    }

    /// The filter bank, `[n_mels][201]` row-major.
    pub fn filters(&self) -> &[f32] {
        &self.filters
    }

    /// Features of `samples` (16 kHz mono), padded with silence or cut to
    /// 30 s: `[n_mels][3000]`, row-major, as `WhisperFeatureExtractor`
    /// computes them.
    pub fn compute(&self, samples: &[f32]) -> Vec<f32> {
        let len = samples.len().min(CHUNK_SAMPLES);
        let pad = N_FFT / 2;
        // The padded signal: `pad` reflected samples, the 30 s window, `pad`
        // reflected samples. Past the audio everything is zero.
        let at = |i: usize| -> f32 {
            let j = if i < pad {
                pad - i
            } else if i < pad + CHUNK_SAMPLES {
                i - pad
            } else {
                // Reflection of the end, which is silence unless the audio
                // fills the whole window.
                2 * CHUNK_SAMPLES - 2 - (i - pad)
            };
            if j < len { samples[j] } else { 0.0 }
        };
        let mut mel = vec![0f32; self.n_mels * CHUNK_FRAMES];
        let mut input = self.fft.make_input_vec();
        let mut spectrum = self.fft.make_output_vec();
        let mut scratch = self.fft.make_scratch_vec();
        let mut power = vec![0f32; N_BINS];
        // Frames that start past the audio and its reflection see only zeros.
        let last_sound = pad + len;
        for t in 0..CHUNK_FRAMES {
            let start = t * HOP_LENGTH;
            if start >= last_sound && len < CHUNK_SAMPLES {
                break;
            }
            for (k, x) in input.iter_mut().enumerate() {
                *x = at(start + k) * self.window[k];
            }
            self.fft
                .process_with_scratch(&mut input, &mut spectrum, &mut scratch)
                .expect("FFT buffers have the planned sizes");
            for (p, c) in power.iter_mut().zip(&spectrum) {
                *p = c.re * c.re + c.im * c.im;
            }
            for m in 0..self.n_mels {
                let (lo, hi) = self.spans[m];
                let row = &self.filters[m * N_BINS..(m + 1) * N_BINS];
                let mut sum = 0f32;
                for k in lo..hi {
                    sum += row[k] * power[k];
                }
                mel[m * CHUNK_FRAMES + t] = sum;
            }
        }
        let mut max = f32::NEG_INFINITY;
        for v in &mut mel {
            *v = v.max(1e-10).log10();
            max = max.max(*v);
        }
        let floor = max - 8.0;
        for v in &mut mel {
            *v = (v.max(floor) + 4.0) / 4.0;
        }
        mel
    }
}

/// Slaney's mel scale (`hertz_to_mel(..., mel_scale="slaney")`): linear
/// below 1 kHz, logarithmic above.
fn hertz_to_mel(hz: f64) -> f64 {
    let (min_log_hz, min_log_mel, logstep) = (1000.0, 15.0, 27.0 / 6.4f64.ln());
    if hz >= min_log_hz { min_log_mel + (hz / min_log_hz).ln() * logstep } else { 3.0 * hz / 200.0 }
}

fn mel_to_hertz(mel: f64) -> f64 {
    let (min_log_hz, min_log_mel, logstep) = (1000.0, 15.0, 6.4f64.ln() / 27.0);
    if mel >= min_log_mel { min_log_hz * (logstep * (mel - min_log_mel)).exp() } else { 200.0 * mel / 3.0 }
}

/// `np.linspace(a, b, n)`.
fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    let step = (b - a) / (n - 1) as f64;
    (0..n).map(|i| if i + 1 == n { b } else { a + i as f64 * step }).collect()
}

/// `mel_filter_bank(201, n_mels, 0, 8000, 16000, norm="slaney",
/// mel_scale="slaney")`, computed in f64 and stored as f32, transposed to
/// `[n_mels][201]`.
pub fn mel_filters(n_mels: usize) -> Vec<f32> {
    let mel_freqs = linspace(hertz_to_mel(0.0), hertz_to_mel(8000.0), n_mels + 2);
    let filter_freqs: Vec<f64> = mel_freqs.iter().map(|&m| mel_to_hertz(m)).collect();
    let fft_freqs = linspace(0.0, (SAMPLE_RATE / 2) as f64, N_BINS);
    let mut out = vec![0f32; n_mels * N_BINS];
    for m in 0..n_mels {
        let enorm = 2.0 / (filter_freqs[m + 2] - filter_freqs[m]);
        for (k, &f) in fft_freqs.iter().enumerate() {
            let down = -(filter_freqs[m] - f) / (filter_freqs[m + 1] - filter_freqs[m]);
            let up = (filter_freqs[m + 2] - f) / (filter_freqs[m + 2] - filter_freqs[m + 1]);
            out[m * N_BINS + k] = (0f64.max(down.min(up)) * enorm) as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_is_the_floor_everywhere() {
        let mel = LogMel::new(80).compute(&[]);
        assert_eq!(mel.len(), 80 * CHUNK_FRAMES);
        // log10(1e-10) = -10 is the max, so every value is (-10 + 4) / 4.
        assert!(mel.iter().all(|&v| (v + 1.5).abs() < 1e-6));
    }

    #[test]
    fn a_tone_lights_the_filter_at_its_pitch() {
        let tone: Vec<f32> =
            (0..SAMPLE_RATE).map(|i| (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 16000.0).sin() * 0.5).collect();
        let front = LogMel::new(80);
        let mel = front.compute(&tone);
        let frame = 50;
        let column: Vec<f32> = (0..80).map(|m| mel[m * CHUNK_FRAMES + frame]).collect();
        let peak = column.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        // The filter whose centre is nearest 1 kHz.
        let centres = linspace(hertz_to_mel(0.0), hertz_to_mel(8000.0), 82);
        let want = (0..80).min_by(|&a, &b| {
            (mel_to_hertz(centres[a + 1]) - 1000.0).abs().total_cmp(&(mel_to_hertz(centres[b + 1]) - 1000.0).abs())
        });
        assert_eq!(Some(peak), want);
        // Past the tone (1 s) the frames are at the floor: max - 8, scaled.
        let max = mel.iter().copied().fold(f32::MIN, f32::max);
        assert!((mel[10 * CHUNK_FRAMES + 2000] - (max - 2.0)).abs() < 1e-5);
    }

    #[test]
    fn filters_match_the_slaney_bank() {
        // Spot values of transformers' mel_filter_bank(201, 80, 0, 8000,
        // 16000, "slaney", "slaney") (preprocessor_config.json of
        // openai/whisper-small lists the same matrix).
        let f = mel_filters(80);
        assert!((f[1] - 0.024_862_595).abs() < 1e-7, "{}", f[1]);
        assert_eq!(f[0], 0.0);
        let sum: f64 = f.iter().map(|&v| f64::from(v)).sum();
        assert!(sum > 0.0);
    }
}

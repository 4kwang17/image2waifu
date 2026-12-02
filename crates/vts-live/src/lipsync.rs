// Ported in part from AIRI (MIT), https://github.com/moeru-ai/airi:
// Copyright (c) 2024-PRESENT Neko Ayaka. The MIT license, with its
// permission notice, is in third_party/licenses/airi-LICENSE.txt; NOTICE
// lists the AIRI sources.

//! Lip-sync from the voice's own samples: per 10 ms frame, the loudness
//! opens the mouth and the vowel shapes it.
//!
//! Ported from AIRI (MIT, https://github.com/moeru-ai/airi):
//! - packages/pipelines-audio/src/level.ts: the loudness is the RMS in
//!   decibels, mapped linearly from a floor (silence, 0) to full (1);
//! - packages/model-driver-lipsync/src/shared/wlipsync/vowel-driver.ts: the
//!   mouth opens faster than it closes (exponential smoothing with a
//!   shorter time constant rising than falling), and silence closes it.
//!
//! The vowel estimate is this project's own: a linear-prediction envelope
//! (the window decimated to about 12 kHz, pre-emphasised, order 12,
//! Levinson-Durbin) averaged into 18 log-spaced bands and matched softly
//! against per-vowel band templates ([`VowelProfile`]: measured on the
//! voice, or the measured default), and the matches blend the rig's vowel
//! poses (`vts_rig::profile::VOWELS`: MouthOpenY, MouthForm, MouthWidth).
//! The first two formants read from the envelope's peaks
//! ([`FormantReader::read`]) are kept for the tools and the synthetic
//! templates. See docs/design/live.md, section 4.

use vts_rig::profile::VOWELS;

/// The vowels in the order of [`VOWELS`] (`a i u e o`).
pub const VOWEL_COUNT: usize = VOWELS.len();

/// The linear-prediction order (for about 12 kHz: five formants and the
/// spectral tilt).
const LPC_ORDER: usize = 12;
/// The rate the formant estimate works at, about.
const LPC_RATE: u32 = 12_000;
/// Taps of the decimation low-pass.
const FIR_TAPS: usize = 31;
/// The envelope is read from `ENVELOPE_LOW` to `ENVELOPE_HIGH` Hz, every
/// `ENVELOPE_STEP`.
const ENVELOPE_LOW: f32 = 100.0;
const ENVELOPE_HIGH: f32 = 4500.0;
const ENVELOPE_STEP: f32 = 10.0;
/// A frame crossing zero more often than this share of its samples is a
/// fricative (`s`, `sh`, `h`): no vowel to read.
const NOISY_CROSSINGS: f32 = 0.22;

/// Vowel formant centres (F1, F2 in Hz) for a young woman's voice speaking
/// Japanese or Korean (rounded from published measurements: Japanese
/// あいうえお, Korean 아 이 우/으 에/애 오; 어 falls between o and a).
fn centre(vowel: char) -> [f32; 2] {
    match vowel {
        'a' => [880.0, 1450.0],
        'i' => [340.0, 2800.0],
        'u' => [390.0, 1350.0],
        'e' => [530.0, 2350.0],
        'o' => [500.0, 950.0],
        _ => [500.0, 1500.0],
    }
}

/// How far (natural log of the ratio) a formant may be from a centre for
/// one standard deviation of the match.
const SPREAD: [f32; 2] = [0.25, 0.2];

/// How the voice becomes a mouth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LipSyncOptions {
    /// Frame length, seconds (10 ms).
    pub hop: f32,
    /// The window the vowel is read from, seconds (30 ms).
    pub window: f32,
    /// Quieter than this (dBFS, RMS) is silence: the mouth closes.
    pub floor_db: f32,
    /// The loudness scale spans this many dB under the voice's recent
    /// peak: the peak opens the mouth as far as the vowel does, quieter
    /// syllables and consonants less, so it moves with the syllables
    /// whatever the voice's level.
    pub range_db: f32,
    /// How fast the recent peak falls when the voice gets quieter, dB per
    /// second.
    pub peak_fall: f32,
    /// Time constant of the mouth opening, seconds.
    pub attack: f32,
    /// Time constant of the mouth closing, seconds.
    pub release: f32,
    /// Time constant of a change of vowel, seconds.
    pub shape_time: f32,
}

impl Default for LipSyncOptions {
    fn default() -> Self {
        Self {
            hop: 0.01,
            window: 0.03,
            floor_db: -50.0,
            range_db: 22.0,
            peak_fall: 3.0,
            attack: 0.015,
            release: 0.06,
            shape_time: 0.035,
        }
    }
}

/// The mouth for one frame of the voice, from the sample at `pos` for
/// one hop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MouthFrame {
    /// Playout position of the frame's first sample.
    pub pos: u64,
    /// `ParamMouthOpenY`, 0 closed .. 1 open (the loudness times the
    /// vowel's opening).
    pub open: f32,
    /// The vowel's `ParamMouthForm` (−1 .. 1); 0 in silence.
    pub form: f32,
    /// The vowel's `ParamMouthWidth` (−1 pursed .. 1 wide); 0 in silence.
    pub width: f32,
    /// The loudness, 0 (at or under the floor) .. 1.
    pub level: f32,
    /// How much of each vowel (`a i u e o`) shapes the mouth; they sum to
    /// 1 while speaking and fall to 0 in silence.
    pub weights: [f32; VOWEL_COUNT],
}

impl MouthFrame {
    /// A closed mouth at `pos`.
    pub fn closed(pos: u64) -> Self {
        Self { pos, open: 0.0, form: 0.0, width: 0.0, level: 0.0, weights: [0.0; VOWEL_COUNT] }
    }

    /// The strongest vowel, when the mouth is shaped by one.
    pub fn vowel(&self) -> Option<char> {
        let (i, w) = self.weights.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;
        (*w > 0.3).then_some(VOWELS[i].0)
    }

    /// Linear interpolation towards `next` by `t` (0..1).
    pub fn lerp(&self, next: &MouthFrame, t: f32) -> MouthFrame {
        let t = t.clamp(0.0, 1.0);
        let mix = |a: f32, b: f32| a + (b - a) * t;
        let mut weights = self.weights;
        for (w, n) in weights.iter_mut().zip(next.weights) {
            *w = mix(*w, n);
        }
        MouthFrame {
            pos: self.pos,
            open: mix(self.open, next.open),
            form: mix(self.form, next.form),
            width: mix(self.width, next.width),
            level: mix(self.level, next.level),
            weights,
        }
    }
}

/// The rig's mouth pose for a blend of vowels: `(open, form, width)`, each
/// vowel's pose from [`VOWELS`] weighted by its share.
pub fn pose(weights: &[f32; VOWEL_COUNT]) -> [f32; 3] {
    let mut out = [0.0; 3];
    for (w, (_, open, form, width)) in weights.iter().zip(VOWELS) {
        out[0] += w * open;
        out[1] += w * form;
        out[2] += w * width;
    }
    out
}

/// The loudness for an RMS level: 0 at or under `floor_db`, 1 at or over
/// `full_db`, linear in decibels between (AIRI's `levelOf` with a floor
/// and full scale of our own).
pub fn level(rms: f32, floor_db: f32, full_db: f32) -> f32 {
    if !rms.is_finite() || rms <= 0.0 {
        return 0.0;
    }
    let db = 20.0 * rms.log10();
    ((db - floor_db) / (full_db - floor_db).max(1e-3)).clamp(0.0, 1.0)
}

/// The shares of the vowels (`a i u e o`) for formants `f1` and `f2` (Hz):
/// each vowel's closeness to its centre (a Gaussian in log frequency, the
/// centres scaled by `scale`), normalised to sum to 1. Without an F2
/// (merged into F1, as in a back vowel), F2 is taken as 1.8 × F1.
pub fn vowel_weights(f1: f32, f2: Option<f32>, scale: f32) -> [f32; VOWEL_COUNT] {
    let scale = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
    let f2 = f2.unwrap_or(f1 * 1.8);
    let mut weights = [0.0; VOWEL_COUNT];
    for (w, (vowel, ..)) in weights.iter_mut().zip(VOWELS) {
        let [c1, c2] = centre(vowel);
        let d1 = (f1 / (c1 * scale)).ln() / SPREAD[0];
        let d2 = (f2 / (c2 * scale)).ln() / SPREAD[1];
        *w = (-(d1 * d1 + d2 * d2) / 2.0).exp();
    }
    let sum: f32 = weights.iter().sum();
    if !sum.is_finite() || sum <= 1e-12 {
        // Far from every vowel (or not a number): the nearest by F1 alone.
        let nearest = VOWELS
            .iter()
            .enumerate()
            .min_by(|a, b| {
                let da = (f1 / centre(a.1.0)[0]).ln().abs();
                let db = (f1 / centre(b.1.0)[0]).ln().abs();
                da.total_cmp(&db)
            })
            .map_or(0, |(i, _)| i);
        let mut one = [0.0; VOWEL_COUNT];
        one[nearest] = 1.0;
        return one;
    }
    weights.map(|w| w / sum)
}

/// The first two formants of a vowel, Hz.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Formants {
    pub f1: f32,
    /// `None` when no second peak stands apart from the first.
    pub f2: Option<f32>,
    /// The pitch, when the frame is voiced.
    pub f0: Option<f32>,
}

/// A frame's spectral envelope: dB on the reader's frequency grid, and
/// the pitch when the frame is voiced.
#[derive(Debug, Clone, PartialEq)]
pub struct Envelope {
    pub db: Vec<f32>,
    pub f0: Option<f32>,
}

/// Bands of the envelope a vowel is matched by.
pub const BANDS: usize = 18;
const BAND_LOW: f32 = 250.0;
const BAND_HIGH: f32 = 4000.0;

/// Reads spectral envelopes and formants from windows of a voice at one
/// sample rate.
#[derive(Debug, Clone)]
pub struct FormantReader {
    /// Decimation factor to about [`LPC_RATE`].
    factor: usize,
    /// The rate after decimation.
    rate: f32,
    fir: Vec<f32>,
    preemphasis: f32,
    /// `cos` and `sin` of `2π f k / rate` for each envelope frequency and
    /// lag `k` in `1..=LPC_ORDER`.
    table: Vec<(f32, f32)>,
    freqs: Vec<f32>,
}

impl FormantReader {
    pub fn new(sample_rate: u32) -> Self {
        let factor = (sample_rate as f32 / LPC_RATE as f32).round().max(1.0) as usize;
        let rate = sample_rate as f32 / factor as f32;
        // A windowed-sinc low-pass under the new Nyquist frequency.
        let cutoff = (0.45 * rate).min(5500.0) / sample_rate as f32;
        let mid = (FIR_TAPS - 1) as f32 / 2.0;
        let mut fir: Vec<f32> = (0..FIR_TAPS)
            .map(|i| {
                let x = i as f32 - mid;
                let sinc = if x == 0.0 {
                    2.0 * cutoff
                } else {
                    (2.0 * std::f32::consts::PI * cutoff * x).sin() / (std::f32::consts::PI * x)
                };
                let hamming = 0.54 - 0.46 * (2.0 * std::f32::consts::PI * i as f32 / (FIR_TAPS - 1) as f32).cos();
                sinc * hamming
            })
            .collect();
        let gain: f32 = fir.iter().sum();
        fir.iter_mut().for_each(|c| *c /= gain);
        let high = ENVELOPE_HIGH.min(0.48 * rate);
        let freqs: Vec<f32> =
            (0..).map(|i| ENVELOPE_LOW + i as f32 * ENVELOPE_STEP).take_while(|f| *f <= high).collect();
        let mut table = Vec::with_capacity(freqs.len() * LPC_ORDER);
        for f in &freqs {
            for k in 1..=LPC_ORDER {
                let phase = 2.0 * std::f32::consts::PI * f * k as f32 / rate;
                table.push((phase.cos(), phase.sin()));
            }
        }
        let preemphasis = (-2.0 * std::f32::consts::PI * 50.0 / rate).exp();
        Self { factor, rate, fir, preemphasis, table, freqs }
    }

    /// The linear-prediction envelope of `window` (samples at the
    /// reader's rate) and its pitch; `None` for silence.
    pub fn envelope(&self, window: &[f32]) -> Option<Envelope> {
        // Decimate through the low-pass.
        let half = FIR_TAPS / 2;
        let mut x: Vec<f32> = (0..window.len() / self.factor)
            .map(|n| {
                let centre = n * self.factor;
                let mut acc = 0.0;
                for (t, c) in self.fir.iter().enumerate() {
                    let i = centre as isize + t as isize - half as isize;
                    if i >= 0 && (i as usize) < window.len() {
                        acc += c * window[i as usize];
                    }
                }
                acc
            })
            .collect();
        if x.len() < 4 * LPC_ORDER {
            return None;
        }
        let f0 = self.pitch(&x);
        // Pre-emphasis, then a Hamming window.
        for i in (1..x.len()).rev() {
            x[i] -= self.preemphasis * x[i - 1];
        }
        let n = x.len();
        for (i, v) in x.iter_mut().enumerate() {
            *v *= 0.54 - 0.46 * (2.0 * std::f32::consts::PI * i as f32 / (n - 1) as f32).cos();
        }
        let mut r = [0.0f64; LPC_ORDER + 1];
        for (lag, slot) in r.iter_mut().enumerate() {
            *slot = x[lag..].iter().zip(&x).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum();
        }
        if r[0].is_nan() || r[0] <= 1e-10 {
            return None;
        }
        // A little white noise keeps the solution stable.
        r[0] *= 1.0 + 1e-6;
        let a = levinson(&r)?;
        // 1 / |A(e^jw)|², in dB, on the frequency grid.
        let db: Vec<f32> = self
            .table
            .as_chunks::<LPC_ORDER>()
            .0
            .iter()
            .map(|row| {
                let (mut re, mut im) = (1.0f32, 0.0f32);
                for ((c, s), ak) in row.iter().zip(&a[1..]) {
                    re += ak * c;
                    im -= ak * s;
                }
                -10.0 * (re * re + im * im).max(1e-20).log10()
            })
            .collect();
        Some(Envelope { db, f0 })
    }

    /// The envelope averaged over [`BANDS`] bands, evenly spaced in log
    /// frequency from 250 to 4000 Hz, less its mean (so loudness does not
    /// count): the shape a vowel is matched by.
    pub fn bands(&self, envelope: &Envelope) -> [f32; BANDS] {
        let mut sums = [0.0f32; BANDS];
        let mut counts = [0usize; BANDS];
        let (low, high) = (BAND_LOW.ln(), BAND_HIGH.ln());
        for (f, db) in self.freqs.iter().zip(&envelope.db) {
            let at = (f.ln() - low) / (high - low);
            if (0.0..1.0).contains(&at) {
                let band = (at * BANDS as f32) as usize;
                sums[band] += db;
                counts[band] += 1;
            }
        }
        let mut bands = [0.0f32; BANDS];
        for ((band, sum), count) in bands.iter_mut().zip(sums).zip(counts) {
            *band = if count > 0 { sum / count as f32 } else { 0.0 };
        }
        let mean = bands.iter().sum::<f32>() / BANDS as f32;
        bands.map(|b| b - mean)
    }

    /// The formants of `window`; `None` for silence or a frame whose
    /// envelope shows no first formant.
    pub fn read(&self, window: &[f32]) -> Option<Formants> {
        let envelope = self.envelope(window)?;
        let db = &envelope.db;
        let peaks: Vec<f32> = (1..db.len() - 1)
            .filter(|&i| db[i] > db[i - 1] && db[i] >= db[i + 1])
            .map(|i| {
                // Parabolic interpolation of the peak.
                let (l, c, r) = (db[i - 1], db[i], db[i + 1]);
                let denom = l - 2.0 * c + r;
                let shift = if denom.abs() > 1e-9 { (0.5 * (l - r) / denom).clamp(-0.5, 0.5) } else { 0.0 };
                self.freqs[i] + shift * ENVELOPE_STEP
            })
            .collect();
        let f1 = *peaks.iter().find(|f| (200.0..=1200.0).contains(*f))?;
        let f2 = peaks.iter().copied().find(|f| *f > f1 + 150.0 && (600.0..=3600.0).contains(f));
        Some(Formants { f1, f2, f0: envelope.f0 })
    }

    /// The pitch of `x` (decimated, before pre-emphasis) by normalised
    /// autocorrelation between 70 and 500 Hz; `None` when unvoiced.
    fn pitch(&self, x: &[f32]) -> Option<f32> {
        let rate = self.rate;
        let shortest = (rate / 500.0).floor() as usize;
        let longest = ((rate / 70.0).ceil() as usize).min(x.len() / 2);
        if shortest < 2 || longest <= shortest {
            return None;
        }
        let energy: f32 = x.iter().map(|v| v * v).sum();
        if energy.is_nan() || energy <= 1e-9 {
            return None;
        }
        let correlation = |lag: usize| -> f32 {
            let n = x.len() - lag;
            let (mut sum, mut e1, mut e2) = (0.0f32, 0.0f32, 0.0f32);
            for i in 0..n {
                sum += x[i] * x[i + lag];
                e1 += x[i] * x[i];
                e2 += x[i + lag] * x[i + lag];
            }
            sum / (e1 * e2).sqrt().max(1e-12)
        };
        let scores: Vec<f32> = (shortest..=longest).map(correlation).collect();
        let (best, score) = scores.iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1))?;
        if score < 0.5 {
            return None;
        }
        // The shortest lag nearly as good (not a multiple of the period).
        let best = scores.iter().position(|s| *s >= 0.9 * score).unwrap_or(best);
        Some(rate / (shortest + best) as f32)
    }
}

/// What each vowel's envelope looks like in one voice: a template of
/// [`BANDS`] values per vowel (`a i u e o`). A frame's vowel shares come
/// from how close its envelope is to each template. The default templates
/// were measured on the sample character's voice; a profile measured on
/// the voice at hand ([`VowelProfile::calibrate`]) fits it best, and
/// synthetic vowels at the table's formants ([`VowelProfile::synthetic`])
/// fit a breathy designed voice worst.
#[derive(Debug, Clone, PartialEq)]
pub struct VowelProfile {
    pub templates: [[f32; BANDS]; VOWEL_COUNT],
    /// How far (dB, RMS over the bands) from a template a frame may be for
    /// one standard deviation of the match.
    pub spread: f32,
}

/// The template spread of a profile: how sharply frames choose a vowel.
const TEMPLATE_SPREAD: f32 = 2.5;

/// Templates measured (with [`VowelProfile::calibrate`]) on the sample
/// character's Qwen3-TTS voice (a young woman, soft and breathy) holding
/// 아, 이, 우, 에, 오: closer to a designed voice than synthetic vowels,
/// until the voice's own are measured (docs/design/live.md, section 4).
const MEASURED: [[f32; BANDS]; VOWEL_COUNT] = [
    [6.0, 5.4, 4.9, 4.2, 3.7, 3.5, 3.8, 4.2, 3.7, 2.5, 1.5, 3.3, 2.4, -7.6, -13.5, -15.3, -10.6, -3.6],
    [25.4, 16.9, 12.1, 8.1, 4.3, 1.2, -1.6, -4.3, -6.5, -8.9, -11.0, -12.8, -13.9, -13.6, -11.1, -3.0, 10.4, 9.5],
    [22.9, 18.7, 15.8, 11.4, 7.9, 5.5, 4.3, 4.1, 5.3, 4.6, -2.5, -8.5, -12.7, -15.8, -17.4, -15.9, -11.6, -17.8],
    [10.6, 11.6, 12.2, 10.5, 9.2, 5.8, 1.4, -2.8, -6.3, -9.3, -11.9, -13.4, -13.8, -12.0, -6.1, 6.4, 4.8, 2.7],
    [23.9, 17.7, 13.7, 10.4, 7.9, 6.4, 6.3, 8.1, 10.4, 5.7, -3.9, -9.7, -13.9, -15.6, -17.5, -18.4, -13.9, -12.7],
];

impl Default for VowelProfile {
    /// The templates measured on the sample voice.
    fn default() -> Self {
        Self { templates: MEASURED, spread: TEMPLATE_SPREAD }
    }
}

impl VowelProfile {
    /// Templates from synthetic vowels (a pulse train at 260 Hz through
    /// the table's formants), read by `reader`.
    pub fn synthetic(sample_rate: u32) -> Self {
        let reader = FormantReader::new(sample_rate);
        let clips: Vec<(char, Vec<f32>)> = VOWELS
            .iter()
            .map(|(vowel, ..)| {
                let [f1, f2] = centre(*vowel);
                let formants = [(f1, 90.0), (f2, 110.0), (3100.0, 180.0), (4100.0, 250.0)];
                (*vowel, synthetic_vowel(sample_rate, 260.0, &formants, 0.3, 0.05))
            })
            .collect();
        let refs: Vec<(char, &[f32])> = clips.iter().map(|(v, c)| (*v, c.as_slice())).collect();
        Self::measure(&reader, sample_rate, &refs)
            .unwrap_or(Self { templates: [[0.0; BANDS]; VOWEL_COUNT], spread: TEMPLATE_SPREAD })
    }

    /// Templates measured on clips of the voice holding each vowel (`a i u
    /// e o`, in any order): the median envelope of each clip's loud
    /// frames. `None` unless every vowel has a clip with enough voice.
    pub fn calibrate(sample_rate: u32, clips: &[(char, &[f32])]) -> Option<Self> {
        Self::measure(&FormantReader::new(sample_rate), sample_rate, clips)
    }

    fn measure(reader: &FormantReader, sample_rate: u32, clips: &[(char, &[f32])]) -> Option<Self> {
        let window = (0.03 * sample_rate as f32) as usize;
        let hop = (0.01 * sample_rate as f32) as usize;
        let mut templates = [[0.0; BANDS]; VOWEL_COUNT];
        for (k, (vowel, ..)) in VOWELS.iter().enumerate() {
            let (_, clip) = clips.iter().find(|(v, _)| v == vowel)?;
            let peak = clip.iter().fold(0.0f32, |m, s| m.max(s.abs()));
            let mut frames: Vec<[f32; BANDS]> = Vec::new();
            let mut end = window;
            while end <= clip.len() {
                let w = &clip[end - window..end];
                let rms = (w.iter().map(|s| s * s).sum::<f32>() / window as f32).sqrt();
                // The loud, steady part of the clip.
                if rms > 0.15 * peak
                    && let Some(envelope) = reader.envelope(w)
                {
                    frames.push(reader.bands(&envelope));
                }
                end += hop;
            }
            if frames.len() < 5 {
                return None;
            }
            for (band, slot) in templates[k].iter_mut().enumerate() {
                let mut values: Vec<f32> = frames.iter().map(|f| f[band]).collect();
                values.sort_by(f32::total_cmp);
                *slot = values[values.len() / 2];
            }
        }
        Some(Self { templates, spread: TEMPLATE_SPREAD })
    }

    /// The vowel shares for a frame's bands: a Gaussian of each
    /// template's distance, relative to the closest, normalised.
    pub fn weights(&self, bands: &[f32; BANDS]) -> [f32; VOWEL_COUNT] {
        let distances = self
            .templates
            .map(|t| (t.iter().zip(bands).map(|(a, b)| (a - b) * (a - b)).sum::<f32>() / BANDS as f32).sqrt());
        let nearest = distances.iter().copied().fold(f32::INFINITY, f32::min);
        let spread = self.spread.max(0.1);
        let weights = distances.map(|d| (-(d * d - nearest * nearest) / (2.0 * spread * spread)).exp());
        let sum: f32 = weights.iter().sum();
        if !sum.is_finite() || sum <= 0.0 {
            let mut e = [0.0; VOWEL_COUNT];
            e[3] = 1.0;
            return e;
        }
        weights.map(|w| w / sum)
    }
}

/// A synthetic vowel: a glottal pulse train at `f0` (falling 12 dB per
/// octave) through two-pole resonators at `formants` (Hz, bandwidth),
/// `seconds` long at an RMS of `rms`.
pub fn synthetic_vowel(sample_rate: u32, f0: f32, formants: &[(f32, f32)], seconds: f32, rms: f32) -> Vec<f32> {
    let rate = sample_rate as f32;
    let n = (seconds * rate) as usize;
    if n == 0 {
        return Vec::new();
    }
    let period = rate / f0.max(1.0);
    let mut signal = Vec::with_capacity(n);
    let (mut s1, mut s2) = (0.0f32, 0.0f32);
    let mut next = 0.0f32;
    for i in 0..n {
        let pulse = if i as f32 >= next {
            next += period;
            1.0
        } else {
            0.0
        };
        s1 = 0.97 * s1 + pulse;
        s2 = 0.97 * s2 + s1;
        signal.push(s2);
    }
    let mean = signal.iter().sum::<f32>() / n as f32;
    signal.iter_mut().for_each(|s| *s -= mean);
    for &(f, bw) in formants {
        let r = (-std::f32::consts::PI * bw / rate).exp();
        let theta = 2.0 * std::f32::consts::PI * f / rate;
        let (a1, a2) = (2.0 * r * theta.cos(), -r * r);
        let (mut y1, mut y2) = (0.0f32, 0.0f32);
        for s in signal.iter_mut() {
            let y = *s + a1 * y1 + a2 * y2;
            y2 = y1;
            y1 = y;
            *s = y;
        }
    }
    let now = (signal.iter().map(|s| s * s).sum::<f32>() / n as f32).sqrt();
    if now > 0.0 {
        signal.iter_mut().for_each(|s| *s *= rms / now);
    }
    signal
}

/// Levinson-Durbin: the predictor `A(z) = 1 + Σ a_k z^-k` for the
/// autocorrelation `r`; `None` if it is not stable.
fn levinson(r: &[f64; LPC_ORDER + 1]) -> Option<[f32; LPC_ORDER + 1]> {
    let mut a = [0.0f64; LPC_ORDER + 1];
    a[0] = 1.0;
    let mut err = r[0];
    for i in 1..=LPC_ORDER {
        let mut acc = r[i];
        for j in 1..i {
            acc += a[j] * r[i - j];
        }
        let k = -acc / err;
        if !k.is_finite() || k.abs() >= 1.0 {
            return None;
        }
        let prev = a;
        for j in 1..i {
            a[j] = prev[j] + k * prev[i - j];
        }
        a[i] = k;
        err *= 1.0 - k * k;
        if err.is_nan() || err <= 0.0 {
            return None;
        }
    }
    Some(a.map(|v| v as f32))
}

/// Turns a stream of voice samples into mouth frames, one per hop, as the
/// samples arrive: the state carries over between pieces, so a sentence
/// split into pieces gives the frames it gives whole.
#[derive(Debug, Clone)]
pub struct Analyzer {
    options: LipSyncOptions,
    /// Seconds per hop.
    dt: f32,
    hop: usize,
    /// The last `window` samples (zeros before the first).
    history: Vec<f32>,
    /// Samples of the hop being filled.
    pending: Vec<f32>,
    /// Position of the next frame's first sample.
    pos: u64,
    open: f32,
    weights: [f32; VOWEL_COUNT],
    /// The voice's recent peak, dBFS.
    peak_db: f32,
    reader: FormantReader,
    profile: VowelProfile,
}

impl Analyzer {
    pub fn new(sample_rate: u32, options: LipSyncOptions) -> Self {
        let rate = sample_rate.max(1) as f32;
        let hop = ((options.hop * rate).round() as usize).max(1);
        let window = ((options.window * rate).round() as usize).max(hop);
        Self {
            options,
            dt: hop as f32 / rate,
            hop,
            history: vec![0.0; window],
            pending: Vec::with_capacity(hop),
            pos: 0,
            open: 0.0,
            weights: [0.0; VOWEL_COUNT],
            peak_db: options.floor_db + options.range_db,
            reader: FormantReader::new(sample_rate),
            profile: VowelProfile::default(),
        }
    }

    /// Matches vowels against `profile` (one measured on the voice).
    pub fn set_profile(&mut self, profile: VowelProfile) {
        self.profile = profile;
    }

    pub fn profile(&self) -> &VowelProfile {
        &self.profile
    }

    /// Samples per frame.
    pub fn hop(&self) -> usize {
        self.hop
    }

    /// Position of the next frame.
    pub fn position(&self) -> u64 {
        self.pos
    }

    /// Position after the last sample pushed (the next frame's start plus
    /// the samples of it already in): where the next push continues.
    pub fn end_position(&self) -> u64 {
        self.pos + self.pending.len() as u64
    }

    /// Starts over at `pos` with a closed mouth (after a cut).
    pub fn reset(&mut self, pos: u64) {
        self.history.fill(0.0);
        self.pending.clear();
        self.pos = pos;
        self.open = 0.0;
        self.weights = [0.0; VOWEL_COUNT];
        self.peak_db = self.options.floor_db + self.options.range_db;
    }

    /// The frames `samples` complete (they follow the samples pushed
    /// before, at consecutive positions).
    pub fn push(&mut self, samples: &[f32]) -> Vec<MouthFrame> {
        let mut frames = Vec::with_capacity((self.pending.len() + samples.len()) / self.hop);
        let mut rest = samples;
        while !rest.is_empty() {
            let take = (self.hop - self.pending.len()).min(rest.len());
            self.pending.extend_from_slice(&rest[..take]);
            rest = &rest[take..];
            if self.pending.len() == self.hop {
                frames.push(self.frame());
            }
        }
        frames
    }

    /// The last, partial frame, padded with silence (the end of the
    /// speech); nothing if the samples ended on a frame boundary. The next
    /// samples start a new frame at the following position.
    pub fn flush(&mut self) -> Option<MouthFrame> {
        if self.pending.is_empty() {
            return None;
        }
        let real = self.pending.len();
        self.pending.resize(self.hop, 0.0);
        let frame = self.frame();
        // Positions count samples, not frames.
        self.pos -= (self.hop - real) as u64;
        Some(frame)
    }

    fn frame(&mut self) -> MouthFrame {
        self.history.drain(..self.hop);
        self.history.extend_from_slice(&self.pending);
        self.pending.clear();
        let window = &self.history;
        let o = &self.options;
        // Loudness over the last two hops: quick to follow syllables.
        let recent = &window[window.len().saturating_sub(2 * self.hop)..];
        let rms = (recent.iter().map(|s| s * s).sum::<f32>() / recent.len().max(1) as f32).sqrt();
        let db = if rms > 0.0 && rms.is_finite() { 20.0 * rms.log10() } else { f32::NEG_INFINITY };
        let lowest_peak = o.floor_db + o.range_db;
        self.peak_db = (self.peak_db - o.peak_fall * self.dt).max(db).max(lowest_peak);
        let level = if db < o.floor_db { 0.0 } else { level(rms, self.peak_db - o.range_db, self.peak_db) };
        let crossings =
            window.windows(2).filter(|w| (w[0] >= 0.0) != (w[1] >= 0.0)).count() as f32 / window.len().max(2) as f32;
        let noisy = crossings > NOISY_CROSSINGS;
        let dt = self.dt;
        let target = if level <= 0.0 {
            [0.0; VOWEL_COUNT]
        } else {
            match (noisy, self.reader.envelope(window)) {
                (false, Some(envelope)) => self.profile.weights(&self.reader.bands(&envelope)),
                // A fricative or an unreadable frame keeps the vowel it
                // follows (or a neutral half-open `e`).
                _ => {
                    let sum: f32 = self.weights.iter().sum();
                    if sum > 1e-3 {
                        self.weights.map(|w| w / sum)
                    } else {
                        let mut e = [0.0; VOWEL_COUNT];
                        e[3] = 1.0;
                        e
                    }
                }
            }
        };
        let speaking = target.iter().sum::<f32>() > 0.0;
        let shape_rate = smoothing(dt, if speaking { o.shape_time } else { o.release });
        for (w, t) in self.weights.iter_mut().zip(target) {
            *w += (t - *w) * shape_rate;
        }
        let open_target = level * pose(&target)[0] * if noisy { 0.5 } else { 1.0 };
        let rate = smoothing(dt, if open_target > self.open { o.attack } else { o.release });
        self.open += (open_target - self.open) * rate;
        if open_target == 0.0 && self.open < 0.01 {
            // Closed as far as anyone can see.
            self.open = 0.0;
        }
        let [_, form, width] = pose(&self.weights);
        let frame = MouthFrame { pos: self.pos, open: self.open, form, width, level, weights: self.weights };
        self.pos += self.hop as u64;
        frame
    }
}

/// The share of the way to its target a value moves in `dt` seconds with
/// time constant `tau`.
fn smoothing(dt: f32, tau: f32) -> f32 {
    if tau <= 0.0 { 1.0 } else { 1.0 - (-dt / tau).exp() }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub const RATE: u32 = 24_000;

    /// An analyzer matching against the synthetic templates (the test
    /// vowels are synthetic too).
    fn synthetic_analyzer() -> Analyzer {
        let mut analyzer = Analyzer::new(RATE, LipSyncOptions::default());
        analyzer.set_profile(VowelProfile::synthetic(RATE));
        analyzer
    }

    /// A synthetic vowel at the test rate.
    pub fn vowel(f0: f32, formants: &[(f32, f32)], seconds: f32, rms: f32) -> Vec<f32> {
        synthetic_vowel(RATE, f0, formants, seconds, rms)
    }

    /// The formants of a vowel (F1, F2) with fixed F3, F4 and bandwidths.
    pub fn formants_of(f1: f32, f2: f32) -> Vec<(f32, f32)> {
        vec![(f1, 80.0), (f2, 100.0), (2950.0, 150.0), (3900.0, 200.0)]
    }

    fn dominant(frames: &[MouthFrame]) -> char {
        let mut votes = [0usize; VOWEL_COUNT];
        for frame in frames {
            if let Some(v) = frame.vowel() {
                votes[VOWELS.iter().position(|x| x.0 == v).unwrap()] += 1;
            }
        }
        let best = votes.iter().enumerate().max_by_key(|(_, n)| **n).unwrap().0;
        VOWELS[best].0
    }

    #[test]
    fn formants_of_synthetic_vowels_are_found() {
        let reader = FormantReader::new(RATE);
        for (f1, f2) in [(880.0, 1450.0), (340.0, 2800.0), (390.0, 1350.0), (530.0, 2350.0), (500.0, 950.0)] {
            for f0 in [180.0, 240.0] {
                let signal = vowel(f0, &formants_of(f1, f2), 0.2, 0.05);
                let window = &signal[2400..2400 + 720];
                let found = reader.read(window).unwrap_or_else(|| panic!("no formants for {f1}/{f2} at {f0}"));
                // A high voice's harmonics pull a low F1 (linear
                // prediction's known bias); the vowel still reads by F2.
                let err1 = (found.f1 / f1 - 1.0).abs();
                assert!(err1 < if f1 < 450.0 { 0.25 } else { 0.15 }, "F1 {} for {f1} (F0 {f0})", found.f1);
                let f2_found = found.f2.unwrap_or_else(|| panic!("no F2 for {f1}/{f2} at {f0}: {found:?}"));
                assert!((f2_found / f2 - 1.0).abs() < 0.12, "F2 {f2_found} for {f2} (F0 {f0})");
            }
        }
    }

    #[test]
    fn synthetic_vowels_shape_the_mouth_as_the_rig_table_says() {
        let cases = [
            ('a', 880.0, 1450.0),
            ('i', 340.0, 2800.0),
            ('u', 390.0, 1350.0),
            ('e', 530.0, 2350.0),
            ('o', 500.0, 950.0),
        ];
        for (expected, f1, f2) in cases {
            // Off-centre by 8 % too: a voice is never the table.
            for shift in [1.0, 0.92, 1.08] {
                let signal = vowel(220.0, &formants_of(f1 * shift, f2 * shift), 0.4, 0.06);
                let mut analyzer = synthetic_analyzer();
                let frames = analyzer.push(&signal);
                assert_eq!(frames.len(), 40);
                let steady = &frames[10..];
                assert_eq!(dominant(steady), expected, "{f1}/{f2} × {shift}");
                let last = frames.last().unwrap();
                let (_, open, form, width) = VOWELS.iter().find(|v| v.0 == expected).copied().unwrap();
                if shift == 1.0 {
                    assert!((last.open - open).abs() < 0.2, "{expected}: open {} vs {open}", last.open);
                    assert!((last.form - form).abs() < 0.2, "{expected}: form {} vs {form}", last.form);
                    assert!((last.width - width).abs() < 0.25, "{expected}: width {} vs {width}", last.width);
                }
            }
        }
    }

    #[test]
    fn silence_closes_the_mouth_and_loudness_opens_it() {
        let mut analyzer = synthetic_analyzer();
        let frames = analyzer.push(&vec![0.0; 2400]);
        assert!(frames.iter().all(|f| f.open == 0.0 && f.level == 0.0 && f.weights == [0.0; 5]));
        // Loud `a`, then quiet `a`: the quiet one opens less.
        let loud = vowel(220.0, &formants_of(880.0, 1450.0), 0.3, 0.1);
        let quiet = vowel(220.0, &formants_of(880.0, 1450.0), 0.3, 0.008);
        let open_loud = analyzer.push(&loud).last().unwrap().open;
        analyzer.reset(0);
        let open_quiet = analyzer.push(&quiet).last().unwrap().open;
        assert!(open_loud > 0.8, "{open_loud}");
        assert!(open_quiet < open_loud * 0.6 && open_quiet > 0.05, "{open_quiet} vs {open_loud}");
        // Then silence: it closes within a few release times.
        let after = analyzer.push(&vec![0.0; 7200]);
        assert!(after[4].open < open_quiet && after[4].open > 0.0, "{}", after[4].open);
        assert_eq!(after.last().unwrap().open, 0.0);
        assert!(after.last().unwrap().weights.iter().sum::<f32>() < 0.01, "the shape rests too");
    }

    #[test]
    fn the_mouth_opens_faster_than_it_closes() {
        let mut analyzer = synthetic_analyzer();
        let tone = vowel(220.0, &formants_of(880.0, 1450.0), 0.5, 0.1);
        let rise = analyzer.push(&tone);
        let top = rise.last().unwrap().open;
        let to_half_up = rise.iter().position(|f| f.open > top / 2.0).unwrap();
        let fall = analyzer.push(&vec![0.0; 12_000]);
        let to_half_down = fall.iter().position(|f| f.open < top / 2.0).unwrap();
        assert!(to_half_up < to_half_down, "up in {to_half_up} frames, down in {to_half_down}");
        assert!(to_half_up <= 4 && to_half_down <= 10, "{to_half_up} / {to_half_down}");
    }

    #[test]
    fn pieces_give_the_frames_of_the_whole() {
        let signal = vowel(200.0, &formants_of(530.0, 2350.0), 0.3, 0.05);
        let mut whole = synthetic_analyzer();
        let mut expected = whole.push(&signal);
        expected.extend(whole.flush());
        let mut pieces = synthetic_analyzer();
        let mut got = Vec::new();
        for piece in signal.chunks(7_681) {
            got.extend(pieces.push(piece));
        }
        got.extend(pieces.flush());
        assert_eq!(got, expected);
        // Positions are consecutive hops; the flushed tail is partial and
        // the next samples continue at the real end.
        assert!(got.windows(2).all(|w| w[1].pos == w[0].pos + 240));
        assert_eq!(pieces.position(), signal.len() as u64);
    }

    #[test]
    fn weights_level_and_poses() {
        assert_eq!(level(0.0, -48.0, -20.0), 0.0);
        assert_eq!(level(1.0, -48.0, -20.0), 1.0);
        assert!((level(10f32.powf(-34.0 / 20.0), -48.0, -20.0) - 0.5).abs() < 1e-4);
        assert_eq!(level(f32::NAN, -48.0, -20.0), 0.0);
        let w = vowel_weights(880.0, Some(1450.0), 1.0);
        assert!(w[0] > 0.9 && (w.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert_eq!(vowel_weights(f32::NAN, None, 1.0).iter().sum::<f32>(), 1.0);
        // A man's `a` read with his scale.
        assert!(vowel_weights(750.0, Some(1230.0), 0.85)[0] > 0.8);
        let mut one = [0.0; VOWEL_COUNT];
        one[1] = 1.0;
        assert_eq!(pose(&one), [0.3, 0.5, 0.7]);
        assert_eq!(pose(&[0.0; VOWEL_COUNT]), [0.0; 3]);
    }
}

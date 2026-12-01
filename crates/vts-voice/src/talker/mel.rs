// Ported from Qwen3-TTS (Apache-2.0):
// qwen_tts/core/models/modeling_qwen3_tts.py (mel_spectrogram,
// dynamic_range_compression_torch).
// Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team.
//
// hz_to_mel, mel_to_hz and mel_filters are ported from librosa
// (librosa/core/convert.py: hz_to_mel, mel_to_hz; librosa/filters.py: mel):
// Copyright (c) 2013--2026, librosa development team.
// Permission to use, copy, modify, and/or distribute this software for any
// purpose with or without fee is hereby granted, provided that the above
// copyright notice and this permission notice appear in all copies.
// The full ISC license, with its warranty disclaimer, is in
// third_party/licenses/librosa-LICENSE.txt.

//! The log-mel spectrogram the speaker encoder reads.
//!
//! Ported from `mel_spectrogram` and `dynamic_range_compression_torch` in
//! `qwen_tts/core/models/modeling_qwen3_tts.py` (Qwen3-TTS, Apache-2.0), with
//! the filter bank of `librosa.filters.mel` (Slaney mel scale, Slaney area
//! normalisation) that it calls.

/// Parameters of [`log_mel`]; [`MelConfig::SPEAKER`] is what
/// `extract_speaker_embedding` uses.
#[derive(Debug, Clone, Copy)]
pub struct MelConfig {
    pub sample_rate: u32,
    pub n_fft: usize,
    pub hop: usize,
    pub win: usize,
    pub n_mels: usize,
    pub fmin: f64,
    pub fmax: f64,
}

impl MelConfig {
    /// 24 kHz, 1024-point FFT, hop 256, 128 bands from 0 to 12 kHz.
    pub const SPEAKER: MelConfig =
        MelConfig { sample_rate: 24000, n_fft: 1024, hop: 256, win: 1024, n_mels: 128, fmin: 0.0, fmax: 12000.0 };
}

/// The fewest samples that give `frames` frames (at least one).
pub fn min_samples(cfg: &MelConfig, frames: usize) -> usize {
    let pad = (cfg.n_fft - cfg.hop) / 2;
    (cfg.n_fft + cfg.hop * frames.max(1).saturating_sub(1)).saturating_sub(2 * pad)
}

/// `log(max(mel, 1e-5))`, `frames × n_mels` row-major, for mono samples in
/// [-1, 1]. The signal is reflect-padded by `(n_fft - hop) / 2` on each side
/// and framed without centring, as the reference does.
pub fn log_mel(samples: &[f32], cfg: &MelConfig) -> (Vec<f32>, usize) {
    let pad = (cfg.n_fft - cfg.hop) / 2;
    let padded = reflect_pad(samples, pad);
    let frames = if padded.len() >= cfg.n_fft { (padded.len() - cfg.n_fft) / cfg.hop + 1 } else { 0 };
    let bins = cfg.n_fft / 2 + 1;
    let filters = mel_filters(cfg);
    let window = hann(cfg.win);
    let win_offset = (cfg.n_fft - cfg.win) / 2;
    let fft = Fft::new(cfg.n_fft);

    let mut out = vec![0f32; frames * cfg.n_mels];
    let mut re = vec![0f32; cfg.n_fft];
    let mut im = vec![0f32; cfg.n_fft];
    let mut mag = vec![0f32; bins];
    for f in 0..frames {
        let frame = &padded[f * cfg.hop..f * cfg.hop + cfg.n_fft];
        re.iter_mut().for_each(|v| *v = 0.0);
        im.iter_mut().for_each(|v| *v = 0.0);
        for (i, w) in window.iter().enumerate() {
            re[win_offset + i] = frame[win_offset + i] * w;
        }
        fft.forward(&mut re, &mut im);
        for k in 0..bins {
            mag[k] = (re[k] * re[k] + im[k] * im[k] + 1e-9).sqrt();
        }
        for m in 0..cfg.n_mels {
            let row = &filters[m * bins..(m + 1) * bins];
            let e: f32 = row.iter().zip(&mag).map(|(a, b)| a * b).sum();
            out[f * cfg.n_mels + m] = e.max(1e-5).ln();
        }
    }
    (out, frames)
}

/// `torch.nn.functional.pad(mode="reflect")` on both ends. torch needs
/// `pad < x.len()`; past that the reflection folds back and forth, and a
/// single sample (which has nothing to reflect) is repeated.
fn reflect_pad(x: &[f32], pad: usize) -> Vec<f32> {
    let n = x.len();
    match n {
        0 => return vec![0.0; 2 * pad],
        1 => return vec![x[0]; 1 + 2 * pad],
        _ => {}
    }
    let at = |i: isize| -> f32 {
        // Reflect without repeating the edge sample; fold until inside.
        let period = 2 * (n as isize - 1).max(1);
        let mut j = i.rem_euclid(period);
        if j >= n as isize {
            j = period - j;
        }
        x[j as usize]
    };
    (-(pad as isize)..(n + pad) as isize).map(at).collect()
}

/// The periodic Hann window of `torch.hann_window`.
fn hann(n: usize) -> Vec<f32> {
    (0..n).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos()) as f32).collect()
}

fn hz_to_mel(f: f64) -> f64 {
    // Slaney: linear below 1 kHz, logarithmic above.
    let (f_sp, min_log_hz) = (200.0 / 3.0, 1000.0);
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4f64.ln() / 27.0;
    if f >= min_log_hz { min_log_mel + (f / min_log_hz).ln() / logstep } else { f / f_sp }
}

fn mel_to_hz(m: f64) -> f64 {
    let (f_sp, min_log_hz) = (200.0 / 3.0, 1000.0);
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4f64.ln() / 27.0;
    if m >= min_log_mel { min_log_hz * (logstep * (m - min_log_mel)).exp() } else { f_sp * m }
}

/// `librosa.filters.mel(sr, n_fft, n_mels, fmin, fmax)` with the defaults
/// (`htk=False`, `norm="slaney"`): `n_mels × (n_fft / 2 + 1)` row-major.
pub fn mel_filters(cfg: &MelConfig) -> Vec<f32> {
    let bins = cfg.n_fft / 2 + 1;
    let sr = f64::from(cfg.sample_rate);
    let fft_freqs: Vec<f64> = (0..bins).map(|k| k as f64 * sr / cfg.n_fft as f64).collect();
    let (lo, hi) = (hz_to_mel(cfg.fmin), hz_to_mel(cfg.fmax));
    let mel_f: Vec<f64> =
        (0..cfg.n_mels + 2).map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (cfg.n_mels + 1) as f64)).collect();
    let mut w = vec![0f32; cfg.n_mels * bins];
    for m in 0..cfg.n_mels {
        let (f0, f1, f2) = (mel_f[m], mel_f[m + 1], mel_f[m + 2]);
        let enorm = 2.0 / (f2 - f0);
        for (k, &f) in fft_freqs.iter().enumerate() {
            let lower = (f - f0) / (f1 - f0);
            let upper = (f2 - f) / (f2 - f1);
            w[m * bins + k] = (lower.min(upper).max(0.0) * enorm) as f32;
        }
    }
    w
}

/// An in-place radix-2 complex FFT for a power-of-two size.
struct Fft {
    n: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Fft {
    fn new(n: usize) -> Self {
        assert!(n.is_power_of_two(), "FFT size must be a power of two");
        let angle = |k: usize| -2.0 * std::f64::consts::PI * k as f64 / n as f64;
        Self {
            n,
            cos: (0..n / 2).map(|k| angle(k).cos() as f32).collect(),
            sin: (0..n / 2).map(|k| angle(k).sin() as f32).collect(),
        }
    }

    fn forward(&self, re: &mut [f32], im: &mut [f32]) {
        let n = self.n;
        let bits = n.trailing_zeros();
        for i in 0..n {
            let j = i.reverse_bits() >> (usize::BITS - bits);
            if j > i {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= n {
            let step = n / len;
            for start in (0..n).step_by(len) {
                for k in 0..len / 2 {
                    let (wr, wi) = (self.cos[k * step], self.sin[k * step]);
                    let (a, b) = (start + k, start + k + len / 2);
                    let tr = re[b] * wr - im[b] * wi;
                    let ti = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            len *= 2;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_matches_a_direct_dft() {
        let n = 64;
        let x: Vec<f32> = (0..n).map(|i| ((i * 7 % 13) as f32 - 6.0) / 6.0).collect();
        let (mut re, mut im) = (x.clone(), vec![0f32; n]);
        Fft::new(n).forward(&mut re, &mut im);
        for k in 0..n {
            let (mut r, mut i) = (0f64, 0f64);
            for (t, v) in x.iter().enumerate() {
                let a = -2.0 * std::f64::consts::PI * (k * t) as f64 / n as f64;
                r += f64::from(*v) * a.cos();
                i += f64::from(*v) * a.sin();
            }
            assert!((f64::from(re[k]) - r).abs() < 1e-4 && (f64::from(im[k]) - i).abs() < 1e-4, "bin {k}");
        }
    }

    #[test]
    fn reflect_pad_mirrors_without_the_edge() {
        assert_eq!(reflect_pad(&[1.0, 2.0, 3.0, 4.0], 2), vec![3.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 2.0]);
        // Too short to mirror: no index past the end.
        assert_eq!(reflect_pad(&[0.5], 2), vec![0.5; 5]);
        assert_eq!(reflect_pad(&[1.0, 2.0], 3), vec![2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0]);
        let cfg = MelConfig::SPEAKER;
        assert_eq!(log_mel(&[0.25], &cfg).1, 0);
        // min_samples is exact: one fewer sample gives one frame fewer.
        for frames in [1, 2, 5] {
            let n = min_samples(&cfg, frames);
            assert_eq!(log_mel(&vec![0.1; n], &cfg).1, frames);
            assert_eq!(log_mel(&vec![0.1; n - 1], &cfg).1, frames - 1);
        }
    }

    #[test]
    fn slaney_mel_scale_round_trips() {
        for f in [0.0, 500.0, 1000.0, 4000.0, 12000.0] {
            assert!((mel_to_hz(hz_to_mel(f)) - f).abs() < 1e-6);
        }
        assert!((hz_to_mel(1000.0) - 15.0).abs() < 1e-12);
    }

    #[test]
    fn a_tone_lights_its_band() {
        let cfg = MelConfig::SPEAKER;
        let tone: Vec<f32> =
            (0..24000).map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 24000.0).sin() * 0.5).collect();
        let (mel, frames) = log_mel(&tone, &cfg);
        assert_eq!(frames, (24000 + 2 * 384 - 1024) / 256 + 1);
        let row = &mel[10 * cfg.n_mels..11 * cfg.n_mels];
        let peak = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap_or(0);
        let filters = mel_filters(&cfg);
        let bin = (440.0 * 1024.0 / 24000.0_f64).round() as usize;
        assert!(filters[peak * 513 + bin] > 0.0, "band {peak} does not cover 440 Hz");
    }
}

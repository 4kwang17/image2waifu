//! Rational-ratio resampling by band-limited (Kaiser-windowed sinc)
//! interpolation, in one go or streamed chunk by chunk
//! (`docs/design/stt.md`, "Audio input").
//!
//! Output sample `n` lies at input time `τ = n·M/L` (the rates divided by
//! their greatest common divisor), so output and input stay aligned with no
//! delay to correct for. It is the sum of the input samples within
//! `ZERO_CROSSINGS` lobes of `τ`, weighted by a sinc whose cutoff is just
//! under the lower Nyquist frequency (anti-aliasing when going down). `τ`'s
//! fractional part takes one of `L` values, so the weights are a table of
//! `L` phases, each normalised to unit gain at DC. Past [`MAX_PHASES`] (an
//! odd rate such as 44 101 Hz has `L` = 16 000) the table holds that many
//! evenly spaced phases and the weights between two of them are
//! interpolated linearly, which keeps the table small at no audible cost.

/// Lobes of the sinc on each side.
const ZERO_CROSSINGS: f64 = 24.0;
/// The cutoff as a fraction of the lower Nyquist frequency.
const ROLLOFF: f64 = 0.92;
/// Kaiser window shape (about 85 dB of stopband).
const KAISER_BETA: f64 = 8.6;
/// The most phases tabulated; every common rate needs fewer (44.1 kHz to
/// 16 kHz: 160; 11.025 kHz: 640).
pub const MAX_PHASES: usize = 1024;

/// A streaming resampler from one fixed rate to another.
#[derive(Debug, Clone)]
pub struct Resampler {
    from: u32,
    to: u32,
    up: u64,
    down: u64,
    /// Input samples on each side of `τ` a phase reads.
    half: usize,
    taps: usize,
    /// Tabulated phases: `up`, exact, or [`MAX_PHASES`], interpolated.
    phases: usize,
    /// `[phases (+ 1 when interpolated)][taps]`: row `k` is for a fractional
    /// part of `k / phases`.
    table: Vec<f32>,
    /// Pending input; `buf[0]` is input sample `buf_start` (negative indices
    /// are the silence before the first sample).
    buf: Vec<f32>,
    buf_start: i64,
    /// Input samples received.
    received: u64,
    /// The next output sample's index.
    next: u64,
}

impl Resampler {
    /// # Panics
    ///
    /// If a rate is 0 (check rates from files and devices with
    /// [`super::check_rate`]).
    pub fn new(from: u32, to: u32) -> Self {
        assert!(from > 0 && to > 0, "sample rates must be positive");
        let g = gcd(u64::from(from), u64::from(to));
        let (up, down) = (u64::from(to) / g, u64::from(from) / g);
        let cutoff = ROLLOFF * (up as f64 / down as f64).min(1.0);
        let reach = ZERO_CROSSINGS / cutoff;
        let half = reach.ceil() as usize;
        let taps = 2 * half + 1;
        let phases = (up as usize).min(MAX_PHASES);
        let rows = if phases as u64 == up { phases } else { phases + 1 };
        let mut table = vec![0f32; if up == down { 0 } else { rows * taps }];
        if up != down {
            for p in 0..rows {
                let frac = p as f64 / phases as f64;
                let row = &mut table[p * taps..(p + 1) * taps];
                let mut weights = vec![0f64; taps];
                for (k, w) in weights.iter_mut().enumerate() {
                    // Input sample i - half + k, at distance `t` from τ = i + frac.
                    let t = frac + half as f64 - k as f64;
                    let x = t / reach;
                    if x.abs() <= 1.0 {
                        *w = cutoff * sinc(cutoff * t) * bessel_i0(KAISER_BETA * (1.0 - x * x).sqrt())
                            / bessel_i0(KAISER_BETA);
                    }
                }
                let sum: f64 = weights.iter().sum();
                for (r, w) in row.iter_mut().zip(&weights) {
                    *r = (w / sum) as f32;
                }
            }
        }
        Self {
            from,
            to,
            up,
            down,
            half,
            taps,
            phases,
            table,
            buf: vec![0.0; half],
            buf_start: -(half as i64),
            received: 0,
            next: 0,
        }
    }

    pub fn from_rate(&self) -> u32 {
        self.from
    }

    pub fn to_rate(&self) -> u32 {
        self.to
    }

    /// Appends the output that `input` makes available to `out`. The last
    /// `half` input samples wait for what follows them; [`flush`](Self::flush)
    /// ends the stream.
    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if self.up == self.down {
            out.extend_from_slice(input);
            return;
        }
        self.received += input.len() as u64;
        self.buf.extend_from_slice(input);
        self.drain(out, None);
    }

    /// Ends the stream: the remaining output, with silence after the input.
    /// The total output is `ceil(input · to / from)` samples.
    pub fn flush(&mut self, out: &mut Vec<f32>) {
        if self.up == self.down {
            return;
        }
        let total = (self.received * self.up).div_ceil(self.down);
        self.buf.extend(std::iter::repeat_n(0.0, self.taps + 1));
        self.drain(out, Some(total));
        self.buf = vec![0.0; self.half];
        self.buf_start = -(self.half as i64);
        self.received = 0;
        self.next = 0;
    }

    fn drain(&mut self, out: &mut Vec<f32>, limit: Option<u64>) {
        let end = self.buf_start + self.buf.len() as i64;
        while limit.is_none_or(|l| self.next < l) {
            let t = self.next * self.down;
            let (i, p) = ((t / self.up) as i64, (t % self.up) as usize);
            let first = i - self.half as i64;
            if first + self.taps as i64 > end {
                break;
            }
            let start = (first - self.buf_start) as usize;
            let window = &self.buf[start..start + self.taps];
            let row = |k: usize| &self.table[k * self.taps..(k + 1) * self.taps];
            let dot = |r: &[f32]| window.iter().zip(r).map(|(x, w)| x * w).sum::<f32>();
            if self.phases as u64 == self.up {
                out.push(dot(row(p)));
            } else {
                // Between tabulated phases `k` and `k + 1`.
                let at = p as f64 * self.phases as f64 / self.up as f64;
                let k = at.floor() as usize;
                let w = (at - k as f64) as f32;
                out.push(dot(row(k)) * (1.0 - w) + dot(row(k + 1)) * w);
            }
            self.next += 1;
        }
        // Keep what the next output reads.
        let t = self.next * self.down;
        let keep_from = (t / self.up) as i64 - self.half as i64;
        let drop = (keep_from - self.buf_start).clamp(0, self.buf.len() as i64) as usize;
        self.buf.drain(..drop);
        self.buf_start += drop as i64;
    }
}

/// `samples` at `from` Hz, resampled to `to` Hz.
pub fn resample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to {
        return samples.to_vec();
    }
    let mut r = Resampler::new(from, to);
    let mut out = Vec::with_capacity((samples.len() as u64 * u64::from(to) / u64::from(from)) as usize + 1);
    r.process(samples, &mut out);
    r.flush(&mut out);
    out
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    }
}

/// The modified Bessel function of the first kind, order 0 (its series).
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let q = x * x / 4.0;
    for k in 1..64 {
        term *= q / (k * k) as f64;
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(freq: f64, rate: u32, secs: f64) -> Vec<f32> {
        let n = (secs * f64::from(rate)) as usize;
        (0..n).map(|i| (2.0 * std::f64::consts::PI * freq * i as f64 / f64::from(rate)).sin() as f32 * 0.5).collect()
    }

    fn rms(x: &[f32]) -> f64 {
        (x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len().max(1) as f64).sqrt()
    }

    #[test]
    fn tones_in_band_pass_and_above_band_vanish() {
        for from in [48_000, 44_100, 24_000, 22_050] {
            let pass = resample(&tone(1000.0, from, 1.0), from, 16_000);
            assert_eq!(pass.len(), 16_000, "{from}");
            // The middle, away from the edges: amplitude 0.5 → RMS 0.3536,
            // and the phase where a 1 kHz tone at 16 kHz has it.
            let mid = &pass[2000..14_000];
            assert!((rms(mid) - 0.353_553).abs() < 0.002, "{from}: {}", rms(mid));
            let want = tone(1000.0, 16_000, 1.0);
            let err = mid.iter().zip(&want[2000..14_000]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(err < 0.003, "{from}: {err}");
            // A tone above the new Nyquist frequency would alias; it is gone.
            let stop = resample(&tone(9500.0, from, 1.0), from, 16_000);
            let db = 20.0 * (rms(&stop[2000..14_000]) / 0.353_553).log10();
            eprintln!("{from} Hz: a 9.5 kHz tone at {db:.1} dB");
            assert!(db < -90.0, "{from}: {db} dB");
        }
    }

    #[test]
    fn odd_rates_use_a_bounded_table_and_still_pass_and_stop() {
        // 44 101 Hz and 383 999 Hz share no factor with 16 kHz: L = 16 000.
        for from in [44_101, 383_999] {
            let r = Resampler::new(from, 16_000);
            // 1025 rows, not 16 000 (16 000 × 1255 weights at 383 999 Hz).
            assert_eq!(r.table.len(), 1025 * r.taps, "{from}");
            let pass = resample(&tone(1000.0, from, 1.0), from, 16_000);
            assert_eq!(pass.len(), 16_000, "{from}");
            let mid = &pass[2000..14_000];
            let want = tone(1000.0, 16_000, 1.0);
            let err = mid.iter().zip(&want[2000..14_000]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(err < 0.003, "{from}: {err}");
            let stop = resample(&tone(9500.0, from, 1.0), from, 16_000);
            let db = 20.0 * (rms(&stop[2000..14_000]) / 0.353_553).log10();
            assert!(db < -90.0, "{from}: {db} dB");
        }
        // Common rates keep their exact tables.
        assert_eq!(Resampler::new(11_025, 16_000).phases, 640);
    }

    #[test]
    fn streaming_in_any_chunks_matches_one_go() {
        let x = tone(440.0, 44_100, 0.3);
        let whole = resample(&x, 44_100, 16_000);
        for chunk in [1, 7, 441, 4096] {
            let mut r = Resampler::new(44_100, 16_000);
            let mut out = Vec::new();
            for c in x.chunks(chunk) {
                r.process(c, &mut out);
            }
            r.flush(&mut out);
            assert_eq!(out, whole, "chunks of {chunk}");
        }
    }

    #[test]
    fn same_rate_is_a_copy_and_upsampling_works() {
        let x = tone(300.0, 16_000, 0.1);
        assert_eq!(resample(&x, 16_000, 16_000), x);
        let up = resample(&tone(1000.0, 8000, 0.5), 8000, 16_000);
        assert_eq!(up.len(), 8000);
        assert!((rms(&up[1000..7000]) - 0.353_553).abs() < 0.003);
        assert!((bessel_i0(1.0) - 1.266_065_877_752_008_4).abs() < 1e-12);
    }
}

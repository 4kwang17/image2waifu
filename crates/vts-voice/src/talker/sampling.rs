// Ported from transformers (Apache-2.0):
// src/transformers/generation/utils.py (_get_logits_processor) and
// src/transformers/generation/logits_process.py.
// Copyright 2020 The Google AI Language Team Authors, Facebook AI Research
// authors and The HuggingFace Inc. team.
// Copyright 2024 The HuggingFace Inc. team and Google DeepMind.

//! Choosing the next codec token from logits.
//!
//! The order and arithmetic follow the logits processors `transformers`
//! `generate()` builds for Qwen3-TTS (`transformers/generation/utils.py`,
//! `_get_logits_processor`; `transformers/generation/logits_process.py`):
//! repetition penalty, the minimum-new-tokens EOS ban and the suppressed
//! tokens first, then (when sampling) temperature, top-k and top-p, and a
//! draw from the softmax. Greedy decoding takes the arg-max of the processed
//! logits, as `do_sample=False` does.

/// How one stage (the talker's first codebook, or the code predictor's other
/// fifteen) picks its tokens.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampling {
    /// Sample (`true`) or take the arg-max (`false`).
    pub do_sample: bool,
    pub temperature: f32,
    /// Keep the `top_k` largest logits (0 keeps all).
    pub top_k: usize,
    /// Keep the smallest set whose probability reaches `top_p` (1 keeps all).
    pub top_p: f32,
}

impl Sampling {
    /// Always the most likely token: for tests and parity checks.
    pub const GREEDY: Sampling = Sampling { do_sample: false, temperature: 1.0, top_k: 0, top_p: 1.0 };

    /// Settings sampling can use (see [`super::GenerationConfig::validate`]);
    /// greedy decoding ignores them.
    pub fn validate(&self) -> Result<(), String> {
        if self.do_sample { super::config::check_sampling("", self.temperature, self.top_p) } else { Ok(()) }
    }
}

/// A small deterministic random number generator (SplitMix64), so a seed
/// reproduces a voice on every platform.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// `RepetitionPenaltyLogitsProcessor`: each token already generated has its
/// logit divided by `penalty` if positive, multiplied if negative (once, however
/// often it occurred).
pub fn repetition_penalty(logits: &mut [f32], history: &[u32], penalty: f32) {
    // A penalty that is not a positive number would flip or blow up the
    // logits; generation refuses it ([`super::GenerateOptions::validate`]).
    if penalty == 1.0 || !(penalty.is_finite() && penalty > 0.0) {
        return;
    }
    let mut seen = vec![false; logits.len()];
    for &t in history {
        let t = t as usize;
        if t < logits.len() && !seen[t] {
            seen[t] = true;
            let l = logits[t];
            logits[t] = if l < 0.0 { l * penalty } else { l / penalty };
        }
    }
}

/// Picks a token from processed logits. A temperature that is not a
/// positive number samples nothing: it is the arg-max (its limit as the
/// temperature goes to 0), never a division that would turn the
/// suppressed tokens' −∞ into +∞.
pub fn choose(logits: &mut [f32], s: &Sampling, rng: &mut Rng) -> u32 {
    if !s.do_sample || !(s.temperature.is_finite() && s.temperature > 0.0) {
        return argmax(logits);
    }
    if s.temperature != 1.0 {
        logits.iter_mut().for_each(|l| *l /= s.temperature);
    }
    if s.top_k > 0 && s.top_k < logits.len() {
        // TopKLogitsWarper: everything below the k-th largest logit goes.
        let mut sorted: Vec<f32> = logits.to_vec();
        sorted.sort_unstable_by(|a, b| b.total_cmp(a));
        let kth = sorted[s.top_k - 1];
        logits.iter_mut().filter(|l| **l < kth).for_each(|l| *l = f32::NEG_INFINITY);
    }
    if s.top_p < 1.0 {
        top_p(logits, s.top_p);
    }
    // Softmax and a draw from it (torch.multinomial on the probabilities).
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return argmax(logits);
    }
    let probs: Vec<f64> = logits.iter().map(|l| f64::from(l - max).exp()).collect();
    let total: f64 = probs.iter().sum();
    let mut u = rng.next_f64() * total;
    for (i, p) in probs.iter().enumerate() {
        if *p > 0.0 {
            if u < *p {
                return i as u32;
            }
            u -= p;
        }
    }
    argmax(logits)
}

/// TopPLogitsWarper: drop the least likely tokens whose cumulative
/// probability (ascending) stays at or below `1 - p`; at least one is kept.
fn top_p(logits: &mut [f32], p: f32) {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[a].total_cmp(&logits[b]));
    let probs: Vec<f64> = logits.iter().map(|l| f64::from(l - max).exp()).collect();
    let total: f64 = probs.iter().sum();
    let mut cum = 0.0;
    for (n, &i) in order.iter().enumerate() {
        cum += probs[i] / total;
        if cum <= f64::from(1.0 - p) && n + 1 < order.len() {
            logits[i] = f32::NEG_INFINITY;
        } else {
            break;
        }
    }
}

/// The index of the largest value, the first on ties (as `torch.argmax`).
pub fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn penalty_shrinks_seen_tokens_once() {
        let mut l = vec![2.0, -2.0, 1.0];
        repetition_penalty(&mut l, &[0, 1, 0, 0], 2.0);
        assert_eq!(l, vec![1.0, -4.0, 1.0]);
    }

    #[test]
    fn greedy_takes_the_first_maximum() {
        let mut l = vec![1.0, 3.0, 3.0, -1.0];
        assert_eq!(choose(&mut l, &Sampling::GREEDY, &mut Rng::new(1)), 1);
    }

    #[test]
    fn top_k_one_is_greedy() {
        let s = Sampling { do_sample: true, temperature: 0.7, top_k: 1, top_p: 1.0 };
        let mut rng = Rng::new(7);
        for _ in 0..20 {
            let mut l = vec![0.5, 0.1, 2.0, 1.9];
            assert_eq!(choose(&mut l, &s, &mut rng), 2);
        }
    }

    #[test]
    fn sampling_follows_the_probabilities() {
        let s = Sampling { do_sample: true, temperature: 1.0, top_k: 0, top_p: 1.0 };
        let mut rng = Rng::new(42);
        let mut counts = [0usize; 2];
        for _ in 0..20000 {
            let mut l = vec![0.0, 3f32.ln()];
            counts[choose(&mut l, &s, &mut rng) as usize] += 1;
        }
        let frac = counts[1] as f64 / 20000.0;
        assert!((frac - 0.75).abs() < 0.02, "{frac}");
    }

    #[test]
    fn a_temperature_of_zero_or_less_is_greedy() {
        let mut rng = Rng::new(3);
        for temperature in [0.0, -0.5, f32::NAN] {
            let s = Sampling { do_sample: true, temperature, top_k: 0, top_p: 1.0 };
            // A suppressed token (−∞) must never win, nor a smaller logit.
            let mut l = vec![f32::NEG_INFINITY, 0.5, 2.0, 0.0, f32::NEG_INFINITY];
            assert_eq!(choose(&mut l, &s, &mut rng), 2, "temperature {temperature}");
            assert!(s.validate().is_err());
        }
        let mut l = vec![2.0, -2.0];
        repetition_penalty(&mut l, &[0, 1], 0.0);
        assert_eq!(l, vec![2.0, -2.0], "a zero penalty leaves the logits");
    }

    #[test]
    fn top_p_keeps_the_head() {
        let mut l = vec![(0.5f32).ln(), (0.3f32).ln(), (0.15f32).ln(), (0.05f32).ln()];
        // Ascending cumulative: 0.05, 0.2, 0.5, 1.0; drop those <= 0.25.
        top_p(&mut l, 0.75);
        assert!(l[0].is_finite() && l[1].is_finite());
        assert!(l[2] == f32::NEG_INFINITY && l[3] == f32::NEG_INFINITY);
    }
}

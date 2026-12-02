//! Turning an encoded utterance into tokens (`docs/design/stt.md`,
//! "Decoding").
//!
//! Follows transformers' Whisper generation (Apache-2.0,
//! <https://github.com/huggingface/transformers>),
//! `src/transformers/models/whisper/generation_whisper.py`
//! (`generate_with_fallback`, `_need_fallback`, `_retrieve_compression_ratio`,
//! `_retrieve_avg_logprobs`, `detect_language`) and
//! `src/transformers/generation/logits_process.py`
//! (`SuppressTokensLogitsProcessor`, `SuppressTokensAtBeginLogitsProcessor`,
//! `WhisperNoSpeechDetection`, `TopKLogitsWarper`), which follow OpenAI's
//! `whisper/decoding.py` and `whisper/transcribe.py`:
//!
//! - The prompt is `<|startoftranscript|> <|lang|> <|transcribe|>
//!   <|notimestamps|>`; the language is given or detected from the logits
//!   after `<|startoftranscript|>`, among the language tokens the caller
//!   allows.
//! - Every step masks `suppress_tokens`; the first also masks
//!   `begin_suppress_tokens` (a leading space, an immediate end).
//! - Temperature 0 is greedy. When the result's compression ratio is above
//!   the threshold (a repetition loop) or its average log probability is
//!   below the threshold, it is decoded again at the next temperature
//!   (sampling from the 50 likeliest tokens, as transformers does).
//! - When the probability of `<|nospeech|>` after `<|startoftranscript|>` is
//!   above its threshold and the average log probability is below its
//!   threshold (or there is no log probability threshold, as in OpenAI's
//!   `transcribe.py`), the audio is taken as having no speech.
//!
//! Two departures bound the cost of audio that sends Whisper into a loop
//! (`docs/design/stt.md`, "Decoding"): an attempt that ends in a loop (a
//! stretch of tokens repeated over and over) stops there and falls back at
//! once, as the compression ratio of its continuation would make it; and
//! [`token_limit`] caps the tokens by the audio's length.

use super::config::GenerationConfig;
use super::model::{CrossCache, Decoder, SelfCache};
use super::tokenizer::Tokenizer;
use crate::Error;

/// How the language is chosen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LanguageChoice {
    /// This language (an ISO 639-1 code: `ko`, `ja`, ...).
    Fixed(String),
    /// The likeliest of these codes; every language the model knows when
    /// empty.
    Detect(Vec<String>),
}

impl Default for LanguageChoice {
    /// Korean or Japanese, whichever the speech is: the two languages a
    /// character speaks.
    fn default() -> Self {
        LanguageChoice::Detect(vec!["ko".into(), "ja".into()])
    }
}

/// Decoding settings. The defaults are transformers' recommended long-form
/// settings, applied to every utterance.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodeOptions {
    pub language: LanguageChoice,
    /// Tried in order until a result passes the checks; `[0.0]` alone is
    /// plain greedy decoding.
    pub temperatures: Vec<f32>,
    /// Raw over zlib-compressed size of the tokens (two bytes each); above
    /// it the text repeats itself. transformers recommends 1.35.
    pub compression_ratio_threshold: Option<f32>,
    /// The average log probability per token below which a result is
    /// retried (and, with a likely `<|nospeech|>`, dropped).
    pub logprob_threshold: Option<f32>,
    pub no_speech_threshold: Option<f32>,
    /// At most this many tokens per attempt (the model's limit, 448
    /// positions or the checkpoint's `max_length`, always applies). `None`:
    /// [`crate::Transcriber::transcribe`] takes [`token_limit`] of the
    /// audio's length; [`decode`] alone, the model's limit.
    pub max_new_tokens: Option<usize>,
    /// Seeds the sampling at temperatures above 0.
    pub seed: u64,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self {
            language: LanguageChoice::default(),
            temperatures: vec![0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            compression_ratio_threshold: Some(1.35),
            logprob_threshold: Some(-1.0),
            no_speech_threshold: Some(0.6),
            max_new_tokens: None,
            seed: 0,
        }
    }
}

impl DecodeOptions {
    /// Greedy decoding with no retries or checks, in `language`.
    pub fn greedy(language: &str) -> Self {
        Self {
            language: LanguageChoice::Fixed(language.into()),
            temperatures: vec![0.0],
            compression_ratio_threshold: None,
            logprob_threshold: None,
            no_speech_threshold: None,
            ..Self::default()
        }
    }
}

/// What decoding found.
#[derive(Debug, Clone, PartialEq)]
pub struct Decoded {
    /// The text tokens (without the prompt or `<|endoftext|>`).
    pub tokens: Vec<u32>,
    /// Empty when the audio was taken as having no speech.
    pub text: String,
    /// The language code the text was decoded in.
    pub language: String,
    /// Its probability among the candidates when detected; 1 when fixed.
    pub language_probability: f32,
    /// The average log probability per token (`<|endoftext|>` included).
    pub avg_logprob: f32,
    pub compression_ratio: f32,
    /// The probability of `<|nospeech|>` right after
    /// `<|startoftranscript|>`.
    pub no_speech_prob: f32,
    /// The temperature of the accepted result.
    pub temperature: f32,
    /// Whether the checks took the audio as having no speech.
    pub no_speech: bool,
    /// Whether decoding stopped at the token limit rather than at
    /// `<|endoftext|>`.
    pub truncated: bool,
}

/// The special tokens decoding needs.
#[derive(Debug, Clone)]
pub struct Specials {
    pub sot: u32,
    pub eot: u32,
    pub transcribe: u32,
    pub no_timestamps: u32,
    pub no_speech: u32,
}

impl Specials {
    pub fn new(generation: &GenerationConfig) -> Result<Self, Error> {
        Ok(Self {
            sot: generation.decoder_start_token_id,
            eot: generation.eos_token_id,
            transcribe: *generation
                .task_to_id
                .get("transcribe")
                .ok_or_else(|| Error::Format("no transcribe task id".into()))?,
            no_timestamps: generation.no_timestamps_token_id,
            no_speech: generation.no_speech_token(),
        })
    }
}

/// OpenAI's `sample_len`: at most this many tokens for a 30 s window.
pub const MAX_TOKENS_PER_WINDOW: usize = 224;
/// The tokens a second of speech may take: four to eight times what the
/// voice clips take (2.2 to 4.7 a second), for fast talkers and scripts
/// that cost more tokens per sound.
pub const TOKENS_PER_SECOND: f32 = 20.0;

/// The most tokens worth decoding for `audio_secs` of audio:
/// `16 + 20 × seconds`, at most [`MAX_TOKENS_PER_WINDOW`]. A turn of noise
/// that sends every temperature into a loop then costs a few hundred
/// tokens, not 6 × 444.
pub fn token_limit(audio_secs: f32) -> usize {
    let per_second = (audio_secs.max(0.0) * TOKENS_PER_SECOND).ceil() as usize;
    (16 + per_second).min(MAX_TOKENS_PER_WINDOW)
}

/// The longest repeated stretch [`ends_in_loop`] looks for, in tokens.
const MAX_LOOP_PERIOD: usize = 48;
/// The fewest tokens a loop spans before decoding gives up on it.
const MIN_LOOP_TOKENS: usize = 24;

/// Whether `tokens` end in a loop: the same stretch of up to
/// [`MAX_LOOP_PERIOD`] tokens three times or more in a row, over at least
/// [`MIN_LOOP_TOKENS`] tokens (the same token 24 times, a 12-token phrase
/// three times). Greedy decoding that gets there goes on repeating to the
/// token limit, and the result fails the compression-ratio check; speech
/// does not repeat itself that exactly.
pub fn ends_in_loop(tokens: &[u32]) -> bool {
    (1..=MAX_LOOP_PERIOD).any(|period| {
        let span = (3 * period).max(MIN_LOOP_TOKENS);
        tokens.len() >= span && {
            let tail = &tokens[tokens.len() - span..];
            (period..span).all(|i| tail[i] == tail[i - period])
        }
    })
}

/// What the checks make of one attempt: whether to try the next
/// temperature, and whether the audio has no speech (which ends the
/// fallback). An average log probability that is not a number (all logits
/// masked, an overflow in half precision) counts as low.
fn verdict(ratio: f32, avg: f32, looped: bool, no_speech_prob: f32, opts: &DecodeOptions) -> (bool, bool) {
    let low_logprob = opts.logprob_threshold.is_some_and(|t| avg.is_nan() || avg < t);
    let needs_fallback =
        looped || !avg.is_finite() || opts.compression_ratio_threshold.is_some_and(|t| ratio > t) || low_logprob;
    // transformers needs both thresholds; with no log probability threshold
    // OpenAI's rule (the no-speech probability alone) applies.
    let no_speech = opts.no_speech_threshold.is_some_and(|t| no_speech_prob > t)
        && (opts.logprob_threshold.is_none() || low_logprob);
    if no_speech { (false, true) } else { (needs_fallback, false) }
}

/// Decodes one encoded utterance.
pub fn decode(
    decoder: &Decoder,
    cross: &CrossCache,
    generation: &GenerationConfig,
    tokenizer: &Tokenizer,
    opts: &DecodeOptions,
) -> Result<Decoded, Error> {
    let sp = Specials::new(generation)?;
    if opts.temperatures.is_empty() {
        return Err(Error::Unsupported("no temperatures to decode at".into()));
    }
    let mut cache = SelfCache::default();
    // The prompt; the logits after <|startoftranscript|> give the language
    // and the no-speech probability.
    let (language, language_probability, no_speech_prob, first_logits) = match &opts.language {
        LanguageChoice::Fixed(code) => {
            let lang = language_token(generation, code)?;
            let logits =
                decoder.forward(&[sp.sot, lang, sp.transcribe, sp.no_timestamps], cross, &mut cache, &[0, 3])?;
            let rows: Vec<Vec<f32>> = logits.to_vec2()?;
            (code.clone(), 1.0, softmax_at(&rows[0], sp.no_speech), rows[1].clone())
        }
        LanguageChoice::Detect(candidates) => {
            let logits: Vec<Vec<f32>> = decoder.forward(&[sp.sot], cross, &mut cache, &[0])?.to_vec2()?;
            let (code, prob) = detect(&logits[0], generation, candidates)?;
            let no_speech = softmax_at(&logits[0], sp.no_speech);
            let lang = language_token(generation, &code)?;
            let rows: Vec<Vec<f32>> =
                decoder.forward(&[lang, sp.transcribe, sp.no_timestamps], cross, &mut cache, &[2])?.to_vec2()?;
            (code, prob, no_speech, rows[0].clone())
        }
    };
    let room = decoder.max_positions().min(generation.max_length).saturating_sub(cache.len());
    let max_new = opts.max_new_tokens.map_or(room, |m| m.min(room));
    let mut rng = SplitMix64(opts.seed);
    let mut result = None;
    for (i, &temperature) in opts.temperatures.iter().enumerate() {
        let attempt =
            sample_once(decoder, cross, generation, &sp, &cache, &first_logits, temperature, max_new, &mut rng)?;
        let ratio = compression_ratio(&attempt.tokens);
        let avg = attempt.sum_logprob / attempt.tokens.len().max(1) as f32;
        let (needs_fallback, no_speech) = verdict(ratio, avg, attempt.looped, no_speech_prob, opts);
        let truncated = attempt.tokens.last() != Some(&sp.eot);
        let mut tokens = attempt.tokens;
        if !truncated {
            tokens.pop();
        }
        result = Some(Decoded {
            text: if no_speech { String::new() } else { tokenizer.decode(&tokens).trim().to_owned() },
            tokens,
            language: language.clone(),
            language_probability,
            avg_logprob: avg,
            compression_ratio: ratio,
            no_speech_prob,
            temperature,
            no_speech,
            truncated,
        });
        if !needs_fallback || i + 1 == opts.temperatures.len() {
            break;
        }
    }
    Ok(result.expect("at least one temperature"))
}

struct Attempt {
    /// Generated tokens, `<|endoftext|>` included when reached.
    tokens: Vec<u32>,
    sum_logprob: f32,
    /// Stopped early because the tokens ended in a loop.
    looped: bool,
}

#[allow(clippy::too_many_arguments, reason = "the decoding state, passed once per temperature")]
fn sample_once(
    decoder: &Decoder,
    cross: &CrossCache,
    generation: &GenerationConfig,
    sp: &Specials,
    prompt_cache: &SelfCache,
    first_logits: &[f32],
    temperature: f32,
    max_new: usize,
    rng: &mut SplitMix64,
) -> Result<Attempt, Error> {
    let mut cache = prompt_cache.clone();
    let mut logits = first_logits.to_vec();
    let mut tokens = Vec::new();
    let mut sum_logprob = 0f32;
    for step in 0..max_new {
        for &t in &generation.suppress_tokens {
            if let Some(v) = logits.get_mut(t as usize) {
                *v = f32::NEG_INFINITY;
            }
        }
        if step == 0 {
            for &t in &generation.begin_suppress_tokens {
                if let Some(v) = logits.get_mut(t as usize) {
                    *v = f32::NEG_INFINITY;
                }
            }
        }
        let token = if temperature > 0.0 {
            top_k(&mut logits, 50);
            sample(&logits, temperature, rng)
        } else {
            argmax(&logits)
        };
        sum_logprob += log_softmax_at(&logits, token);
        tokens.push(token);
        if token == sp.eot {
            break;
        }
        if ends_in_loop(&tokens) {
            return Ok(Attempt { tokens, sum_logprob, looped: true });
        }
        if step + 1 == max_new {
            break;
        }
        let next: Vec<Vec<f32>> = decoder.forward(&[token], cross, &mut cache, &[0])?.to_vec2()?;
        logits = next.into_iter().next().expect("one row");
    }
    Ok(Attempt { tokens, sum_logprob, looped: false })
}

fn language_token(generation: &GenerationConfig, code: &str) -> Result<u32, Error> {
    generation
        .language_token(code)
        .ok_or_else(|| Error::Unsupported(format!("this model has no language {code:?} (<|{code}|>)")))
}

/// The likeliest language among `candidates` (all the model's when empty)
/// and its probability among them.
fn detect(logits: &[f32], generation: &GenerationConfig, candidates: &[String]) -> Result<(String, f32), Error> {
    let options: Vec<(String, u32)> = if candidates.is_empty() {
        generation
            .lang_to_id
            .iter()
            .map(|(k, &v)| (k.trim_start_matches("<|").trim_end_matches("|>").to_owned(), v))
            .collect()
    } else {
        candidates.iter().map(|c| Ok((c.clone(), language_token(generation, c)?))).collect::<Result<_, Error>>()?
    };
    if options.is_empty() {
        return Err(Error::Unsupported("this model names no languages to detect among".into()));
    }
    let scores: Vec<f32> =
        options.iter().map(|(_, id)| logits.get(*id as usize).copied().unwrap_or(f32::MIN)).collect();
    let best = argmax(&scores) as usize;
    Ok((options[best].0.clone(), softmax_at(&scores, best as u32)))
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

fn softmax_at(v: &[f32], i: u32) -> f32 {
    log_softmax_at(v, i).exp()
}

/// `log softmax(v)[i]`; minus infinity for an index past `v`.
fn log_softmax_at(v: &[f32], i: u32) -> f32 {
    let Some(&x) = v.get(i as usize) else { return f32::NEG_INFINITY };
    let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = v.iter().map(|&x| f64::from(x - max).exp()).sum();
    x - max - sum.ln() as f32
}

/// Masks every logit below the `k`-th largest (ties kept), as
/// `TopKLogitsWarper` does.
fn top_k(v: &mut [f32], k: usize) {
    if k == 0 || k >= v.len() {
        return;
    }
    let mut sorted: Vec<f32> = v.to_vec();
    let (_, kth, _) = sorted.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
    let kth = *kth;
    for x in v.iter_mut() {
        if *x < kth {
            *x = f32::NEG_INFINITY;
        }
    }
}

/// A token drawn from `softmax(logits / temperature)`.
fn sample(logits: &[f32], temperature: f32, rng: &mut SplitMix64) -> u32 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f64> = logits.iter().map(|&x| f64::from((x - max) / temperature).exp()).collect();
    let total: f64 = weights.iter().sum();
    let mut target = rng.next_f64() * total;
    for (i, &w) in weights.iter().enumerate() {
        if target < w {
            return i as u32;
        }
        target -= w;
    }
    argmax(logits)
}

/// transformers' compression ratio: the tokens as two little-endian bytes
/// each (`int(log2(vocab) / 8) + 1`), raw size over zlib size.
pub fn compression_ratio(tokens: &[u32]) -> f32 {
    if tokens.is_empty() {
        return 0.0;
    }
    let bytes: Vec<u8> = tokens.iter().flat_map(|&t| (t as u16).to_le_bytes()).collect();
    let packed = miniz_oxide::deflate::compress_to_vec_zlib(&bytes, 6);
    bytes.len() as f32 / packed.len().max(1) as f32
}

/// A small, seedable generator for sampling.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repetition_compresses_and_speech_does_not() {
        let loop_: Vec<u32> = (0..60).map(|i| [1000, 2000, 3000][i % 3]).collect();
        assert!(compression_ratio(&loop_) > 2.0, "{}", compression_ratio(&loop_));
        let varied: Vec<u32> = (0..30).map(|i| 1000 + i * 37).collect();
        assert!(compression_ratio(&varied) < 1.35, "{}", compression_ratio(&varied));
    }

    #[test]
    fn loops_are_caught_and_speech_is_not() {
        // The same token 24 times, a 9-token phrase three times.
        assert!(ends_in_loop(&[7; 24]));
        assert!(!ends_in_loop(&[7; 23]));
        let phrase: Vec<u32> = (0..9).map(|i| 1000 + i).collect();
        let thrice: Vec<u32> = [vec![5, 6], phrase.clone(), phrase.clone(), phrase.clone()].concat();
        assert!(ends_in_loop(&thrice));
        assert!(!ends_in_loop(&thrice[..thrice.len() - 1]));
        // A 30-token sentence once and a word said twice are not loops.
        let sentence: Vec<u32> = (0..30).map(|i| 2000 + i * 7).collect();
        assert!(!ends_in_loop(&sentence));
        assert!(!ends_in_loop(&[sentence.clone(), vec![300, 301, 300, 301]].concat()));
        // A long loop is found from its third pass.
        let long: Vec<u32> = (0..40).map(|i| 3000 + i).collect();
        assert!(ends_in_loop(&[long.clone(), long.clone(), long.clone()].concat()));
        assert!(!ends_in_loop(&[long.clone(), long.clone()].concat()));
    }

    #[test]
    fn the_token_limit_follows_the_audio() {
        assert_eq!(token_limit(0.0), 16);
        assert_eq!(token_limit(3.0), 76);
        assert_eq!(token_limit(28.0), MAX_TOKENS_PER_WINDOW);
        // Every voice clip's tokens fit with room to spare (the densest,
        // Japanese: 34 tokens in 7.2 s).
        assert!(token_limit(7.2) >= 34 * 4);
    }

    #[test]
    fn the_checks_follow_transformers_and_refuse_what_is_not_a_number() {
        let opts = DecodeOptions::default();
        // Fine speech; a repetition; a low log probability; no speech.
        assert_eq!(verdict(0.8, -0.2, false, 0.01, &opts), (false, false));
        assert_eq!(verdict(2.0, -0.2, false, 0.01, &opts), (true, false));
        assert_eq!(verdict(0.8, -0.2, true, 0.01, &opts), (true, false));
        assert_eq!(verdict(0.8, -1.5, false, 0.01, &opts), (true, false));
        assert_eq!(verdict(0.8, -1.5, false, 0.9, &opts), (false, true));
        assert_eq!(verdict(0.8, -0.5, false, 0.9, &opts), (false, false));
        // A log probability that is not a number never passes.
        assert_eq!(verdict(0.8, f32::NAN, false, 0.01, &opts), (true, false));
        assert_eq!(verdict(0.8, f32::NAN, false, 0.9, &opts), (false, true));
        let unchecked = DecodeOptions::greedy("ko");
        assert_eq!(verdict(0.8, f32::NAN, false, 0.9, &unchecked), (true, false));
        // A no-speech threshold alone is OpenAI's rule.
        let alone = DecodeOptions { logprob_threshold: None, ..DecodeOptions::default() };
        assert_eq!(verdict(0.8, -0.2, false, 0.9, &alone), (false, true));
        assert_eq!(verdict(0.8, -0.2, false, 0.5, &alone), (false, false));
    }

    #[test]
    fn softmax_of_a_missing_token_is_zero() {
        assert_eq!(softmax_at(&[0.0, 1.0], 5), 0.0);
    }

    #[test]
    fn top_k_keeps_the_k_largest() {
        let mut v = vec![1.0, 5.0, 3.0, 4.0, 2.0];
        top_k(&mut v, 2);
        assert_eq!(v[1], 5.0);
        assert_eq!(v[3], 4.0);
        assert!(v[0].is_infinite() && v[2].is_infinite() && v[4].is_infinite());
    }

    #[test]
    fn sampling_follows_the_distribution() {
        let mut rng = SplitMix64(7);
        let logits = [0.0f32, 2.0f32.ln(), f32::NEG_INFINITY];
        let mut counts = [0usize; 3];
        for _ in 0..3000 {
            counts[sample(&logits, 1.0, &mut rng) as usize] += 1;
        }
        assert_eq!(counts[2], 0);
        let share = counts[1] as f64 / 3000.0;
        assert!((share - 2.0 / 3.0).abs() < 0.04, "{share}");
        assert!((softmax_at(&logits, 1) - 2.0 / 3.0).abs() < 1e-6);
    }
}

//! One utterance of 16 kHz audio in, its text out (`docs/design/stt.md`,
//! "Public API").

use std::path::{Path, PathBuf};
use std::time::Instant;

use candle_core::{DType, Device, Tensor};

use crate::hub::ModelId;
use crate::mel::{CHUNK_FRAMES, CHUNK_SAMPLES, HOP_LENGTH, LogMel, SAMPLE_RATE};
use crate::whisper::decode::{self, DecodeOptions, LanguageChoice};
use crate::whisper::weights::{SafeTensors, Weights};
use crate::whisper::{Config, GenerationConfig, Tokenizer, Whisper};
use crate::{Error, device};

/// Where and in what precision a model runs.
#[derive(Debug, Clone)]
pub struct LoadOptions {
    pub device: Device,
    /// `None`: f32 on the CPU, f16 on a GPU ([`device::default_dtype`]).
    pub dtype: Option<DType>,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self { device: Device::Cpu, dtype: None }
    }
}

/// How much audio the encoder sees.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EncoderWindow {
    /// The 30 s window every Whisper was trained on (the utterance padded
    /// with silence). Exact, and the cost of the encoder is the same for
    /// any utterance.
    Full,
    /// Only the utterance and `margin_secs` of silence after it, at least
    /// `min_secs`: the encoder's cost shrinks with the utterance, at some
    /// risk to accuracy (measured in stt.md, "Encoder window").
    Fitted { margin_secs: f32, min_secs: f32 },
}

impl EncoderWindow {
    /// Frames (100 per second, even) the encoder reads for `samples`.
    pub fn frames(self, samples: usize) -> usize {
        match self {
            EncoderWindow::Full => CHUNK_FRAMES,
            EncoderWindow::Fitted { margin_secs, min_secs } => {
                let secs = (samples as f32 / SAMPLE_RATE as f32 + margin_secs.max(0.0)).max(min_secs);
                let frames = (secs * (SAMPLE_RATE / HOP_LENGTH) as f32).ceil() as usize;
                (frames.div_ceil(2) * 2).clamp(2, CHUNK_FRAMES)
            }
        }
    }
}

/// Settings for one utterance.
#[derive(Debug, Clone, PartialEq)]
pub struct TranscribeOptions {
    pub decode: DecodeOptions,
    pub window: EncoderWindow,
}

impl Default for TranscribeOptions {
    fn default() -> Self {
        Self { decode: DecodeOptions::default(), window: EncoderWindow::Full }
    }
}

impl TranscribeOptions {
    /// The defaults with the language fixed (`ko`, `ja`, ...).
    pub fn language(code: &str) -> Self {
        let mut opts = Self::default();
        opts.decode.language = LanguageChoice::Fixed(code.into());
        opts
    }
}

/// The text of one utterance and how sure the model was.
#[derive(Debug, Clone, PartialEq)]
pub struct Transcript {
    /// Empty when the checks took the audio as having no speech.
    pub text: String,
    /// The language code it was decoded in (`ko`, `ja`, ...).
    pub language: String,
    pub language_probability: f32,
    /// The decoded tokens, kept even when the checks found no speech (and
    /// `text` is empty; transformers returns none then).
    pub tokens: Vec<u32>,
    pub avg_logprob: f32,
    pub no_speech_prob: f32,
    pub compression_ratio: f32,
    /// The temperature of the accepted decoding (0: greedy, no retry).
    pub temperature: f32,
    pub no_speech: bool,
    pub truncated: bool,
    pub audio_secs: f32,
    pub encode_secs: f32,
    pub decode_secs: f32,
}

impl Transcript {
    /// `exp(avg_logprob)`, the geometric mean of the token probabilities, in
    /// `[0, 1]`; 0 when there was no speech or the log probability is not a
    /// number.
    pub fn confidence(&self) -> f32 {
        if self.no_speech || self.avg_logprob.is_nan() { 0.0 } else { self.avg_logprob.exp().clamp(0.0, 1.0) }
    }

    /// Seconds of computing per second of audio.
    pub fn real_time_factor(&self) -> f32 {
        (self.encode_secs + self.decode_secs) / self.audio_secs.max(1e-3)
    }
}

/// A loaded Whisper checkpoint.
pub struct Transcriber {
    model: Whisper,
    tokenizer: Tokenizer,
    generation: GenerationConfig,
    front: LogMel,
    device: Device,
    dtype: DType,
    dir: PathBuf,
}

impl std::fmt::Debug for Transcriber {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Transcriber").field("dir", &self.dir).field("dtype", &self.dtype).finish_non_exhaustive()
    }
}

impl Transcriber {
    /// Loads the checkpoint in `dir` (transformers layout: `config.json`,
    /// `generation_config.json`, `tokenizer.json`, `model.safetensors`).
    pub fn load(dir: &Path, opts: &LoadOptions) -> Result<Self, Error> {
        let config = Config::load(dir)?;
        let generation = GenerationConfig::load(dir, &config)?;
        let tokenizer = Tokenizer::load(dir)?;
        let dtype = opts.dtype.unwrap_or_else(|| device::default_dtype(&opts.device));
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(Error::Unsupported(format!("Whisper runs in f32, f16 or bf16, not {dtype:?}")));
        }
        let file = SafeTensors::open(&dir.join("model.safetensors"))?;
        let weights = Weights::new(&file, dtype, &opts.device);
        let model = Whisper::load(&weights, &config)?;
        Ok(Self {
            front: LogMel::new(config.num_mel_bins),
            model,
            tokenizer,
            generation,
            device: opts.device.clone(),
            dtype,
            dir: dir.to_owned(),
        })
    }

    /// Loads a known checkpoint from the Hugging Face cache.
    pub fn load_id(id: ModelId, opts: &LoadOptions) -> Result<Self, Error> {
        Self::load(&id.locate()?, opts)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn config(&self) -> &Config {
        &self.model.config
    }

    pub fn generation_config(&self) -> &GenerationConfig {
        &self.generation
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Whether `code` (`ko`, `ja`, ...) is one of the model's languages.
    pub fn knows_language(&self, code: &str) -> bool {
        self.generation.language_token(code).is_some()
    }

    /// The log-mel features of `samples` (16 kHz, at most 30 s used):
    /// `[n_mels][3000]` row-major.
    pub fn features(&self, samples: &[f32]) -> Vec<f32> {
        self.front.compute(samples)
    }

    /// The encoder's output for the first `frames` frames of `features`:
    /// `[1, frames / 2, d_model]`.
    pub fn encode(&self, features: &[f32], frames: usize) -> Result<Tensor, Error> {
        let n_mels = self.front.n_mels();
        let mel = Tensor::from_slice(features, (1, n_mels, CHUNK_FRAMES), &self.device)?;
        let mel = if frames < CHUNK_FRAMES { mel.narrow(2, 0, frames)?.contiguous()? } else { mel };
        Ok(self.model.encoder.forward(&mel.to_dtype(self.dtype)?)?)
    }

    /// The decoder's logits (f32, `[tokens.len()][vocab]`) after `tokens`
    /// given an encoder output: for parity checks and tools.
    pub fn logits(&self, audio: &Tensor, tokens: &[u32]) -> Result<Vec<Vec<f32>>, Error> {
        let cross = self.model.decoder.cross_cache(audio)?;
        let mut cache = crate::whisper::model::SelfCache::default();
        let all: Vec<usize> = (0..tokens.len()).collect();
        Ok(self.model.decoder.forward(tokens, &cross, &mut cache, &all)?.to_vec2()?)
    }

    /// Transcribes one utterance: `samples` are 16 kHz mono, at most 30 s
    /// (longer audio is cut into utterances first, see
    /// [`crate::vad::split`]). Without a `max_new_tokens`, an attempt
    /// stops at [`decode::token_limit`] of the audio's length.
    pub fn transcribe(&self, samples: &[f32], opts: &TranscribeOptions) -> Result<Transcript, Error> {
        if samples.len() > CHUNK_SAMPLES {
            return Err(Error::Audio(format!(
                "{:.1} s is longer than Whisper's 30 s window: split it into utterances first",
                samples.len() as f32 / SAMPLE_RATE as f32
            )));
        }
        if let Some(i) = samples.iter().position(|s| !s.is_finite()) {
            return Err(Error::Audio(format!("sample {i} is {}", samples[i])));
        }
        let t0 = Instant::now();
        let features = self.features(samples);
        let audio = self.encode(&features, opts.window.frames(samples.len()))?;
        let cross = self.model.decoder.cross_cache(&audio)?;
        // The encoder runs asynchronously on a GPU: wait for it so the
        // timings split where they should.
        self.device.synchronize()?;
        let encode_secs = t0.elapsed().as_secs_f32();
        let t1 = Instant::now();
        let audio_secs = samples.len() as f32 / SAMPLE_RATE as f32;
        let limited;
        let decode_opts = if opts.decode.max_new_tokens.is_some() {
            &opts.decode
        } else {
            limited = DecodeOptions { max_new_tokens: Some(decode::token_limit(audio_secs)), ..opts.decode.clone() };
            &limited
        };
        let d = decode::decode(&self.model.decoder, &cross, &self.generation, &self.tokenizer, decode_opts)?;
        let decode_secs = t1.elapsed().as_secs_f32();
        Ok(Transcript {
            text: d.text,
            language: d.language,
            language_probability: d.language_probability,
            tokens: d.tokens,
            avg_logprob: d.avg_logprob,
            no_speech_prob: d.no_speech_prob,
            compression_ratio: d.compression_ratio,
            temperature: d.temperature,
            no_speech: d.no_speech,
            truncated: d.truncated,
            audio_secs,
            encode_secs,
            decode_secs,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confidence_is_a_probability_even_when_decoding_went_wrong() {
        let t = Transcript {
            text: "x".into(),
            language: "ko".into(),
            language_probability: 1.0,
            tokens: vec![1],
            avg_logprob: f32::NAN,
            no_speech_prob: 0.0,
            compression_ratio: 1.0,
            temperature: 0.0,
            no_speech: false,
            truncated: false,
            audio_secs: 1.0,
            encode_secs: 0.0,
            decode_secs: 0.0,
        };
        assert_eq!(t.confidence(), 0.0);
        assert_eq!(Transcript { avg_logprob: 0.0, ..t.clone() }.confidence(), 1.0);
        assert!((Transcript { avg_logprob: -1.0, ..t }.confidence() - (-1f32).exp()).abs() < 1e-6);
    }

    #[test]
    fn fitted_windows_cover_the_audio_and_stay_even() {
        assert_eq!(EncoderWindow::Full.frames(16_000), CHUNK_FRAMES);
        let fitted = EncoderWindow::Fitted { margin_secs: 1.0, min_secs: 5.0 };
        assert_eq!(fitted.frames(16_000), 500);
        assert_eq!(fitted.frames(16_000 * 7 + 5), 801 + 1);
        assert_eq!(fitted.frames(CHUNK_SAMPLES), CHUNK_FRAMES);
        for n in [0, 1, 999, 123_457] {
            assert_eq!(fitted.frames(n) % 2, 0);
        }
    }
}

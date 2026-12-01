//! Speech for vtuber-studio characters.
//!
//! Qwen3-TTS (Apache-2.0, <https://github.com/QwenLM/Qwen3-TTS>) is the
//! reference: its released weights run on our own candle code. Two halves
//! meet at the codec tokens:
//!
//! - [`talker`]: text (and a voice description or a speaker embedding) to
//!   codec tokens, 16 codebooks at 12.5 frames per second.
//! - [`codec`]: codec tokens to a 24 kHz waveform.
//!
//! The design is in `docs/design/voice.md`.

pub mod codec;
pub mod device;
pub mod talker;

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Codebooks per frame.
pub const NUM_CODEBOOKS: usize = 16;
/// Output sample rate of the codec, and the rate reference clips must have.
pub const SAMPLE_RATE: u32 = 24_000;
/// Codec frames per second.
pub const FRAME_RATE: f64 = 12.5;

/// One codec frame: a token for each codebook.
pub type Frame = [u32; NUM_CODEBOOKS];

/// Errors from the voice pipeline.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A file could not be read or written.
    #[error("{}: {source}", path.display())]
    Io { path: PathBuf, source: std::io::Error },
    /// A model or data file is malformed.
    #[error("bad file: {0}")]
    Format(String),
    /// The model files are not where they were looked for.
    #[error("model not found: {0}")]
    ModelNotFound(String),
    /// The request asks for something this model or port cannot do.
    #[error("unsupported: {0}")]
    Unsupported(String),
    /// Audio of the wrong kind (too short, wrong sample rate).
    #[error("audio: {0}")]
    Audio(String),
    /// A tensor operation failed.
    #[error(transparent)]
    Candle(#[from] candle_core::Error),
    /// The codec failed.
    #[error(transparent)]
    Codec(#[from] codec::Error),
}

impl Error {
    pub(crate) fn io(path: impl AsRef<Path>, source: std::io::Error) -> Self {
        Self::Io { path: path.as_ref().to_owned(), source }
    }
}

/// A language the talker is told to speak in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Language {
    /// Let the model tell from the text.
    Auto,
    Korean,
    Japanese,
    English,
    Chinese,
    German,
    French,
    Spanish,
    Italian,
    Portuguese,
    Russian,
}

impl Language {
    /// The key of `codec_language_id` in the model config (`None` for
    /// [`Language::Auto`]).
    pub fn codec_name(self) -> Option<&'static str> {
        Some(match self {
            Language::Auto => return None,
            Language::Korean => "korean",
            Language::Japanese => "japanese",
            Language::English => "english",
            Language::Chinese => "chinese",
            Language::German => "german",
            Language::French => "french",
            Language::Spanish => "spanish",
            Language::Italian => "italian",
            Language::Portuguese => "portuguese",
            Language::Russian => "russian",
        })
    }

    /// From an ISO 639-1 code (`"ko"`, `"ja"`, ...) or an English name.
    pub fn parse(s: &str) -> Option<Self> {
        let s = s.trim().to_ascii_lowercase();
        Some(match s.as_str() {
            "auto" => Language::Auto,
            "ko" | "kor" | "korean" => Language::Korean,
            "ja" | "jpn" | "japanese" => Language::Japanese,
            "en" | "eng" | "english" => Language::English,
            "zh" | "chi" | "chinese" => Language::Chinese,
            "de" | "german" => Language::German,
            "fr" | "french" => Language::French,
            "es" | "spanish" => Language::Spanish,
            "it" | "italian" => Language::Italian,
            "pt" | "portuguese" => Language::Portuguese,
            "ru" | "russian" => Language::Russian,
            _ => return None,
        })
    }
}

/// The tensor types callers choose devices and precisions with.
pub use candle_core::{DType, Device};
pub use device::{DeviceChoice, describe as describe_device, gpu_backends};
pub use talker::{Checkpoint, GenerateOptions, GenerationConfig, LoadOptions, Talker};

/// Mono audio.
#[derive(Debug, Clone, PartialEq)]
pub struct Audio {
    /// Samples in `[-1, 1]`.
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

impl Audio {
    pub fn new(samples: Vec<f32>, sample_rate: u32) -> Self {
        Self { samples, sample_rate }
    }

    pub fn duration_secs(&self) -> f64 {
        self.samples.len() as f64 / f64::from(self.sample_rate.max(1))
    }

    /// Reads a WAV file, averaging its channels.
    pub fn read_wav(path: impl AsRef<Path>) -> Result<Self, Error> {
        let wav = codec::Wav::read(path)?;
        Ok(Self { samples: wav.to_mono(), sample_rate: wav.sample_rate })
    }

    /// Writes a 16-bit PCM WAV file.
    pub fn write_wav(&self, path: impl AsRef<Path>) -> Result<(), Error> {
        codec::Wav::mono(self.sample_rate, self.samples.clone()).write(path, codec::SampleFormat::Pcm16)?;
        Ok(())
    }

    /// That this is a clip the speaker and codec encoders take: 24 kHz
    /// and every sample a number (a float WAV can hold NaN or infinity,
    /// which would make a NaN embedding).
    pub fn check_reference(&self) -> Result<(), Error> {
        if self.sample_rate != SAMPLE_RATE {
            return Err(Error::Audio(format!(
                "reference clips must be {SAMPLE_RATE} Hz, not {} Hz (resampling is not built yet)",
                self.sample_rate
            )));
        }
        if let Some(i) = self.samples.iter().position(|s| !s.is_finite()) {
            return Err(Error::Audio(format!("sample {i} of the reference clip is {}", self.samples[i])));
        }
        Ok(())
    }
}

/// A character's voice as the project stores it: how it was designed, the
/// clip that defines it, and the speaker embeddings the Base models read.
///
/// "Design once, then reuse": [`VoiceDesigner::design`] speaks a sample
/// sentence in a described voice; that clip becomes the reference, and
/// [`Speaker::embed`] turns it into the embedding a Base model speaks any
/// text with ([`Speaker::speak`]). Embeddings are per checkpoint (the 0.6B
/// and 1.7B Base models have different widths), so a profile holds one for
/// each model it has been prepared for; the clip can always make more.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VoiceProfile {
    /// Always `"vts-voice"`.
    pub format: String,
    /// Schema version, [`VoiceProfile::VERSION`].
    pub version: u32,
    pub name: String,
    /// The VoiceDesign instruction the voice was made from.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
    /// The clip that defines the voice.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<ReferenceClip>,
    /// Speaker embeddings, one per Base checkpoint.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub embeddings: Vec<SpeakerEmbedding>,
}

/// A recording of the voice and what it says.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReferenceClip {
    /// A 24 kHz WAV file, relative to the profile file's directory.
    pub audio: String,
    /// Its transcript (needed for in-context cloning, see `docs/design/voice.md`).
    pub text: String,
    pub language: Language,
    /// The seed it was generated with, if it was generated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// The clip as codec frames (what the codec encoder makes of it; the
    /// same for every 12 Hz model), for in-context cloning.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub frames: Vec<Frame>,
}

/// The speaker encoder's output for one Base checkpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpeakerEmbedding {
    /// The checkpoint's repository id, e.g. `Qwen/Qwen3-TTS-12Hz-0.6B-Base`.
    pub model: String,
    pub values: Vec<f32>,
}

impl VoiceProfile {
    pub const FORMAT: &'static str = "vts-voice";
    pub const VERSION: u32 = 1;

    /// An empty profile.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            format: Self::FORMAT.into(),
            version: Self::VERSION,
            name: name.into(),
            description: String::new(),
            reference: None,
            embeddings: Vec::new(),
        }
    }

    pub fn from_json(text: &str) -> Result<Self, Error> {
        let p: Self = serde_json::from_str(text).map_err(|e| Error::Format(format!("voice profile: {e}")))?;
        if p.format != Self::FORMAT || p.version != Self::VERSION {
            return Err(Error::Format(format!("voice profile: {} version {} is not supported", p.format, p.version)));
        }
        Ok(p)
    }

    /// The profile as JSON. A profile [`check`](Self::check) refuses
    /// (a NaN or infinite embedding value) would come out unreadable, since
    /// JSON has no such numbers: [`save`](Self::save) checks first.
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default()
    }

    /// That every embedding value is a finite number, so the profile reads
    /// back as it was written.
    pub fn check(&self) -> Result<(), Error> {
        for e in &self.embeddings {
            if let Some(v) = e.values.iter().find(|v| !v.is_finite()) {
                return Err(Error::Format(format!("voice {:?}: the {} embedding holds {v}", self.name, e.model)));
            }
        }
        Ok(())
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, Error> {
        let path = path.as_ref();
        Self::from_json(&std::fs::read_to_string(path).map_err(|e| Error::io(path, e))?)
    }

    /// Writes the profile, after [`check`](Self::check).
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), Error> {
        self.check()?;
        let path = path.as_ref();
        std::fs::write(path, self.to_json() + "\n").map_err(|e| Error::io(path, e))
    }

    /// The embedding for a checkpoint (`model` is its repository id).
    pub fn embedding(&self, model: &str) -> Option<&[f32]> {
        self.embeddings.iter().find(|e| e.model == model).map(|e| e.values.as_slice())
    }

    /// Adds or replaces the embedding for `model`.
    pub fn set_embedding(&mut self, model: &str, values: Vec<f32>) {
        self.embeddings.retain(|e| e.model != model);
        self.embeddings.push(SpeakerEmbedding { model: model.into(), values });
    }

    /// Reads the reference clip; `dir` is the profile file's directory.
    pub fn reference_audio(&self, dir: &Path) -> Result<Audio, Error> {
        let clip = self
            .reference
            .as_ref()
            .ok_or_else(|| Error::Unsupported(format!("voice {:?} has no reference clip", self.name)))?;
        Audio::read_wav(dir.join(&clip.audio))
    }
}

/// How an utterance is sampled.
#[derive(Debug, Clone)]
pub struct SpeakOptions {
    /// Seeds the sampler: the same seed, text and voice give the same audio.
    pub seed: u64,
    /// With a Base model, also show it the reference clip and its
    /// transcript (in-context cloning) when the voice has them, rather than
    /// only the speaker embedding (on by default: closer to the voice and
    /// fewer stray pauses, for a longer prompt; see `docs/design/voice.md`).
    pub in_context: bool,
    /// Arg-max decoding instead of the model's sampling: for parity checks
    /// only, since arg-max speech from these models soon stalls into silence.
    pub greedy: bool,
    /// Stop after this much audio; `None` allows 3 s plus 0.5 s per
    /// character of text. Always at least one frame (80 ms) and at most
    /// the model's `max_new_tokens`; a limit that is not a positive number
    /// (0, negative, NaN) means one frame, an infinite one the model's.
    pub max_seconds: Option<f64>,
}

impl Default for SpeakOptions {
    fn default() -> Self {
        Self { seed: 0, in_context: true, greedy: false, max_seconds: None }
    }
}

impl SpeakOptions {
    /// The most frames speaking `text` may make: `max_seconds` (or its
    /// default) in frames, within `[1, g.max_new_tokens - 1]` (the last
    /// token drawn is never a frame, see [`GenerateOptions::max_new_tokens`]).
    pub fn max_frames(&self, g: &GenerationConfig, text: &str) -> usize {
        let secs = self.max_seconds.unwrap_or(3.0 + 0.5 * text.chars().count() as f64);
        let most = g.max_new_tokens.saturating_sub(1).max(1);
        let frames = (secs * FRAME_RATE).ceil();
        // Clamped as a float: casting inf or 1e300 saturates and `+ 1`
        // would then overflow; NaN and negatives are not a length.
        if frames.is_nan() || frames < 1.0 {
            1
        } else if frames >= most as f64 {
            most
        } else {
            frames as usize
        }
    }

    fn generate_options(&self, g: &GenerationConfig, text: &str) -> GenerateOptions {
        // One codebook-0 token more than frames: the last one drawn either
        // ends the utterance or is where it is cut.
        let max_new_tokens = self.max_frames(g, text) + 1;
        let mut opts = if self.greedy {
            GenerateOptions::greedy(g, max_new_tokens)
        } else {
            GenerateOptions::from_config(g, self.seed)
        };
        opts.max_new_tokens = max_new_tokens;
        opts
    }
}

/// A talker and the codec decoder that turns its frames into audio.
struct Voice {
    talker: Talker,
    codec: codec::CodecDecoder,
}

impl Voice {
    fn load(checkpoint: Checkpoint, model_dir: Option<&Path>, opts: &LoadOptions) -> Result<Self, Error> {
        let dir = talker::hub::resolve(model_dir, checkpoint)?;
        device::check_room(&opts.device, device::load_bytes(&dir, opts))?;
        let load = || -> Result<Self, Error> {
            let talker = Talker::load(&dir, opts)?;
            let codec = codec::CodecDecoder::load(dir.join("speech_tokenizer"), &opts.device)?;
            Ok(Self { talker, codec })
        };
        load().map_err(|e| device::explain_out_of_memory(e, &opts.device))
    }

    /// Generates and decodes. `context` frames (an in-context reference)
    /// are decoded in front of the new ones, as the reference does, and
    /// their audio dropped.
    fn render(&self, req: &talker::Request, opts: &SpeakOptions, context: &[Frame]) -> Result<Utterance, Error> {
        self.render_with(req, opts, context, |_| true)
    }

    /// [`render`](Self::render), telling `on_frame` how many frames are
    /// made so far; generation stops when it returns `false`.
    fn render_with(
        &self,
        req: &talker::Request,
        opts: &SpeakOptions,
        context: &[Frame],
        mut on_frame: impl FnMut(usize) -> bool,
    ) -> Result<Utterance, Error> {
        let prompt = self.talker.prompt(req)?;
        let mut made = 0;
        let gen_opts = opts.generate_options(self.talker.generation_config(), req.text);
        let generation = self.talker.generate_from(&prompt, &gen_opts, |_| {
            made += 1;
            on_frame(made)
        })?;
        if generation.frames.is_empty() {
            return Ok(Utterance { audio: Audio::new(Vec::new(), SAMPLE_RATE), generation });
        }
        let all: Vec<u32> = context.iter().chain(&generation.frames).flatten().copied().collect();
        let codes = codec::Codes::new(NUM_CODEBOOKS, all)?;
        let mut samples = self.codec.decode(&codes)?;
        let cut = (context.len() * samples.len()) / codes.frames().max(1);
        samples.drain(..cut.min(samples.len()));
        Ok(Utterance { audio: Audio::new(samples, self.codec.sample_rate()), generation })
    }

    /// [`render`](Self::render) streamed: every `chunk` frames are decoded
    /// as soon as the talker has made them and handed to `on_audio`
    /// (generation stops when it returns `false`). `primed` is the codec
    /// state after the context frames; the samples equal a one-pass decode
    /// (`DecodeOptions { restart: None, .. }`), which is what `render` gives
    /// while context and new frames together stay within 300.
    fn render_stream(
        &self,
        req: &talker::Request,
        opts: &SpeakOptions,
        primed: codec::DecoderState,
        chunk: usize,
        mut on_audio: impl FnMut(&[f32]) -> bool,
    ) -> Result<Utterance, Error> {
        let prompt = self.talker.prompt(req)?;
        let gen_opts = opts.generate_options(self.talker.generation_config(), req.text);
        let mut state = primed;
        let mut pending: Vec<u32> = Vec::new();
        let mut samples: Vec<f32> = Vec::new();
        let mut failure: Option<Error> = None;
        let mut listening = true;
        let mut flush = |pending: &mut Vec<u32>, state: &mut codec::DecoderState| -> Result<bool, Error> {
            if pending.is_empty() {
                return Ok(true);
            }
            let codes = codec::Codes::new(NUM_CODEBOOKS, std::mem::take(pending))?;
            let wav = self.codec.decode_step(state, &codes)?;
            samples.extend_from_slice(&wav);
            Ok(on_audio(&wav))
        };
        let generation = self.talker.generate_from(&prompt, &gen_opts, |frame| {
            pending.extend_from_slice(frame);
            if pending.len() < chunk.max(1) * NUM_CODEBOOKS {
                return true;
            }
            match flush(&mut pending, &mut state) {
                Ok(go_on) => {
                    listening = go_on;
                    go_on
                }
                Err(e) => {
                    failure = Some(e);
                    false
                }
            }
        })?;
        if let Some(e) = failure {
            return Err(e);
        }
        if listening {
            flush(&mut pending, &mut state)?;
        }
        Ok(Utterance { audio: Audio::new(samples, self.codec.sample_rate()), generation })
    }
}

/// Audio and the frames it was decoded from.
#[derive(Debug, Clone)]
pub struct Utterance {
    pub audio: Audio,
    pub generation: talker::Generation,
}

/// Makes voices from descriptions (the 1.7B VoiceDesign model).
pub struct VoiceDesigner {
    voice: Voice,
}

impl VoiceDesigner {
    /// Loads the VoiceDesign model from `model_dir`, or from the Hugging Face
    /// cache.
    pub fn load(model_dir: Option<&Path>, opts: &LoadOptions) -> Result<Self, Error> {
        let voice = Voice::load(Checkpoint::VoiceDesign1_7B, model_dir, opts)?;
        if voice.talker.kind() != talker::ModelKind::VoiceDesign {
            return Err(Error::Unsupported(format!("{} is not a VoiceDesign model", voice.talker.dir().display())));
        }
        Ok(Self { voice })
    }

    pub fn talker(&self) -> &Talker {
        &self.voice.talker
    }

    /// Speaks `text` in the voice `description` describes.
    pub fn speak(
        &self,
        description: &str,
        text: &str,
        language: Language,
        opts: &SpeakOptions,
    ) -> Result<Utterance, Error> {
        self.speak_with_progress(description, text, language, opts, |_| true)
    }

    /// [`speak`](Self::speak), telling `on_frame` how many frames (80 ms
    /// each) are made so far, for a progress display; generation stops
    /// early when it returns `false`.
    pub fn speak_with_progress(
        &self,
        description: &str,
        text: &str,
        language: Language,
        opts: &SpeakOptions,
        on_frame: impl FnMut(usize) -> bool,
    ) -> Result<Utterance, Error> {
        let req = talker::Request {
            text,
            language,
            conditioning: talker::Conditioning::Description(description),
            non_streaming: true,
        };
        self.voice.render_with(&req, opts, &[], on_frame)
    }

    /// The most frames [`speak`](Self::speak) makes for `text`, at the
    /// options' length limit ([`SpeakOptions::max_frames`]).
    pub fn max_frames(&self, text: &str, opts: &SpeakOptions) -> usize {
        opts.max_frames(self.voice.talker.generation_config(), text)
    }

    /// Designs a voice: speaks `sample_text` in the described voice and
    /// returns a profile whose reference clip is that sample (saved as
    /// `audio_file`, relative to the profile; write it with
    /// [`Audio::write_wav`]).
    pub fn design(
        &self,
        name: &str,
        description: &str,
        sample_text: &str,
        language: Language,
        audio_file: &str,
        opts: &SpeakOptions,
    ) -> Result<(VoiceProfile, Utterance), Error> {
        self.design_with_progress(name, description, sample_text, language, audio_file, opts, |_| true)
    }

    /// [`design`](Self::design) with [`speak_with_progress`](Self::speak_with_progress)'s
    /// frame callback.
    #[allow(clippy::too_many_arguments, reason = "design's arguments and the callback")]
    pub fn design_with_progress(
        &self,
        name: &str,
        description: &str,
        sample_text: &str,
        language: Language,
        audio_file: &str,
        opts: &SpeakOptions,
        on_frame: impl FnMut(usize) -> bool,
    ) -> Result<(VoiceProfile, Utterance), Error> {
        let utterance = self.speak_with_progress(description, sample_text, language, opts, on_frame)?;
        let mut profile = VoiceProfile::new(name);
        profile.description = description.into();
        profile.reference = Some(ReferenceClip {
            audio: audio_file.into(),
            text: sample_text.into(),
            language,
            seed: (!opts.greedy).then_some(opts.seed),
            frames: Vec::new(),
        });
        Ok((profile, utterance))
    }
}

/// Speaks in a stored voice (a Base model with its speaker encoder, and
/// the codec encoder for in-context cloning).
pub struct Speaker {
    voice: Voice,
    /// The codec encoder, loaded the first time a clip is encoded
    /// ([`prepare`](Self::prepare)): speaking a prepared voice never needs
    /// it, and it would hold 0.2 GB (of a GPU's memory, on a GPU).
    encoder: std::sync::OnceLock<codec::CodecEncoder>,
    device: Device,
    checkpoint: Checkpoint,
    /// The codec state after the last voice's reference frames, so a
    /// stream in that voice starts without decoding the clip again.
    primed: std::sync::Mutex<Option<(Vec<Frame>, codec::DecoderState)>>,
}

impl Speaker {
    /// Loads a Base checkpoint from `model_dir`, or from the Hugging Face
    /// cache.
    pub fn load(checkpoint: Checkpoint, model_dir: Option<&Path>, opts: &LoadOptions) -> Result<Self, Error> {
        let voice = Voice::load(checkpoint, model_dir, opts)?;
        if voice.talker.kind() != talker::ModelKind::Base {
            return Err(Error::Unsupported(format!("{} is not a Base model", voice.talker.dir().display())));
        }
        if !codec::speech_tokenizer_in(&voice.talker.dir().join("speech_tokenizer")) {
            return Err(Error::ModelNotFound(format!("{} has no speech_tokenizer", voice.talker.dir().display())));
        }
        Ok(Self {
            voice,
            encoder: std::sync::OnceLock::new(),
            device: opts.device.clone(),
            checkpoint,
            primed: std::sync::Mutex::new(None),
        })
    }

    /// The codec encoder, loaded on first use.
    fn encoder(&self) -> Result<&codec::CodecEncoder, Error> {
        if let Some(encoder) = self.encoder.get() {
            return Ok(encoder);
        }
        let dir = self.voice.talker.dir().join("speech_tokenizer");
        let encoder = codec::CodecEncoder::load(dir, &self.device)
            .map_err(|e| device::explain_out_of_memory(e.into(), &self.device))?;
        // Two threads may both have loaded it; either copy will do.
        Ok(self.encoder.get_or_init(|| encoder))
    }

    pub fn talker(&self) -> &Talker {
        &self.voice.talker
    }

    pub fn checkpoint(&self) -> Checkpoint {
        self.checkpoint
    }

    /// The speaker embedding of a reference clip (24 kHz).
    pub fn embed(&self, reference: &Audio) -> Result<Vec<f32>, Error> {
        reference.check_reference()?;
        self.voice.talker.speaker_embedding(&reference.samples)
    }

    /// The codec frames of a reference clip (24 kHz).
    pub fn encode(&self, reference: &Audio) -> Result<Vec<Frame>, Error> {
        reference.check_reference()?;
        let codes = self.encoder()?.encode(&reference.samples)?;
        if codes.quantizers() != NUM_CODEBOOKS {
            return Err(Error::Format(format!("the codec encoder gave {} codebooks", codes.quantizers())));
        }
        Ok((0..codes.frames())
            .map(|i| {
                let mut f = [0u32; NUM_CODEBOOKS];
                f.copy_from_slice(codes.frame(i));
                f
            })
            .collect())
    }

    /// Gives `voice` this model's speaker embedding of `reference` (its
    /// reference clip) and, if missing, the clip's codec frames.
    pub fn prepare(&self, voice: &mut VoiceProfile, reference: &Audio) -> Result<(), Error> {
        let values = self.embed(reference)?;
        voice.set_embedding(self.checkpoint.repo_id(), values);
        if let Some(clip) = voice.reference.as_mut()
            && clip.frames.is_empty()
        {
            clip.frames = self.encode(reference)?;
        }
        Ok(())
    }

    /// Speaks `text` in `voice`, which must have been [prepared](Self::prepare)
    /// for this model.
    pub fn speak(&self, text: &str, language: Language, voice: &VoiceProfile) -> Result<Audio, Error> {
        Ok(self.speak_with(text, language, voice, &SpeakOptions::default())?.audio)
    }

    /// [`speak`](Self::speak) with sampling options, returning the frames too.
    pub fn speak_with(
        &self,
        text: &str,
        language: Language,
        voice: &VoiceProfile,
        opts: &SpeakOptions,
    ) -> Result<Utterance, Error> {
        let (req, context) = self.request(text, language, voice, opts)?;
        self.voice.render(&req, opts, context)
    }

    /// [`speak_with`](Self::speak_with), handing the audio to `on_audio` in
    /// pieces of `chunk_frames` frames (80 ms each) while the rest is still
    /// being generated; it returns `false` to stop. The returned utterance
    /// holds all the pieces.
    ///
    /// The pieces join into the samples of one causal pass over the
    /// reference frames and the new ones. [`speak_with`](Self::speak_with)
    /// decodes as the reference does, restarting every 300 frames
    /// ([`codec::Restart::REFERENCE`]): the two agree (to rounding) while
    /// the reference clip's frames and the new ones come to at most 300
    /// (24 s), and differ near and after that seam otherwise.
    pub fn speak_stream(
        &self,
        text: &str,
        language: Language,
        voice: &VoiceProfile,
        opts: &SpeakOptions,
        chunk_frames: usize,
        on_audio: impl FnMut(&[f32]) -> bool,
    ) -> Result<Utterance, Error> {
        let (req, context) = self.request(text, language, voice, opts)?;
        let primed = self.primed_state(context)?;
        self.voice.render_stream(&req, opts, primed, chunk_frames, on_audio)
    }

    /// The talker request for `text` in `voice`, and the reference frames
    /// it continues from (empty without in-context cloning).
    fn request<'a>(
        &self,
        text: &'a str,
        language: Language,
        voice: &'a VoiceProfile,
        opts: &SpeakOptions,
    ) -> Result<(talker::Request<'a>, &'a [Frame]), Error> {
        let model = self.checkpoint.repo_id();
        let embedding = voice.embedding(model).ok_or_else(|| {
            Error::Unsupported(format!("voice {:?} has no embedding for {model}; prepare it first", voice.name))
        })?;
        let clip = voice.reference.as_ref().filter(|c| opts.in_context && !c.frames.is_empty() && !c.text.is_empty());
        let (conditioning, context) = match clip {
            Some(c) => {
                (talker::Conditioning::Reference { embedding, text: &c.text, frames: &c.frames }, c.frames.as_slice())
            }
            None => (talker::Conditioning::SpeakerEmbedding(embedding), &[][..]),
        };
        Ok((talker::Request { text, language, conditioning, non_streaming: false }, context))
    }

    /// The codec state after decoding `context`, cached for the last one.
    /// The clip is decoded a few frames per pass ([`codec::CodecDecoder::prime`]),
    /// so priming takes no more memory than streaming, and without holding
    /// the cache's lock, so other streams need not wait for it.
    fn primed_state(&self, context: &[Frame]) -> Result<codec::DecoderState, Error> {
        let codec = &self.voice.codec;
        if context.is_empty() {
            return Ok(codec.new_state());
        }
        let cached = |cache: &Option<(Vec<Frame>, codec::DecoderState)>| {
            cache.as_ref().filter(|(frames, _)| frames.as_slice() == context).map(|(_, state)| state.clone())
        };
        if let Some(state) = cached(&self.primed.lock().unwrap_or_else(|e| e.into_inner())) {
            return Ok(state);
        }
        let mut state = codec.new_state();
        let codes = codec::Codes::new(NUM_CODEBOOKS, context.iter().flatten().copied().collect())?;
        codec.prime(&mut state, &codes)?;
        *self.primed.lock().unwrap_or_else(|e| e.into_inner()) = Some((context.to_vec(), state.clone()));
        Ok(state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_length_limit_is_a_frame_count_whatever_the_seconds() {
        let g = GenerationConfig { max_new_tokens: 8192, ..GenerationConfig::default() };
        let frames =
            |secs: Option<f64>| SpeakOptions { max_seconds: secs, ..SpeakOptions::default() }.max_frames(&g, "abc");
        // 3 s plus 0.5 s per character, in 80 ms frames, rounded up.
        assert_eq!(frames(None), 57);
        assert_eq!(frames(Some(1.0)), 13);
        assert_eq!(frames(Some(0.08)), 1);
        // No overflow, no panic: the model's limit, or one frame.
        for huge in [f64::INFINITY, 1e300, 1e30] {
            assert_eq!(frames(Some(huge)), 8191, "{huge}");
        }
        for nothing in [f64::NAN, -1.0, 0.0, f64::NEG_INFINITY] {
            assert_eq!(frames(Some(nothing)), 1, "{nothing}");
        }
        // The generation options draw one token more than the frames kept.
        let opts = SpeakOptions { max_seconds: Some(1.0), ..SpeakOptions::default() };
        assert_eq!(opts.generate_options(&g, "abc").max_new_tokens, 14);
        let greedy = SpeakOptions { greedy: true, max_seconds: Some(f64::INFINITY), ..SpeakOptions::default() };
        assert_eq!(greedy.generate_options(&g, "abc").max_new_tokens, 8192);
    }

    #[test]
    fn a_profile_that_would_not_read_back_is_not_saved() {
        let mut p = VoiceProfile::new("nan");
        p.set_embedding("Qwen/Qwen3-TTS-12Hz-0.6B-Base", vec![0.5, f32::NAN]);
        assert!(p.check().unwrap_err().to_string().contains("NaN"));
        let path = std::env::temp_dir().join(format!("vts-voice-nan-{}.voice.json", std::process::id()));
        assert!(p.save(&path).is_err() && !path.exists());
        // What it would have written does not load.
        assert!(VoiceProfile::from_json(&p.to_json()).is_err());
        p.set_embedding("Qwen/Qwen3-TTS-12Hz-0.6B-Base", vec![0.5, 1.0]);
        p.save(&path).unwrap();
        assert_eq!(VoiceProfile::load(&path).unwrap(), p);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn reference_clips_are_24_khz_numbers() {
        assert!(Audio::new(vec![0.0; 10], SAMPLE_RATE).check_reference().is_ok());
        assert!(Audio::new(vec![0.0; 10], 16_000).check_reference().unwrap_err().to_string().contains("16000 Hz"));
        let error = Audio::new(vec![0.0, f32::NAN, 0.0], SAMPLE_RATE).check_reference().unwrap_err().to_string();
        assert!(error.contains("sample 1"), "{error}");
        assert!(Audio::new(vec![f32::INFINITY], SAMPLE_RATE).check_reference().is_err());
    }
}

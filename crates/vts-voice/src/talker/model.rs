//! The Qwen3-TTS 12 Hz talker: text (with a voice description or a speaker
//! embedding) to codec frames of 16 tokens.
//!
//! Ported from `qwen_tts/core/models/modeling_qwen3_tts.py` (Qwen3-TTS,
//! Apache-2.0): `Qwen3TTSTalkerForConditionalGeneration` (its `forward`
//! during generation), `Qwen3TTSTalkerCodePredictorModelForConditionalGeneration`,
//! `Qwen3TTSTalkerResizeMLP` and the prompt layout of
//! `Qwen3TTSForConditionalGeneration.generate`; the chat templates come from
//! `qwen_tts/inference/qwen3_tts_model.py` (`_build_assistant_text`,
//! `_build_instruct_text`).
//!
//! One frame is made in two steps. The talker (a 28-layer Qwen3 decoder)
//! reads the sum of the previous frame's 16 token embeddings plus one text
//! position and predicts codebook 0. The code predictor (a 5-layer decoder)
//! then reads the talker's last hidden state and that token and predicts
//! codebooks 1 to 15 one after another, each with its own embedding table
//! and output head.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use super::linear::Linear;
use candle_core::{DType, Device, IndexOp, Module, Tensor};

use super::config::{DecoderConfigWithGroups, GenerationConfig, ModelConfig, ModelKind};
use super::decoder::{Decoder, KvCache};
use super::sampling::{self, Rng, Sampling};
use super::speaker::SpeakerEncoder;
use super::tokenizer::TextTokenizer;
use super::weights::{SafeTensors, Weights};
use crate::{Error, Frame, Language, NUM_CODEBOOKS};

/// What the talker speaks as.
#[derive(Debug, Clone, Copy)]
pub enum Conditioning<'a> {
    /// A VoiceDesign model reads a natural-language description of the voice
    /// (`instruct`).
    Description(&'a str),
    /// A Base model reads a speaker embedding from its speaker encoder (the
    /// x-vector prompt).
    SpeakerEmbedding(&'a [f32]),
    /// A Base model reads the speaker embedding and, in context, a reference
    /// clip's transcript and codec frames, and continues in that voice (the
    /// reference's ICL prompt).
    Reference { embedding: &'a [f32], text: &'a str, frames: &'a [Frame] },
    /// Neither: the model picks a voice on its own.
    Nothing,
}

/// One utterance to generate.
#[derive(Debug, Clone, Copy)]
pub struct Request<'a> {
    pub text: &'a str,
    pub language: Language,
    pub conditioning: Conditioning<'a>,
    /// Feed the whole text up front (`true`, the VoiceDesign default) or one
    /// text token per frame alongside the codec (`false`, the Base default).
    pub non_streaming: bool,
}

/// How tokens are chosen and when generation stops.
#[derive(Debug, Clone)]
pub struct GenerateOptions {
    /// Codebook 0 (the talker).
    pub talker: Sampling,
    /// Codebooks 1–15 (the code predictor).
    pub predictor: Sampling,
    pub repetition_penalty: f32,
    /// At most this many codebook-0 tokens are drawn, the end token
    /// included (as `max_new_tokens`); a frame is kept for every one but the
    /// last.
    pub max_new_tokens: usize,
    pub seed: u64,
}

impl GenerateOptions {
    /// The sampling of `generation_config.json`.
    pub fn from_config(g: &GenerationConfig, seed: u64) -> Self {
        Self {
            talker: Sampling { do_sample: g.do_sample, temperature: g.temperature, top_k: g.top_k, top_p: g.top_p },
            predictor: Sampling {
                do_sample: g.subtalker_dosample,
                temperature: g.subtalker_temperature,
                top_k: g.subtalker_top_k,
                top_p: g.subtalker_top_p,
            },
            repetition_penalty: g.repetition_penalty,
            max_new_tokens: g.max_new_tokens,
            seed,
        }
    }

    /// Arg-max everywhere (the repetition penalty still applies, as with
    /// `do_sample=False` in the reference).
    pub fn greedy(g: &GenerationConfig, max_new_tokens: usize) -> Self {
        Self {
            talker: Sampling::GREEDY,
            predictor: Sampling::GREEDY,
            repetition_penalty: g.repetition_penalty,
            max_new_tokens,
            seed: 0,
        }
    }
}

/// The talker's input sequence for one request.
pub struct Prompt {
    /// `(1, length, hidden)`: everything before the first frame.
    pub embeds: Tensor,
    /// `(1, n, hidden)`: added to the input of frame `i` while `i < n`.
    pub trailing: Tensor,
    /// `(1, 1, hidden)`: added once `trailing` runs out.
    pub tts_pad: Tensor,
}

/// The frames of one utterance and where the time went.
#[derive(Debug, Clone, Default)]
pub struct Generation {
    pub frames: Vec<Frame>,
    /// Whether the model ended the utterance itself (it may also have been
    /// cut at `max_new_tokens` or by the frame callback).
    pub finished: bool,
    /// The prompt pass.
    pub prefill: Duration,
    /// The talker's steps (codebook 0).
    pub talker: Duration,
    /// The code predictor (codebooks 1–15).
    pub predictor: Duration,
}

impl Generation {
    /// Seconds of audio the frames make.
    pub fn audio_secs(&self) -> f64 {
        self.frames.len() as f64 / crate::FRAME_RATE
    }

    /// Generation time over audio time (below 1 is faster than real time).
    pub fn real_time_factor(&self) -> f64 {
        let secs = (self.prefill + self.talker + self.predictor).as_secs_f64();
        if self.frames.is_empty() { f64::INFINITY } else { secs / self.audio_secs() }
    }
}

/// Device and precision to run in.
#[derive(Debug, Clone)]
pub struct LoadOptions {
    pub device: Device,
    /// Activations (and weights, unless they are kept compact); f32 by
    /// default.
    pub dtype: DType,
    /// In f32, keep the checkpoint's bf16 matrices in bf16 and widen them
    /// inside each product (see [`super::linear`]): the same f32 arithmetic
    /// on the same values, in half the memory (on the CPU also about half
    /// the time; on a GPU this is what fits the 1.7B models on an 8 GB
    /// card). `false` widens them once at load, as the reference does.
    pub compact_weights: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self { device: Device::Cpu, dtype: DType::F32, compact_weights: true }
    }
}

impl LoadOptions {
    /// On `device`, in its default precision
    /// ([`crate::device::default_dtype`]: f32 on the CPU, bf16 on a GPU).
    pub fn on(device: Device) -> Self {
        let dtype = crate::device::default_dtype(&device);
        Self { device, dtype, compact_weights: true }
    }

    /// On the device `choice` picks ([`DeviceChoice::Auto`]: a GPU when
    /// this build has one and the machine too, else the CPU).
    ///
    /// [`DeviceChoice::Auto`]: crate::DeviceChoice::Auto
    pub fn choose(choice: crate::DeviceChoice) -> Result<Self, Error> {
        Ok(Self::on(choice.device()?))
    }
}

struct CodePredictor {
    /// `small_to_mtp_projection`: talker width to predictor width (1.7B).
    projection: Option<Linear>,
    decoder: Decoder,
    /// Codebooks 1–15: `(2048, talker hidden)` each.
    embeddings: Vec<Tensor>,
    heads: Vec<Linear>,
    dtype: DType,
}

impl CodePredictor {
    fn load(w: &Weights, cfg: &DecoderConfigWithGroups, talker_hidden: usize) -> Result<Self, Error> {
        let d = &cfg.decoder;
        let groups = cfg.num_code_groups;
        if groups != NUM_CODEBOOKS {
            return Err(Error::Unsupported(format!("{groups} code groups (this crate is built for {NUM_CODEBOOKS})")));
        }
        let projection = if w.contains("small_to_mtp_projection.weight") {
            Some(w.linear("small_to_mtp_projection", talker_hidden, d.hidden_size, true)?)
        } else if d.hidden_size != talker_hidden {
            return Err(Error::Format("code predictor width differs but has no projection".into()));
        } else {
            None
        };
        let model = w.pp("model");
        let embeddings = (0..groups - 1)
            .map(|i| model.matrix(&format!("codec_embedding.{i}.weight"), (d.vocab_size, talker_hidden)))
            .collect::<Result<Vec<_>, _>>()?;
        let heads = (0..groups - 1)
            .map(|i| w.linear(&format!("lm_head.{i}"), d.hidden_size, d.vocab_size, false))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { projection, decoder: Decoder::load(&model, d)?, embeddings, heads, dtype: w.dtype })
    }

    fn project(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        match &self.projection {
            Some(p) => p.forward(x),
            None => Ok(x.clone()),
        }
    }

    /// The 15 heads' logits for one frame whose codes are given (teacher
    /// forcing), for parity checks.
    fn trace(&self, talker_hidden: &Tensor, code0_embed: &Tensor, codes: &[u32]) -> Result<Vec<Tensor>, Error> {
        let mut cache = KvCache::new();
        let x = self.project(&Tensor::cat(&[talker_hidden, code0_embed], 1)?)?;
        let mut h = self.decoder.forward(&x, &mut cache)?.i((.., 1..2, ..))?;
        let mut out = Vec::with_capacity(NUM_CODEBOOKS - 1);
        for (g, (head, &code)) in self.heads.iter().zip(codes).enumerate() {
            out.push(head.forward(&h)?.flatten_all()?);
            if g + 1 < NUM_CODEBOOKS - 1 {
                let e = embed_rows(&self.embeddings[g], &[code])?.to_dtype(self.dtype)?;
                h = self.decoder.forward(&self.project(&e)?, &mut cache)?;
            }
        }
        Ok(out)
    }

    /// Codebooks 1–15 for one frame, and the sum of their embeddings (in
    /// the talker's width, to add to codebook 0's).
    fn predict(
        &self,
        talker_hidden: &Tensor,
        code0_embed: &Tensor,
        sampling: &Sampling,
        rng: &mut Rng,
    ) -> Result<([u32; NUM_CODEBOOKS - 1], Tensor), Error> {
        let mut cache = KvCache::new();
        let x = self.project(&Tensor::cat(&[talker_hidden, code0_embed], 1)?)?;
        let mut h = self.decoder.forward(&x, &mut cache)?.i((.., 1..2, ..))?;
        let mut codes = [0u32; NUM_CODEBOOKS - 1];
        let mut sum: Option<Tensor> = None;
        for (g, slot) in codes.iter_mut().enumerate() {
            let mut logits: Vec<f32> = self.heads[g].forward(&h)?.flatten_all()?.to_dtype(DType::F32)?.to_vec1()?;
            let code = sampling::choose(&mut logits, sampling, rng);
            *slot = code;
            let e = embed_rows(&self.embeddings[g], &[code])?.to_dtype(self.dtype)?;
            sum = Some(match sum {
                None => e.clone(),
                Some(s) => (s + &e)?,
            });
            if g + 1 < NUM_CODEBOOKS - 1 {
                h = self.decoder.forward(&self.project(&e)?, &mut cache)?;
            }
        }
        let sum = sum.ok_or_else(|| Error::Format("no code groups".into()))?;
        Ok((codes, sum))
    }
}

/// `table[ids]` as `(1, ids.len(), dim)`.
fn embed_rows(table: &Tensor, ids: &[u32]) -> candle_core::Result<Tensor> {
    let idx = Tensor::new(ids, table.device())?;
    table.index_select(&idx, 0)?.unsqueeze(0)
}

/// A loaded talker: weights, tokenizer and the model's own settings.
pub struct Talker {
    dir: PathBuf,
    config: ModelConfig,
    kind: ModelKind,
    generation: GenerationConfig,
    tokenizer: TextTokenizer,
    dtype: DType,
    device: Device,
    /// `(text vocab, text hidden)`, in its stored precision.
    text_embedding: Tensor,
    text_fc1: Linear,
    text_fc2: Linear,
    codec_embedding: Tensor,
    decoder: Decoder,
    codec_head: Linear,
    predictor: CodePredictor,
    speaker_encoder: Option<SpeakerEncoder>,
}

impl Talker {
    /// Loads a model directory (a Hugging Face snapshot of one of the
    /// Qwen3-TTS 12 Hz checkpoints).
    pub fn load(dir: &Path, opts: &LoadOptions) -> Result<Self, Error> {
        let config = ModelConfig::from_file(&dir.join("config.json"))?;
        let kind = config.kind()?;
        let generation = GenerationConfig::from_file_or_default(&dir.join("generation_config.json"))?;
        let tokenizer = TextTokenizer::from_dir(dir)?;
        let file = SafeTensors::open(&dir.join("model.safetensors"))?;
        let root = Weights::new(&file, opts.dtype, &opts.device, opts.compact_weights);
        let tc = &config.talker_config;
        let hidden = tc.decoder.hidden_size;
        let t = root.pp("talker");
        let m = t.pp("model");
        let text_shape = (tc.text_vocab_size, tc.text_hidden_size);
        let text_embedding = m.matrix("text_embedding.weight", text_shape)?;
        // The speaker encoder runs once per reference clip and is small: it
        // stays in f32 at any precision, so a voice's embedding is the same
        // whatever the talker runs in.
        let speaker_encoder = match (&config.speaker_encoder_config, kind) {
            (Some(cfg), ModelKind::Base) => {
                let f32_root = Weights::new(&file, DType::F32, &opts.device, false);
                Some(SpeakerEncoder::load(&f32_root.pp("speaker_encoder"), cfg)?)
            }
            _ => None,
        };
        Ok(Self {
            text_fc1: t.linear("text_projection.linear_fc1", tc.text_hidden_size, tc.text_hidden_size, true)?,
            text_fc2: t.linear("text_projection.linear_fc2", tc.text_hidden_size, hidden, true)?,
            codec_embedding: m.matrix("codec_embedding.weight", (tc.decoder.vocab_size, hidden))?,
            decoder: Decoder::load(&m, &tc.decoder)?,
            codec_head: t.linear("codec_head", hidden, tc.decoder.vocab_size, false)?,
            predictor: CodePredictor::load(&t.pp("code_predictor"), &tc.code_predictor_config, hidden)?,
            speaker_encoder,
            text_embedding,
            dir: dir.to_owned(),
            config,
            kind,
            generation,
            tokenizer,
            dtype: opts.dtype,
            device: opts.device.clone(),
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn kind(&self) -> ModelKind {
        self.kind
    }

    /// The model's `generation_config.json`.
    pub fn generation_config(&self) -> &GenerationConfig {
        &self.generation
    }

    pub fn tokenizer(&self) -> &TextTokenizer {
        &self.tokenizer
    }

    /// The talker's hidden size (also the speaker embedding's length).
    pub fn hidden_size(&self) -> usize {
        self.decoder.hidden_size()
    }

    /// The speaker encoder (Base models).
    pub fn speaker_encoder(&self) -> Option<&SpeakerEncoder> {
        self.speaker_encoder.as_ref()
    }

    /// The talker's decoder stack, for parity checks.
    pub fn decoder(&self) -> &Decoder {
        &self.decoder
    }

    /// `text_projection(text_embedding(ids))`: `(1, n, hidden)`.
    pub fn text_embed(&self, ids: &[u32]) -> Result<Tensor, Error> {
        let x = embed_rows(&self.text_embedding, ids)?.to_dtype(self.dtype)?;
        let x = candle_nn::ops::silu(&self.text_fc1.forward(&x)?)?;
        Ok(self.text_fc2.forward(&x)?)
    }

    /// `codec_embedding(ids)`: `(1, n, hidden)`.
    pub fn codec_embed(&self, ids: &[u32]) -> Result<Tensor, Error> {
        Ok(embed_rows(&self.codec_embedding, ids)?.to_dtype(self.dtype)?)
    }

    /// The talker input of whole frames: each frame's 16 token embeddings
    /// summed, `(1, frames, hidden)`.
    pub fn frame_embeds(&self, frames: &[Frame]) -> Result<Tensor, Error> {
        let column = |g: usize| frames.iter().map(|f| f[g]).collect::<Vec<u32>>();
        let mut sum = embed_rows(&self.codec_embedding, &column(0))?.to_dtype(self.dtype)?;
        for g in 1..NUM_CODEBOOKS {
            let e = embed_rows(&self.predictor.embeddings[g - 1], &column(g))?.to_dtype(self.dtype)?;
            sum = (sum + e)?;
        }
        Ok(sum)
    }

    /// Builds the talker input exactly as `Qwen3TTSForConditionalGeneration.generate`
    /// does for one sample.
    pub fn prompt(&self, req: &Request) -> Result<Prompt, Error> {
        let tc = &self.config.talker_config;
        let ids = self
            .tokenizer
            .encode(&format!("<|im_start|>assistant\n{}<|im_end|>\n<|im_start|>assistant\n", req.text))?;
        if ids.len() < 9 {
            return Err(Error::Unsupported("the text to speak is empty".into()));
        }
        let text_ids = &ids[3..ids.len() - 5];

        let specials = self.text_embed(&[
            self.config.tts_bos_token_id,
            self.config.tts_eos_token_id,
            self.config.tts_pad_token_id,
        ])?;
        let tts_bos = specials.i((.., 0..1, ..))?;
        let tts_eos = specials.i((.., 1..2, ..))?;
        let tts_pad = specials.i((.., 2..3, ..))?;

        let language_id =
            match req.language.codec_name() {
                None => None,
                Some(name) => Some(*tc.codec_language_id.get(name).ok_or_else(|| {
                    Error::Unsupported(format!("{} does not speak {name}", self.config.tts_model_size))
                })?),
            };
        let prefill: Vec<u32> = match language_id {
            None => vec![tc.codec_nothink_id, tc.codec_think_bos_id, tc.codec_think_eos_id],
            Some(lang) => vec![tc.codec_think_id, tc.codec_think_bos_id, lang, tc.codec_think_eos_id],
        };
        let mut codec_parts = vec![self.codec_embed(&prefill)?];
        let mut instruct = None;
        match req.conditioning {
            Conditioning::SpeakerEmbedding(e) | Conditioning::Reference { embedding: e, .. } => {
                if e.len() != self.hidden_size() {
                    return Err(Error::Unsupported(format!(
                        "a speaker embedding of {} values for a talker of width {}",
                        e.len(),
                        self.hidden_size()
                    )));
                }
                let e = Tensor::from_slice(e, (1, 1, e.len()), &self.device)?.to_dtype(self.dtype)?;
                codec_parts.push(e);
            }
            Conditioning::Description(d) if !d.is_empty() => {
                let ids = self.tokenizer.encode(&format!("<|im_start|>user\n{d}<|im_end|>\n"))?;
                instruct = Some(self.text_embed(&ids)?);
            }
            Conditioning::Description(_) | Conditioning::Nothing => {}
        }
        codec_parts.push(self.codec_embed(&[tc.codec_pad_id, tc.codec_bos_id])?);
        let codec_input = Tensor::cat(&codec_parts, 1)?;
        let l = codec_input.dim(1)?;

        let role = self.text_embed(&ids[..3])?;
        let pads = tts_pad.broadcast_as((1, l - 2, self.hidden_size()))?;
        let head = (Tensor::cat(&[&pads, &tts_bos], 1)? + codec_input.i((.., ..l - 1, ..))?)?;
        let mut parts = Vec::with_capacity(4);
        if let Some(instruct) = instruct {
            parts.push(instruct);
        }
        parts.push(role);
        parts.push(head);
        let trailing = if let Conditioning::Reference { text, frames, .. } = req.conditioning {
            // generate_icl_prompt: the reference transcript and the new text
            // as one text stream, beside the reference frames after a codec
            // BOS.
            if frames.is_empty() {
                return Err(Error::Unsupported("a reference with no codec frames".into()));
            }
            let ref_ids = self.tokenizer.encode(&format!("<|im_start|>assistant\n{text}<|im_end|>\n"))?;
            if ref_ids.len() < 6 {
                return Err(Error::Unsupported("the reference transcript is empty".into()));
            }
            let all: Vec<u32> = ref_ids[3..ref_ids.len() - 2].iter().chain(text_ids).copied().collect();
            let text = Tensor::cat(&[&self.text_embed(&all)?, &tts_eos], 1)?;
            let codec = Tensor::cat(&[&self.codec_embed(&[tc.codec_bos_id])?, &self.frame_embeds(frames)?], 1)?;
            let (t1, t2) = (text.dim(1)?, codec.dim(1)?);
            if req.non_streaming {
                parts.push((text + self.codec_embed(&vec![tc.codec_pad_id; t1])?)?);
                parts.push(codec.broadcast_add(&tts_pad)?);
                tts_pad.clone()
            } else if t1 > t2 {
                parts.push((text.i((.., ..t2, ..))? + codec)?);
                text.i((.., t2.., ..))?
            } else {
                let pads = tts_pad.broadcast_as((1, t2 - t1, self.hidden_size()))?;
                parts.push((Tensor::cat(&[&text, &pads], 1)? + codec)?);
                tts_pad.clone()
            }
        } else if req.non_streaming {
            let text = Tensor::cat(&[&self.text_embed(text_ids)?, &tts_eos], 1)?;
            let pad_ids = vec![tc.codec_pad_id; text_ids.len() + 1];
            parts.push((text + self.codec_embed(&pad_ids)?)?);
            parts.push((&tts_pad + self.codec_embed(&[tc.codec_bos_id])?)?);
            tts_pad.clone()
        } else {
            parts.push((self.text_embed(&text_ids[..1])? + codec_input.i((.., l - 1.., ..))?)?);
            Tensor::cat(&[&self.text_embed(&text_ids[1..])?, &tts_eos], 1)?
        };
        Ok(Prompt { embeds: Tensor::cat(&parts, 1)?, trailing, tts_pad })
    }

    /// Generates the codec frames of one request.
    pub fn generate(&self, req: &Request, opts: &GenerateOptions) -> Result<Generation, Error> {
        let prompt = self.prompt(req)?;
        self.generate_from(&prompt, opts, |_| true)
    }

    /// Generates from a built prompt, handing each frame to `on_frame` as it
    /// is made; generation stops early when it returns `false`.
    pub fn generate_from(
        &self,
        prompt: &Prompt,
        opts: &GenerateOptions,
        mut on_frame: impl FnMut(&Frame) -> bool,
    ) -> Result<Generation, Error> {
        let tc = &self.config.talker_config;
        let eos = tc.codec_eos_token_id;
        let vocab = tc.decoder.vocab_size;
        let mut rng = Rng::new(opts.seed);
        let mut cache = KvCache::new();
        let mut out = Generation::default();
        let mut history: Vec<u32> = Vec::new();

        let clock = Instant::now();
        let hidden = self.decoder.forward(&prompt.embeds, &mut cache)?;
        let mut last = hidden.i((.., hidden.dim(1)? - 1.., ..))?;
        out.prefill = clock.elapsed();
        let trailing_len = prompt.trailing.dim(1)?;
        for step in 0..opts.max_new_tokens {
            let clock = Instant::now();
            let mut logits: Vec<f32> =
                self.codec_head.forward(&last)?.flatten_all()?.to_dtype(DType::F32)?.to_vec1()?;
            sampling::repetition_penalty(&mut logits, &history, opts.repetition_penalty);
            if step < 2 {
                // min_new_tokens = 2.
                logits[eos as usize] = f32::NEG_INFINITY;
            }
            // The control tokens (the top 1024 of the codec vocabulary) other
            // than the end token are never generated.
            for (i, l) in logits.iter_mut().enumerate().skip(vocab.saturating_sub(1024)) {
                if i != eos as usize {
                    *l = f32::NEG_INFINITY;
                }
            }
            let code0 = sampling::choose(&mut logits, &opts.talker, &mut rng);
            out.talker += clock.elapsed();
            if code0 == eos {
                out.finished = true;
                break;
            }
            if step + 1 == opts.max_new_tokens {
                break;
            }
            history.push(code0);

            let clock = Instant::now();
            let code0_embed = self.codec_embed(&[code0])?;
            let (rest, rest_sum) = self.predictor.predict(&last, &code0_embed, &opts.predictor, &mut rng)?;
            let mut frame = [0u32; NUM_CODEBOOKS];
            frame[0] = code0;
            frame[1..].copy_from_slice(&rest);
            out.frames.push(frame);
            out.predictor += clock.elapsed();
            if !on_frame(&frame) {
                break;
            }

            let clock = Instant::now();
            let text =
                if step < trailing_len { prompt.trailing.i((.., step..step + 1, ..))? } else { prompt.tts_pad.clone() };
            let input = ((code0_embed + rest_sum)? + text)?;
            last = self.decoder.forward(&input, &mut cache)?;
            out.talker += clock.elapsed();
        }
        Ok(out)
    }

    /// The prefill pass alone, for parity checks: each layer's input and
    /// the final normed hidden states, and the first codebook-0 logits.
    pub fn prefill_trace(&self, prompt: &Prompt) -> Result<(Vec<Tensor>, Tensor), Error> {
        let mut cache = KvCache::new();
        let mut states = Vec::new();
        let hidden = self.decoder.forward_with(&prompt.embeds, &mut cache, |_, h| {
            states.push(h.clone());
            Ok(())
        })?;
        let last = hidden.i((.., hidden.dim(1)? - 1.., ..))?;
        let logits = self.codec_head.forward(&last)?.squeeze(1)?.squeeze(0)?;
        Ok((states, logits))
    }

    /// The code predictor's 15 head logits for the first frame of `prompt`,
    /// fed the given frame's codes (teacher forcing); for parity checks.
    pub fn predictor_trace(&self, prompt: &Prompt, frame: &Frame) -> Result<Vec<Tensor>, Error> {
        let mut cache = KvCache::new();
        let hidden = self.decoder.forward(&prompt.embeds, &mut cache)?;
        let last = hidden.i((.., hidden.dim(1)? - 1.., ..))?;
        self.predictor.trace(&last, &self.codec_embed(&frame[..1])?, &frame[1..])
    }

    /// The speaker embedding of a 24 kHz mono clip (Base models).
    pub fn speaker_embedding(&self, samples: &[f32]) -> Result<Vec<f32>, Error> {
        let enc = self.speaker_encoder.as_ref().ok_or_else(|| {
            Error::Unsupported(format!("{} has no speaker encoder (only Base models do)", self.config.tts_model_type))
        })?;
        enc.embed(samples)
    }
}

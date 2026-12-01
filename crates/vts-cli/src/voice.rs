//! `vts voice`: design a voice from a description (or a character card)
//! once, then say any Korean or Japanese text in it; plus the codec on its
//! own and a speaker-similarity check (`docs/design/voice.md`).
//!
//! Qwen3-TTS checkpoints are read from the Hugging Face cache
//! (`$HF_HUB_CACHE`, `$HF_HOME/hub`, `~/.cache/huggingface/hub`) or the
//! cache `--hf-cache` names; nothing is downloaded.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Args, Subcommand, ValueEnum};
use vts_persona::Card;
use vts_voice::codec::{CodecDecoder, CodecEncoder, Codes, SampleFormat, Wav};
use vts_voice::talker::{SpeakerEncoder, hub};
use vts_voice::{
    Audio, Checkpoint, DType, Device, DeviceChoice, Language, LoadOptions, SpeakOptions, Speaker, Utterance,
    VoiceDesigner, VoiceProfile, describe_device,
};

use crate::persona;

/// Where the checkpoints are, where they run and how they load.
#[derive(Args, Debug, Clone, Default)]
pub struct ModelArgs {
    /// A Hugging Face hub cache to find the Qwen3-TTS checkpoints in,
    /// instead of the usual one.
    #[arg(long, global = true, value_name = "DIR")]
    pub hf_cache: Option<PathBuf>,
    /// Where the models run: auto (a GPU when this build has CUDA or Metal
    /// and the machine has one, else the CPU), cpu, cuda, cuda:N or metal.
    #[arg(long, global = true, value_name = "DEVICE", env = "VTS_DEVICE", default_value = "auto")]
    pub device: DeviceChoice,
    /// The talker's precision: f32 (the reference's arithmetic; the default
    /// on the CPU) or bf16 (the default on a GPU: four to five times
    /// faster there, the same intelligibility).
    #[arg(long, global = true, value_name = "DTYPE", value_parser = parse_dtype)]
    pub dtype: Option<DType>,
    /// Widen the bf16 weights to f32 at load (twice the memory; the same
    /// results).
    #[arg(long, global = true)]
    pub f32_weights: bool,
}

impl ModelArgs {
    /// The device and precision to load the checkpoint in `model_dir` with
    /// (`auto` takes the GPU only when it has room for that model); says
    /// which on stderr.
    pub fn load_options(&self, model_dir: &Path) -> Result<LoadOptions> {
        let mut options = LoadOptions::choose_for(self.device, model_dir)?;
        if let Some(dtype) = self.dtype {
            options.dtype = dtype;
        }
        options.compact_weights = !self.f32_weights;
        eprintln!("running on the {} in {:?}", describe_device(&options.device), options.dtype);
        Ok(options)
    }

    /// The device for the codec or the speaker encoder alone, which run in
    /// f32 whatever `--dtype` says; says which on stderr.
    pub fn f32_device(&self, what: &str) -> Result<Device> {
        let device = self.device.device()?;
        eprintln!("running {what} on the {} in F32", describe_device(&device));
        Ok(device)
    }

    /// The checkpoint's snapshot directory.
    pub fn locate(&self, checkpoint: Checkpoint) -> Result<PathBuf> {
        let found = match &self.hf_cache {
            Some(cache) => hub::find_snapshot_in(cache, checkpoint.repo_id()),
            None => checkpoint.locate(),
        };
        found.with_context(|| {
            format!(
                "cannot find {} (download it with `hf download {}`, or point --hf-cache at a cache that has it)",
                checkpoint.repo_id(),
                checkpoint.repo_id()
            )
        })
    }
}

/// The Base model that speaks stored voices.
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum Base {
    /// Qwen3-TTS-12Hz-0.6B-Base: about real time on a CPU, 2.4 GB.
    #[value(name = "0.6b")]
    Small,
    /// Qwen3-TTS-12Hz-1.7B-Base: closer to the voice, 4.4 GB.
    #[value(name = "1.7b")]
    Large,
}

impl Base {
    pub fn checkpoint(self) -> Checkpoint {
        match self {
            Base::Small => Checkpoint::Base0_6B,
            Base::Large => Checkpoint::Base1_7B,
        }
    }
}

#[derive(Args)]
pub struct VoiceArgs {
    #[command(flatten)]
    models: ModelArgs,
    #[command(subcommand)]
    command: VoiceCommand,
}

#[derive(Subcommand)]
enum VoiceCommand {
    /// Design a voice: the VoiceDesign model speaks a sample sentence in the
    /// described voice; that clip becomes the voice. Writes the profile and,
    /// beside it, the clip (`mika.voice.json` and `mika.wav`).
    Design {
        /// The voice in words (English works best), e.g. "Female, about 17,
        /// bright and clear, a little fast".
        #[arg(long, required_unless_present = "card", conflicts_with = "card")]
        description: Option<String>,
        /// Take the description, the sample sentence (the card's first example
        /// line), the language and the name from a character card.
        #[arg(long, value_name = "CARD")]
        card: Option<PathBuf>,
        /// The sample sentence the voice is designed with.
        #[arg(long, required_unless_present = "card")]
        text: Option<String>,
        /// ko or ja (default: the card's language, else ko).
        #[arg(long, value_name = "LANG")]
        lang: Option<String>,
        /// The profile to write (`.voice.json`).
        #[arg(short, long, value_name = "PROFILE")]
        out: PathBuf,
        /// The voice's name (default: the card's romanized name, else the
        /// file's).
        #[arg(long)]
        name: Option<String>,
        /// Seeds the sampler: another seed gives another voice.
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Also prepare the voice for this Base model (its speaker embedding
        /// and the clip's codec frames), so `say` can use it at once.
        #[arg(long, value_enum, default_value = "0.6b")]
        prepare: Option<Base>,
        /// Do not prepare the voice for a Base model.
        #[arg(long, conflicts_with = "prepare")]
        no_prepare: bool,
    },
    /// Say text in a stored voice (a Base model), or straight from a
    /// description (the VoiceDesign model); writes a 24 kHz WAV.
    Say {
        /// The voice profile (`.voice.json`).
        #[arg(long, value_name = "PROFILE", required_unless_present = "description", conflicts_with = "description")]
        voice: Option<PathBuf>,
        /// Speak in the voice this describes instead, with the VoiceDesign
        /// model (each call may sound a little different).
        #[arg(long)]
        description: Option<String>,
        /// What to say.
        #[arg(long, value_parser = non_empty)]
        text: String,
        /// ko, ja or auto.
        #[arg(long, default_value = "auto", value_name = "LANG")]
        lang: String,
        /// The WAV to write.
        #[arg(short, long, value_name = "WAV")]
        out: PathBuf,
        /// The Base model that speaks the stored voice.
        #[arg(long, value_enum, default_value = "0.6b")]
        base: Base,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Give the Base model only the speaker embedding, not the reference
        /// clip in context.
        #[arg(long)]
        x_vector: bool,
        /// Decode while generating and report when the first audio was ready.
        #[arg(long, conflicts_with = "description")]
        stream: bool,
        /// Stop after this many seconds of audio (default: 3 s plus 0.5 s per
        /// character).
        #[arg(long, value_name = "SECONDS", value_parser = positive_seconds)]
        max_seconds: Option<f64>,
    },
    /// How alike the voices in WAV files are: the cosine similarity of each
    /// file's speaker embedding to the first's.
    Similarity {
        #[arg(num_args = 2.., required = true)]
        wavs: Vec<PathBuf>,
        #[arg(long, value_enum, default_value = "0.6b")]
        base: Base,
    },
    /// Encode a 24 kHz WAV into codec frames (`.npy`, frames × 16).
    Encode { wav: PathBuf, npy: PathBuf },
    /// Decode codec frames (`.npy`) into a 24 kHz WAV.
    Decode { npy: PathBuf, wav: PathBuf },
}

pub fn run(args: VoiceArgs) -> Result<()> {
    let models = &args.models;
    match args.command {
        VoiceCommand::Design { description, card, text, lang, out, name, seed, prepare, no_prepare } => {
            let request = match &card {
                Some(path) => {
                    let card = persona::load_for_use(path)?;
                    let language = lang.as_deref().map(card_language).transpose()?.unwrap_or(card.default_language);
                    from_card(&card, language, text)?
                }
                None => DesignRequest {
                    description: description.unwrap_or_default(),
                    text: text.unwrap_or_default(),
                    language: voice_language(lang.as_deref().unwrap_or("ko"))?,
                    name: None,
                },
            };
            let name = name.or(request.name.clone()).unwrap_or_else(|| profile_stem(&out).to_owned());
            let base = if no_prepare { None } else { prepare };
            design(models, &request, &name, seed, base, &out)?;
        }
        VoiceCommand::Say { voice, description, text, lang, out, base, seed, x_vector, stream, max_seconds } => {
            let language = voice_language(&lang)?;
            let options = SpeakOptions { seed, in_context: !x_vector, greedy: false, max_seconds };
            create_parent(&out)?;
            let utterance = match (voice, description) {
                (Some(profile), _) => say(models, &profile, base, &text, language, &options, stream)?,
                (None, Some(description)) => {
                    let clock = Instant::now();
                    let dir = models.locate(Checkpoint::VoiceDesign1_7B)?;
                    let designer = VoiceDesigner::load(Some(&dir), &models.load_options(&dir)?)?;
                    let load = clock.elapsed().as_secs_f64();
                    let u = designer.speak(&description, &text, language, &options)?;
                    report("say", &u, load);
                    u
                }
                (None, None) => bail!("give --voice or --description"),
            };
            utterance.audio.write_wav(&out)?;
            eprintln!("wrote {}", out.display());
        }
        VoiceCommand::Similarity { wavs, base } => {
            // Only the speaker encoder, not the talker and the codec.
            let dir = models.locate(base.checkpoint())?;
            let encoder = SpeakerEncoder::load_checkpoint(&dir, &models.f32_device("the speaker encoder")?)?;
            let embeddings = wavs
                .iter()
                .map(|f| {
                    let audio = Audio::read_wav(f).with_context(|| format!("cannot read {}", f.display()))?;
                    audio.check_reference().with_context(|| f.display().to_string())?;
                    encoder.embed(&audio.samples).with_context(|| f.display().to_string())
                })
                .collect::<Result<Vec<_>>>()?;
            for (file, embedding) in wavs.iter().zip(&embeddings).skip(1) {
                println!("{:.3}  {}", cosine(&embeddings[0], embedding), file.display());
            }
        }
        VoiceCommand::Encode { wav, npy } => {
            let dir = speech_tokenizer(models)?;
            let encoder = CodecEncoder::load(&dir, &models.f32_device("the codec encoder")?)?;
            let input = Wav::read(&wav).with_context(|| format!("cannot read {}", wav.display()))?;
            if input.sample_rate != encoder.sample_rate() {
                bail!("{} is {} Hz; the encoder needs {} Hz", wav.display(), input.sample_rate, encoder.sample_rate());
            }
            let codes = encoder.encode(&input.to_mono())?;
            codes.write_npy(&npy)?;
            eprintln!("{} frames → {}", codes.frames(), npy.display());
        }
        VoiceCommand::Decode { npy, wav } => {
            let dir = speech_tokenizer(models)?;
            let decoder = CodecDecoder::load(&dir, &models.f32_device("the codec decoder")?)?;
            let codes = Codes::read_npy(&npy)?;
            let samples = decoder.decode(&codes)?;
            Wav::mono(decoder.sample_rate(), samples).write(&wav, SampleFormat::Pcm16)?;
            eprintln!("{} frames → {}", codes.frames(), wav.display());
        }
    }
    Ok(())
}

/// What a voice is designed from.
#[derive(Debug, Clone, PartialEq)]
pub struct DesignRequest {
    pub description: String,
    /// The sample sentence: the reference clip's transcript.
    pub text: String,
    pub language: Language,
    /// A name for the voice, when the source has one.
    pub name: Option<String>,
}

/// The design request a character card makes in `language`: its voice
/// description and, unless `text` is given, its first example line in that
/// language (`docs/design/persona.md` 1.4).
pub fn from_card(card: &Card, language: vts_persona::Language, text: Option<String>) -> Result<DesignRequest> {
    let examples = match language {
        vts_persona::Language::Korean => &card.speech_ko.examples,
        vts_persona::Language::Japanese => &card.speech_ja.examples,
    };
    let text = text.or_else(|| examples.first().cloned()).context("the card has no example line to design with")?;
    Ok(DesignRequest {
        description: card.voice.instruction(),
        text,
        language: match language {
            vts_persona::Language::Korean => Language::Korean,
            vts_persona::Language::Japanese => Language::Japanese,
        },
        name: Some(card.name.romanized.clone()).filter(|n| !n.trim().is_empty()),
    })
}

/// Designs the voice, writes the clip beside the profile and, with `base`,
/// prepares it for that Base model; returns the profile.
pub fn design(
    models: &ModelArgs,
    request: &DesignRequest,
    name: &str,
    seed: u64,
    base: Option<Base>,
    out: &Path,
) -> Result<VoiceProfile> {
    if request.description.trim().is_empty() || request.text.trim().is_empty() {
        bail!("a voice needs a description and a sample sentence");
    }
    create_parent(out)?;
    // Every checkpoint is found before anything runs, so a missing Base
    // model does not cost the designed clip.
    let design_dir = models.locate(Checkpoint::VoiceDesign1_7B)?;
    let base_dir = base.map(|b| models.locate(b.checkpoint())).transpose()?;
    let clip_name = format!("{}.wav", profile_stem(out));
    let clip_path = out.with_file_name(&clip_name);
    let options = SpeakOptions { seed, ..SpeakOptions::default() };
    let clock = Instant::now();
    let designer = VoiceDesigner::load(Some(&design_dir), &models.load_options(&design_dir)?)?;
    let load = clock.elapsed().as_secs_f64();
    eprintln!("designing \"{}\" ({:?}) from: {}", request.text, request.language, request.description);
    let (mut profile, utterance) =
        designer.design(name, &request.description, &request.text, request.language, &clip_name, &options)?;
    report("design", &utterance, load);
    if !utterance.generation.finished {
        eprintln!("warning: the sample was cut at the length limit; try another seed or a shorter sentence");
    }
    // The 1.7B designer and a Base model need not share memory.
    drop(designer);
    utterance.audio.write_wav(&clip_path)?;
    // Saved before preparing: the voice is the clip, and `say` can prepare
    // it later if this fails.
    profile.save(out)?;
    eprintln!("wrote {} and {}", out.display(), clip_path.display());
    if let (Some(base), Some(dir)) = (base, base_dir) {
        let speaker = Speaker::load(base.checkpoint(), Some(&dir), &models.load_options(&dir)?)?;
        speaker.prepare(&mut profile, &utterance.audio)?;
        profile.save(out)?;
        eprintln!("prepared the voice for {}", base.checkpoint().repo_id());
    }
    Ok(profile)
}

/// Says `text` in the voice of the profile at `path`, preparing the voice
/// for `base` first if it has not been (and saving that).
fn say(
    models: &ModelArgs,
    path: &Path,
    base: Base,
    text: &str,
    language: Language,
    options: &SpeakOptions,
    stream: bool,
) -> Result<Utterance> {
    let mut profile = VoiceProfile::load(path)?;
    let checkpoint = base.checkpoint();
    let clock = Instant::now();
    let dir = models.locate(checkpoint)?;
    let speaker = Speaker::load(checkpoint, Some(&dir), &models.load_options(&dir)?)?;
    let load = clock.elapsed().as_secs_f64();
    // The clip's frames only matter in context; `--x-vector` needs the
    // embedding alone.
    let needs_frames = options.in_context && profile.reference.as_ref().is_some_and(|r| r.frames.is_empty());
    if profile.embedding(checkpoint.repo_id()).is_none() || needs_frames {
        let dir = path.parent().unwrap_or(Path::new("."));
        let clip = profile.reference_audio(dir)?;
        speaker.prepare(&mut profile, &clip)?;
        profile.save(path)?;
        eprintln!("prepared {} for {}", path.display(), checkpoint.repo_id());
    }
    let utterance = if stream {
        let clock = Instant::now();
        let mut first = None;
        let u = speaker.speak_stream(text, language, &profile, options, 4, |_| {
            first.get_or_insert(clock.elapsed().as_secs_f64());
            true
        })?;
        eprintln!("streamed: the first audio was ready after {:.2} s", first.unwrap_or(0.0));
        u
    } else {
        speaker.speak_with(text, language, &profile, options)?
    };
    report("say", &utterance, load);
    if !utterance.generation.finished {
        eprintln!("warning: cut at the length limit (--max-seconds)");
    }
    Ok(utterance)
}

fn report(what: &str, u: &Utterance, load_secs: f64) {
    let g = &u.generation;
    eprintln!(
        "{what}: {:.2} s of audio ({} frames{}) in {:.1} s after {load_secs:.1} s loading; real-time factor {:.2}",
        u.audio.duration_secs(),
        g.frames.len(),
        if g.finished { "" } else { ", cut at the limit" },
        (g.prefill + g.talker + g.predictor).as_secs_f64(),
        g.real_time_factor()
    );
}

/// f32 or bf16. f16 is refused: its range is too small for these models
/// (the 0.6B Base model never ends a sentence in it).
fn parse_dtype(s: &str) -> Result<DType, String> {
    match vts_voice::device::parse_dtype(s) {
        Some(DType::F16) => Err("f16 overflows in these models (speech never ends); use bf16".into()),
        Some(dtype) => Ok(dtype),
        None => Err(format!("unknown precision {s:?}: use f32 or bf16")),
    }
}

fn speech_tokenizer(models: &ModelArgs) -> Result<PathBuf> {
    // Every 12 Hz checkpoint ships the same speech tokenizer.
    for checkpoint in [Checkpoint::Base0_6B, Checkpoint::Base1_7B, Checkpoint::VoiceDesign1_7B] {
        if let Ok(dir) = models.locate(checkpoint) {
            let tokenizer = dir.join("speech_tokenizer");
            if vts_voice::codec::speech_tokenizer_in(&tokenizer) {
                return Ok(tokenizer);
            }
        }
    }
    // `--hf-cache` names the one cache to look in.
    let found = match &models.hf_cache {
        Some(cache) => vts_voice::codec::find_speech_tokenizer_in(cache),
        None => vts_voice::codec::find_speech_tokenizer(),
    };
    found.context("no Qwen3-TTS 12 Hz speech tokenizer in the Hugging Face cache")
}

/// Creates the directory a file is written into.
fn create_parent(file: &Path) -> Result<()> {
    if let Some(dir) = file.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
    }
    Ok(())
}

/// Text with something in it.
fn non_empty(s: &str) -> Result<String, String> {
    if s.trim().is_empty() { Err("there is nothing to say".into()) } else { Ok(s.to_owned()) }
}

/// A length of audio: a positive, finite number of seconds.
fn positive_seconds(s: &str) -> Result<f64, String> {
    match s.trim().parse::<f64>() {
        Ok(v) if v.is_finite() && v > 0.0 => Ok(v),
        Ok(v) => Err(format!("{v} is not a length: give a positive number of seconds")),
        Err(e) => Err(format!("{s:?}: {e}")),
    }
}

/// ko, ja, auto or another language Qwen3-TTS speaks.
pub fn voice_language(code: &str) -> Result<Language> {
    Language::parse(code).with_context(|| format!("unknown language {code:?}: use ko, ja or auto"))
}

fn card_language(code: &str) -> Result<vts_persona::Language> {
    vts_persona::Language::parse(code).with_context(|| format!("unknown language {code:?}: use ko or ja"))
}

/// A profile's name without `.voice.json` (or `.json`): `out/mika.voice.json` → `mika`.
pub fn profile_stem(profile: &Path) -> &str {
    let name = profile.file_name().and_then(|n| n.to_str()).unwrap_or("voice");
    name.strip_suffix(".voice.json").or_else(|| name.strip_suffix(".json")).unwrap_or(name)
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (norm(a) * norm(b)).max(f32::MIN_POSITIVE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_clip_is_named_after_the_profile() {
        assert_eq!(profile_stem(Path::new("out/mika.voice.json")), "mika");
        assert_eq!(profile_stem(Path::new("mika.json")), "mika");
        assert_eq!(profile_stem(Path::new("mika")), "mika");
    }

    #[test]
    fn a_card_gives_the_description_and_its_first_line() {
        let card = Card::from_json(include_str!("../../vts-persona/tests/data/card_ko.json")).unwrap();
        let ko = from_card(&card, vts_persona::Language::Korean, None).unwrap();
        assert_eq!(ko.description, card.voice.instruction());
        assert_eq!(ko.text, card.speech_ko.examples[0]);
        assert_eq!(ko.language, Language::Korean);
        let ja = from_card(&card, vts_persona::Language::Japanese, Some("こんにちは".into())).unwrap();
        assert_eq!((ja.text.as_str(), ja.language), ("こんにちは", Language::Japanese));
    }

    #[test]
    fn similar_vectors_score_near_one() {
        assert!((cosine(&[1.0, 2.0], &[2.0, 4.0]) - 1.0).abs() < 1e-6);
        assert!(cosine(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-6);
        assert_eq!(cosine(&[0.0], &[0.0]), 0.0);
    }

    #[test]
    fn precisions_parse_but_f16_is_refused() {
        assert_eq!(parse_dtype("bf16"), Ok(DType::BF16));
        assert_eq!(parse_dtype("f32"), Ok(DType::F32));
        assert!(parse_dtype("f16").unwrap_err().contains("use bf16"));
        assert!(parse_dtype("f64").is_err());
    }

    #[derive(clap::Parser)]
    struct Cli {
        #[command(flatten)]
        voice: VoiceArgs,
    }

    #[test]
    fn devices_parse_from_the_flag() {
        use clap::Parser as _;
        let parse = |args: &[&str]| Cli::try_parse_from(args).map(|c| c.voice.models);
        let cpu = parse(&["voice", "--device", "cpu", "decode", "a.npy", "b.wav"]).unwrap();
        assert_eq!((cpu.device, cpu.dtype), (DeviceChoice::Cpu, None));
        let gpu = parse(&["voice", "decode", "a.npy", "b.wav", "--device", "cuda:1", "--dtype", "bf16"]).unwrap();
        assert_eq!((gpu.device, gpu.dtype), (DeviceChoice::Cuda(1), Some(DType::BF16)));
        assert!(parse(&["voice", "--device", "tpu", "decode", "a.npy", "b.wav"]).is_err());
        assert!(parse(&["voice", "--dtype", "f16", "decode", "a.npy", "b.wav"]).is_err());
    }

    #[test]
    fn say_refuses_what_is_not_a_line_or_a_length() {
        use clap::Parser as _;
        let parse = |extra: &[&str]| {
            let mut args = vec!["voice", "say", "--voice", "v.voice.json", "-o", "o.wav"];
            args.extend_from_slice(extra);
            Cli::try_parse_from(args).map(|_| ())
        };
        assert!(parse(&["--text", "네", "--max-seconds", "2.5"]).is_ok());
        assert!(parse(&["--text", "  "]).is_err(), "nothing to say");
        for bad in ["inf", "NaN", "0", "-1", "1e400", "x"] {
            assert!(parse(&["--text", "네", &format!("--max-seconds={bad}")]).is_err(), "{bad}");
        }
    }

    #[test]
    fn languages_parse() {
        assert_eq!(voice_language("ko").unwrap(), Language::Korean);
        assert_eq!(voice_language("auto").unwrap(), Language::Auto);
        assert!(voice_language("xx").is_err());
    }
}

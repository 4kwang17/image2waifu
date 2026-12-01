//! Manual runs of the voice pipeline ("design once, then reuse").
//!
//! ```text
//! cargo run --release -p vts-voice --example voice -- design \
//!     --name mika --lang ko --out workspace/out/voice \
//!     --description "A bright, cheerful young woman's voice ..." \
//!     --text "안녕하세요! 저는 미카예요."
//! cargo run --release -p vts-voice --example voice -- speak \
//!     --voice workspace/out/voice/mika.voice.json --model 0.6b --lang ja \
//!     --text "こんにちは、ミカです。" --wav workspace/out/voice/mika-ja.wav
//! cargo run --release -p vts-voice --example voice -- codes \
//!     --model 0.6b --lang ko --text "..." [--description "..."] --npy codes.npy
//! cargo run --release -p vts-voice --example voice -- similarity \
//!     --model 0.6b reference.wav other.wav ...
//! ```
//!
//! `design` writes `<name>.wav` (the reference clip) and `<name>.voice.json`
//! into `--out`. `speak` adds the Base model's speaker embedding to the
//! profile the first time and saves it. Options common to all: `--seed N`,
//! `--greedy`, `--x-vector` (give the Base model only the speaker embedding,
//! not the reference clip in context), `--stream` (`speak`: decode while
//! generating and report the time to the first audio),
//! `--model-dir DIR` (instead of the Hugging Face cache),
//! `--f32-weights` (widen the bf16 weights at load).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use vts_voice::talker::{Conditioning, Request};
use vts_voice::{Checkpoint, Language, LoadOptions, SpeakOptions, Speaker, Utterance, VoiceDesigner, VoiceProfile};

struct Args {
    command: String,
    values: HashMap<String, String>,
    flags: Vec<String>,
    positional: Vec<String>,
}

impl Args {
    fn parse() -> Result<Self> {
        let mut it = std::env::args().skip(1);
        let command = it.next().context("usage: voice <design|speak|codes> [--key value]...")?;
        let (mut values, mut flags, mut positional) = (HashMap::new(), Vec::new(), Vec::new());
        let rest: Vec<String> = it.collect();
        let mut i = 0;
        while i < rest.len() {
            let Some(key) = rest[i].strip_prefix("--") else {
                positional.push(rest[i].clone());
                i += 1;
                continue;
            };
            if matches!(key, "greedy" | "f32-weights" | "x-vector" | "stream") {
                flags.push(key.to_owned());
                i += 1;
            } else {
                let value = rest.get(i + 1).with_context(|| format!("--{key} needs a value"))?;
                values.insert(key.to_owned(), value.clone());
                i += 2;
            }
        }
        Ok(Self { command, values, flags, positional })
    }

    fn get(&self, key: &str) -> Result<&str> {
        self.values.get(key).map(String::as_str).with_context(|| format!("--{key} is required"))
    }

    fn opt(&self, key: &str) -> Option<&str> {
        self.values.get(key).map(String::as_str)
    }

    fn flag(&self, key: &str) -> bool {
        self.flags.iter().any(|f| f == key)
    }

    fn language(&self) -> Result<Language> {
        let s = self.opt("lang").unwrap_or("auto");
        Language::parse(s).with_context(|| format!("unknown language {s:?}"))
    }

    fn speak_options(&self) -> Result<SpeakOptions> {
        Ok(SpeakOptions {
            seed: self.opt("seed").map(str::parse).transpose()?.unwrap_or(0),
            greedy: self.flag("greedy"),
            in_context: !self.flag("x-vector"),
            max_seconds: self.opt("max-seconds").map(str::parse).transpose()?,
        })
    }

    fn load_options(&self) -> LoadOptions {
        LoadOptions { compact_weights: !self.flag("f32-weights"), ..LoadOptions::default() }
    }

    fn model_dir(&self) -> Option<PathBuf> {
        self.opt("model-dir").map(PathBuf::from)
    }

    fn base_checkpoint(&self) -> Result<Checkpoint> {
        match self.opt("model").unwrap_or("0.6b") {
            "0.6b" => Ok(Checkpoint::Base0_6B),
            "1.7b" => Ok(Checkpoint::Base1_7B),
            other => bail!("--model is 0.6b or 1.7b, not {other:?}"),
        }
    }
}

fn report(what: &str, u: &Utterance, load_secs: f64) {
    let g = &u.generation;
    eprintln!(
        "{what}: {} frames = {:.2} s of audio{}; load {load_secs:.1} s, prefill {:.2} s, talker {:.2} s, \
         code predictor {:.2} s; talker RTF {:.2}",
        g.frames.len(),
        u.audio.duration_secs(),
        if g.finished { "" } else { " (cut at the limit)" },
        g.prefill.as_secs_f64(),
        g.talker.as_secs_f64(),
        g.predictor.as_secs_f64(),
        g.real_time_factor()
    );
}

fn design(args: &Args) -> Result<()> {
    let name = args.get("name")?;
    let out = PathBuf::from(args.get("out")?);
    std::fs::create_dir_all(&out)?;
    let clock = Instant::now();
    let designer = VoiceDesigner::load(args.model_dir().as_deref(), &args.load_options())?;
    let load = clock.elapsed().as_secs_f64();
    let audio_file = format!("{name}.wav");
    let (profile, utterance) = designer.design(
        name,
        args.get("description")?,
        args.get("text")?,
        args.language()?,
        &audio_file,
        &args.speak_options()?,
    )?;
    report("design", &utterance, load);
    utterance.audio.write_wav(out.join(&audio_file))?;
    let path = out.join(format!("{name}.voice.json"));
    profile.save(&path)?;
    eprintln!("wrote {} and {}", out.join(&audio_file).display(), path.display());
    Ok(())
}

fn speak(args: &Args) -> Result<()> {
    let profile_path = PathBuf::from(args.get("voice")?);
    let dir = profile_path.parent().unwrap_or(Path::new(".")).to_owned();
    let mut profile = VoiceProfile::load(&profile_path)?;
    let checkpoint = args.base_checkpoint()?;
    let clock = Instant::now();
    let speaker = Speaker::load(checkpoint, args.model_dir().as_deref(), &args.load_options())?;
    let load = clock.elapsed().as_secs_f64();
    let needs_frames = profile.reference.as_ref().is_some_and(|r| r.frames.is_empty());
    if profile.embedding(checkpoint.repo_id()).is_none() || needs_frames {
        let clip = profile.reference_audio(&dir)?;
        speaker.prepare(&mut profile, &clip)?;
        profile.save(&profile_path)?;
        eprintln!("added the {} embedding (and the clip's frames) to {}", checkpoint.repo_id(), profile_path.display());
    }
    let (text, language, opts) = (args.get("text")?, args.language()?, args.speak_options()?);
    let utterance = if args.flag("stream") {
        let clock = Instant::now();
        let mut first = None;
        let u = speaker.speak_stream(text, language, &profile, &opts, 4, |_| {
            first.get_or_insert(clock.elapsed().as_secs_f64());
            true
        })?;
        eprintln!("streamed: first audio after {:.2} s", first.unwrap_or(0.0));
        u
    } else {
        speaker.speak_with(text, language, &profile, &opts)?
    };
    report("speak", &utterance, load);
    let wav = PathBuf::from(args.get("wav")?);
    utterance.audio.write_wav(&wav)?;
    eprintln!("wrote {}", wav.display());
    Ok(())
}

/// Frames only (no codec): `--model 0.6b|1.7b|design`.
fn codes(args: &Args) -> Result<()> {
    let checkpoint = match args.opt("model").unwrap_or("0.6b") {
        "design" => Checkpoint::VoiceDesign1_7B,
        _ => args.base_checkpoint()?,
    };
    let dir = vts_voice::talker::hub::resolve(args.model_dir().as_deref(), checkpoint)?;
    let clock = Instant::now();
    let talker = vts_voice::Talker::load(&dir, &args.load_options())?;
    eprintln!("loaded {} in {:.1} s", dir.display(), clock.elapsed().as_secs_f64());
    let text = args.get("text")?;
    let description = args.opt("description").unwrap_or("");
    let req = Request {
        text,
        language: args.language()?,
        conditioning: if description.is_empty() {
            Conditioning::Nothing
        } else {
            Conditioning::Description(description)
        },
        non_streaming: !description.is_empty(),
    };
    let opts = args.speak_options()?;
    let g = talker.generation_config();
    let mut gen_opts = if opts.greedy {
        vts_voice::GenerateOptions::greedy(g, g.max_new_tokens)
    } else {
        vts_voice::GenerateOptions::from_config(g, opts.seed)
    };
    gen_opts.max_new_tokens = ((opts.max_seconds.unwrap_or(20.0) * vts_voice::FRAME_RATE) as usize).max(2);
    let generation = talker.generate(&req, &gen_opts)?;
    eprintln!(
        "{} frames ({:.2} s), finished {}, prefill {:.2} s, talker {:.2} s, predictor {:.2} s, RTF {:.2}",
        generation.frames.len(),
        generation.audio_secs(),
        generation.finished,
        generation.prefill.as_secs_f64(),
        generation.talker.as_secs_f64(),
        generation.predictor.as_secs_f64(),
        generation.real_time_factor()
    );
    if let Some(npy) = args.opt("npy") {
        let flat: Vec<u32> = generation.frames.iter().flatten().copied().collect();
        vts_voice::codec::Codes::new(vts_voice::NUM_CODEBOOKS, flat)?.write_npy(npy)?;
        eprintln!("wrote {npy}");
    }
    Ok(())
}

/// Cosine similarity of each clip's speaker embedding to the first clip's:
/// `similarity [--model 0.6b|1.7b] a.wav b.wav ...`.
fn similarity(args: &Args) -> Result<()> {
    let files: Vec<&str> = args.positional.iter().map(String::as_str).collect();
    if files.len() < 2 {
        bail!("similarity needs at least two WAV files");
    }
    let speaker = Speaker::load(args.base_checkpoint()?, args.model_dir().as_deref(), &args.load_options())?;
    let embeddings = files
        .iter()
        .map(|f| speaker.embed(&vts_voice::Audio::read_wav(f)?).map_err(anyhow::Error::from))
        .collect::<Result<Vec<_>>>()?;
    let cos = |a: &[f32], b: &[f32]| {
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
        dot / (norm(a) * norm(b))
    };
    for (f, e) in files.iter().zip(&embeddings).skip(1) {
        println!("{:.3}  {f}", cos(&embeddings[0], e));
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse()?;
    match args.command.as_str() {
        "design" => design(&args),
        "speak" => speak(&args),
        "codes" => codes(&args),
        "similarity" => similarity(&args),
        other => bail!("unknown command {other:?} (design, speak, codes, similarity)"),
    }
}

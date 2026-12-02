//! Manual runs of speech recognition (docs/design/stt.md, "Tools").
//!
//! ```text
//! cargo run --release -p vts-stt --example stt -- transcribe clip.wav --model small --lang ko
//! cargo run --release -p vts-stt --example stt -- listen --seconds 20 --lang auto
//! cargo run --release -p vts-stt --example stt -- listen --file talk.wav --realtime
//! cargo run --release -p vts-stt --example stt -- devices
//! cargo run --release -p vts-stt --example stt -- cer workspace/out/integrate/gpu/cer.json \
//!     --model small --out workspace/out/stt/cer-small.json --write-16k workspace/out/stt/clips16k
//! ```
//!
//! `--model` is `small`, `large-v3-turbo`, `kotoba-v2`, a repository id in
//! the Hugging Face cache or a checkpoint directory; without it the default
//! for the language is used. `--lang` is `ko`, `ja` or `auto` (Korean or
//! Japanese, detected).

use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use vts_stt::audio::Audio;
use vts_stt::listener::{Event, Listener, ListenerConfig, Source};
use vts_stt::vad::{self, Mode, VadConfig};
use vts_stt::{
    DecodeOptions, DeviceChoice, EncoderWindow, Language, LanguageChoice, LoadOptions, ModelId, TranscribeOptions,
    Transcriber, cer, device, hub,
};

#[derive(Parser)]
#[command(about = "vts-stt: Whisper speech recognition for Korean and Japanese")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(clap::Args, Clone)]
struct ModelArgs {
    /// small, large-v3-turbo, kotoba-v2, a repository id or a directory.
    #[arg(long)]
    model: Option<String>,
    /// ko, ja or auto.
    #[arg(long, default_value = "auto")]
    lang: String,
    /// cpu, auto, cuda, cuda:N, metal.
    #[arg(long, default_value = "cpu")]
    device: DeviceChoice,
    /// f32, f16 or bf16 (default: f32 on the CPU, f16 on a GPU).
    #[arg(long)]
    dtype: Option<String>,
    /// full (30 s, exact) or fitted (the utterance and 1 s of silence).
    #[arg(long, default_value = "full")]
    window: String,
    /// Greedy decoding only: no temperature fallback or checks.
    #[arg(long)]
    greedy: bool,
}

#[derive(Subcommand)]
enum Command {
    /// Transcribe a WAV file (cut into utterances when longer than 30 s).
    Transcribe {
        wav: PathBuf,
        #[command(flatten)]
        model: ModelArgs,
    },
    /// Listen to the microphone or a file and print what is said.
    Listen {
        #[command(flatten)]
        model: ModelArgs,
        /// Read this WAV instead of the microphone.
        #[arg(long)]
        file: Option<PathBuf>,
        /// Feed the file at the pace of real time.
        #[arg(long)]
        realtime: bool,
        /// The input device (part of its id or name).
        #[arg(long = "input")]
        input: Option<String>,
        /// Stop after this many seconds.
        #[arg(long)]
        seconds: Option<f64>,
        /// End of turn after this much quiet (ms).
        #[arg(long, default_value_t = 600)]
        end_silence: u32,
        /// Push-to-talk: press Enter to start and again to stop talking.
        #[arg(long)]
        ptt: bool,
        /// Print the input level once a second.
        #[arg(long)]
        meter: bool,
    },
    /// List the input devices.
    Devices,
    /// Character error rate over a manifest ([{"wav", "reference", "lang"}], or "text").
    Cer {
        manifest: PathBuf,
        #[command(flatten)]
        model: ModelArgs,
        /// Write the results here (JSON).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Write the 16 kHz clips here, for the transformers comparison.
        #[arg(long)]
        write_16k: Option<PathBuf>,
        /// Only clips in this language.
        #[arg(long)]
        only: Option<String>,
    },
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Transcribe { wav, model } => transcribe(&wav, &model),
        Command::Listen { model, file, realtime, input, seconds, end_silence, ptt, meter } => {
            listen(&model, file, realtime, input, seconds, end_silence, ptt, meter)
        }
        Command::Devices => devices(),
        Command::Cer { manifest, model, out, write_16k, only } => {
            cer_run(&manifest, &model, out, write_16k, only.as_deref())
        }
    }
}

fn devices() -> Result<()> {
    #[cfg(feature = "mic")]
    for d in vts_stt::mic::input_devices()? {
        println!("{d}");
    }
    Ok(())
}

/// The model to load and the options for `lang` (`None`: detected).
fn setup(args: &ModelArgs, lang: Option<&str>) -> Result<(Transcriber, TranscribeOptions)> {
    let device = args.device.device()?;
    let dtype = match &args.dtype {
        Some(d) => Some(device::parse_dtype(d).with_context(|| format!("unknown dtype {d}"))?),
        None => None,
    };
    let dir = match &args.model {
        Some(spec) => hub::resolve(spec)?,
        None => {
            let language = lang.and_then(Language::parse);
            let (id, dir) = ModelId::default_for(language, device.is_cpu())?;
            eprintln!(
                "model: {id} (the default for {} on the {})",
                language.map_or("ko/ja detection", |l| l.code()),
                device::describe(&device)
            );
            dir
        }
    };
    let t0 = Instant::now();
    let transcriber = Transcriber::load(&dir, &LoadOptions { device, dtype })?;
    eprintln!(
        "loaded {} on the {} in {:?} ({:.1} s)",
        dir.display(),
        device::describe(transcriber.device()),
        transcriber.dtype(),
        t0.elapsed().as_secs_f32()
    );
    let mut decode = if args.greedy { DecodeOptions::greedy("ko") } else { DecodeOptions::default() };
    decode.language = match lang {
        Some(code) => LanguageChoice::Fixed(code.to_owned()),
        None => LanguageChoice::Detect(vec!["ko".into(), "ja".into()]),
    };
    let window = match args.window.as_str() {
        "full" => EncoderWindow::Full,
        "fitted" => EncoderWindow::Fitted { margin_secs: 1.0, min_secs: 4.0 },
        other => bail!("unknown window {other}: full or fitted"),
    };
    Ok((transcriber, TranscribeOptions { decode, window }))
}

fn lang_arg(args: &ModelArgs) -> Result<Option<String>> {
    match args.lang.as_str() {
        "auto" => Ok(None),
        code => Ok(Some(Language::parse(code).with_context(|| format!("unknown language {code}"))?.code().to_owned())),
    }
}

fn transcribe(wav: &PathBuf, args: &ModelArgs) -> Result<()> {
    let lang = lang_arg(args)?;
    let (t, opts) = setup(args, lang.as_deref())?;
    let audio = Audio::read_wav(wav)?.to_16k();
    let pieces: Vec<(f64, Vec<f32>)> = if audio.samples.len() <= vts_stt::mel::CHUNK_SAMPLES {
        vec![(0.0, audio.samples.clone())]
    } else {
        vad::split(&audio.samples, &VadConfig::default()).into_iter().map(|s| (s.audio_start, s.samples)).collect()
    };
    for (start, samples) in pieces {
        let r = t.transcribe(&samples, &opts)?;
        println!("[{start:7.2} s] [{}] {}", r.language, r.text);
        eprintln!(
            "  {:.2} s of audio: encode {:.2} s, decode {:.2} s (RTF {:.2}); {} tokens, confidence {:.2}, \
             no-speech {:.2}, compression {:.2}, temperature {}",
            r.audio_secs,
            r.encode_secs,
            r.decode_secs,
            r.real_time_factor(),
            r.tokens.len(),
            r.confidence(),
            r.no_speech_prob,
            r.compression_ratio,
            r.temperature
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments, reason = "the command's flags")]
fn listen(
    args: &ModelArgs,
    file: Option<PathBuf>,
    realtime: bool,
    input: Option<String>,
    seconds: Option<f64>,
    end_silence: u32,
    ptt: bool,
    meter: bool,
) -> Result<()> {
    let lang = lang_arg(args)?;
    let (t, opts) = setup(args, lang.as_deref())?;
    let source = match file {
        Some(path) => Source::File { path, realtime },
        #[cfg(feature = "mic")]
        None => Source::Microphone { device: input },
        #[cfg(not(feature = "mic"))]
        None => {
            let _ = input;
            bail!("this build has no microphone support (the mic feature)")
        }
    };
    let config = ListenerConfig {
        mode: if ptt { Mode::PushToTalk } else { Mode::Continuous },
        vad: VadConfig { end_silence_ms: end_silence, ..VadConfig::default() },
        transcribe: opts,
        ..ListenerConfig::default()
    };
    let listener = Listener::start(t, source, config)?;
    let handle = listener.handle();
    if ptt {
        let h = handle.clone();
        std::thread::spawn(move || {
            let mut pressed = false;
            let mut line = String::new();
            eprintln!("push-to-talk: press Enter to talk, Enter again to stop");
            while std::io::stdin().read_line(&mut line).is_ok_and(|n| n > 0) {
                pressed = !pressed;
                h.set_pressed(pressed);
                eprintln!("{}", if pressed { "talking..." } else { "released" });
                line.clear();
            }
        });
    }
    let began = Instant::now();
    let mut next_meter = 1.0;
    loop {
        if seconds.is_some_and(|s| began.elapsed().as_secs_f64() > s) {
            handle.stop();
        }
        if meter && began.elapsed().as_secs_f64() >= next_meter {
            eprintln!(
                "[{:7.2} s] level {:6.1} dBFS{}",
                handle.position_secs(),
                handle.level_db(),
                if handle.gated() { " (gated)" } else { "" }
            );
            next_meter += 1.0;
        }
        let event = match listener.events().recv_timeout(Duration::from_millis(100)) {
            Ok(e) => e,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
            Err(_) => break,
        };
        match &event {
            Event::Started { source, sample_rate } => eprintln!("listening to {source} ({sample_rate} Hz)"),
            Event::SpeechStarted { at } => eprintln!("[{at:7.2} s] speech..."),
            Event::SpeechEnded { start, end } => {
                eprintln!("[{end:7.2} s] turn over ({:.2} s), transcribing", end - start)
            }
            Event::Utterance(u) => println!(
                "[{:7.2}-{:7.2} s] [{}] {}    (confidence {:.2}, {:.2} s to transcribe)",
                u.start, u.end, u.language, u.text, u.confidence, u.transcribe_secs
            ),
            Event::Discarded { start, end, reason } => eprintln!("[{start:7.2}-{end:7.2} s] discarded: {reason:?}"),
            Event::Error(e) => eprintln!("error: {e}"),
            Event::Finished => {
                eprintln!("finished");
                break;
            }
        }
    }
    listener.stop();
    Ok(())
}

#[derive(serde::Deserialize)]
struct ManifestClip {
    wav: PathBuf,
    lang: String,
    #[serde(alias = "text")]
    reference: String,
}

fn cer_run(
    manifest: &PathBuf,
    args: &ModelArgs,
    out: Option<PathBuf>,
    write_16k: Option<PathBuf>,
    only: Option<&str>,
) -> Result<()> {
    let text = std::fs::read_to_string(manifest).with_context(|| manifest.display().to_string())?;
    let mut clips: Vec<ManifestClip> = serde_json::from_str(&text)?;
    // A clip listed twice (re-measured) is transcribed once.
    let mut seen = std::collections::HashSet::new();
    clips.retain(|c| seen.insert(c.wav.clone()) && c.wav.is_file() && only.is_none_or(|o| o == c.lang));
    // The default model for the clips' language (kotoba-whisper for
    // Japanese on a GPU); for both languages, a multilingual one.
    let (t, base) = setup(args, Some(only.unwrap_or("ko")))?;
    if let Some(dir) = &write_16k {
        std::fs::create_dir_all(dir)?;
    }
    let mut rows = Vec::new();
    let (mut sum_cer, mut sum_audio, mut sum_compute) = (std::collections::BTreeMap::new(), 0f64, 0f64);
    for clip in &clips {
        let audio = Audio::read_wav(&clip.wav)?.to_16k();
        // Named after the folder too: clips in different folders share names.
        let wav16k = write_16k.as_ref().map(|dir| {
            let parent = clip.wav.parent().and_then(|p| p.file_name()).unwrap_or_default().to_string_lossy();
            dir.join(format!("{parent}-{}", clip.wav.file_name().unwrap_or_default().to_string_lossy()))
        });
        if let Some(p) = &wav16k {
            audio.write_wav(p)?;
        }
        let mut opts = base.clone();
        opts.decode.language = LanguageChoice::Fixed(clip.lang.clone());
        let r = t.transcribe(&audio.samples, &opts)?;
        let c = cer::cer(&clip.reference, &r.text);
        let entry: &mut (f64, usize) = sum_cer.entry(clip.lang.clone()).or_default();
        entry.0 += c;
        entry.1 += 1;
        sum_audio += f64::from(r.audio_secs);
        sum_compute += f64::from(r.encode_secs + r.decode_secs);
        let parent = clip.wav.parent().and_then(|p| p.file_name()).unwrap_or_default().to_string_lossy();
        println!(
            "{:<32} {} CER {:.3}  RTF {:.2} (enc {:.2} s, dec {:.2} s, T={})  {}",
            format!("{parent}/{}", clip.wav.file_name().unwrap_or_default().to_string_lossy()),
            clip.lang,
            c,
            r.real_time_factor(),
            r.encode_secs,
            r.decode_secs,
            r.temperature,
            r.text
        );
        rows.push(serde_json::json!({
            "wav": clip.wav,
            "wav16k": wav16k,
            "lang": clip.lang,
            "text": clip.reference,
            "transcript": r.text,
            "ids": r.tokens,
            "cer": c,
            "audio_seconds": r.audio_secs,
            "encode_seconds": r.encode_secs,
            "decode_seconds": r.decode_secs,
            "temperature": r.temperature,
            "avg_logprob": r.avg_logprob,
            "no_speech_prob": r.no_speech_prob,
            "compression_ratio": r.compression_ratio,
        }));
    }
    for (lang, (sum, n)) in &sum_cer {
        println!("mean CER {lang}: {:.4} over {n} clips", sum / *n as f64);
    }
    println!(
        "RTF {:.3} ({:.1} s of compute for {:.1} s of audio) on the {} in {:?}",
        sum_compute / sum_audio.max(1e-9),
        sum_compute,
        sum_audio,
        device::describe(t.device()),
        t.dtype()
    );
    if let Some(out) = out {
        std::fs::write(&out, serde_json::to_string_pretty(&rows)?)?;
        eprintln!("wrote {}", out.display());
    }
    Ok(())
}

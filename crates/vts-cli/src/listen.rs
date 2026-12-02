//! `vts listen`: speech recognition on its own (`docs/design/stt.md`).
//! Transcribes a WAV file (cut into turns by the voice activity detector
//! when longer than Whisper's 30 s), or listens to the microphone and
//! prints each turn as it is heard: always, or push-to-talk with Enter.
//! Either way a turn passes the listener's checks before it is printed, so
//! what is printed is what the conversation would hear (`--raw` shows a
//! file's pieces as Whisper wrote them).

use std::io::BufRead as _;
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use clap::Args;
use vts_live::ears::SttDevice;
use vts_live::{EarSettings, ListenMode};
use vts_stt::audio::Audio;
use vts_stt::listener::{Discard, Event, Listener, Source};
use vts_stt::vad;

/// Which recogniser and where it runs (shared with `vts talk`).
#[derive(Args, Debug, Clone)]
pub struct EarArgs {
    /// Whisper: small, large-v3-turbo, kotoba-v2, a repository id in the
    /// Hugging Face cache or a checkpoint directory [default: the best
    /// downloaded one for the device and language: small on the CPU]
    #[arg(long, value_name = "MODEL")]
    pub stt_model: Option<String>,
    /// Where Whisper runs: cpu, auto (a GPU with 2.5 GB free), cuda,
    /// cuda:N or metal (a GPU needs a `--features cuda` build)
    #[arg(long, value_name = "DEVICE", default_value = "cpu")]
    pub stt_device: SttDevice,
    /// Quiet that ends a turn, in milliseconds
    #[arg(long, value_name = "MS", default_value_t = 600)]
    pub end_silence: u32,
}

impl EarArgs {
    pub fn settings(&self, language: Option<vts_persona::Language>, mode: ListenMode) -> EarSettings {
        EarSettings {
            model: self.stt_model.clone().unwrap_or_default(),
            device: self.stt_device,
            language,
            mode,
            end_silence_ms: self.end_silence,
            muted: false,
        }
    }
}

#[derive(Args)]
pub struct ListenArgs {
    /// A WAV file to transcribe; without one, the microphone
    #[arg(value_name = "WAV")]
    wav: Option<PathBuf>,
    #[command(flatten)]
    ear: EarArgs,
    /// The language spoken: ko, ja or auto (Korean or Japanese, detected)
    #[arg(long, value_name = "LANG", default_value = "auto")]
    lang: String,
    /// What the file says: print the character error rate against it (over
    /// the pieces printed)
    #[arg(long, value_name = "TEXT", requires = "wav")]
    reference: Option<String>,
    /// Print every piece of the file as Whisper wrote it, without the
    /// listener's checks (no speech, phrases Whisper invents over noise, low
    /// confidence)
    #[arg(long, requires = "wav")]
    raw: bool,
    /// Push-to-talk on the microphone: Enter starts talking, Enter again
    /// stops
    #[arg(long, conflicts_with = "wav")]
    ptt: bool,
    /// The input device (part of its id or name; `--devices` lists them)
    #[arg(long, value_name = "NAME", conflicts_with = "wav")]
    input: Option<String>,
    /// Stop listening after this many seconds
    #[arg(long, value_name = "S", conflicts_with = "wav")]
    seconds: Option<f64>,
    /// Print the input level once a second
    #[arg(long, conflicts_with = "wav")]
    meter: bool,
    /// List the input devices and exit
    #[arg(long, exclusive = true)]
    devices: bool,
}

pub fn run(args: ListenArgs) -> Result<()> {
    if args.devices {
        for device in vts_stt::mic::input_devices()? {
            println!("{device}");
        }
        return Ok(());
    }
    let language = match args.lang.as_str() {
        "auto" => None,
        code => Some(vts_persona::Language::parse(code).with_context(|| format!("--lang {code}: ko, ja or auto"))?),
    };
    let mode = if args.ptt { ListenMode::PushToTalk } else { ListenMode::HalfDuplex };
    let settings = args.ear.settings(language, mode);
    let started = Instant::now();
    let (transcriber, place) = settings.load().map_err(anyhow::Error::msg)?;
    eprintln!("{place} ({:.1} s to load)", started.elapsed().as_secs_f32());
    match &args.wav {
        Some(wav) => transcribe(transcriber, &settings, wav, args.reference.as_deref(), args.raw),
        None => listen(transcriber, &settings, &args),
    }
}

/// Why a turn was not heard, in a few words.
fn describe(reason: &Discard) -> String {
    match reason {
        Discard::TooShort => "too short to be speech".into(),
        Discard::Muted => "muted, or she was speaking".into(),
        Discard::NoSpeech => "no speech".into(),
        Discard::LowConfidence { text, confidence } => format!("unsure ({confidence:.2}): {text}"),
        Discard::Phrase { text } => format!("what Whisper writes over noise: {text}"),
        Discard::Failed { error } => format!("not transcribed: {error}"),
    }
}

/// A file: each turn's text, its timings and the model's confidence. A
/// piece the listener's checks drop (Whisper's "MBC 뉴스 ..." over silence)
/// is reported on stderr and left out of the CER, unless `raw`.
fn transcribe(
    transcriber: vts_stt::Transcriber,
    settings: &EarSettings,
    wav: &PathBuf,
    reference: Option<&str>,
    raw: bool,
) -> Result<()> {
    let config = settings.listener_config();
    let audio = Audio::read_wav(wav)?.to_16k();
    let pieces: Vec<(f64, Vec<f32>)> = if audio.samples.len() <= vts_stt::mel::CHUNK_SAMPLES {
        vec![(0.0, audio.samples)]
    } else {
        vad::split(&audio.samples, &config.vad).into_iter().map(|s| (s.audio_start, s.samples)).collect()
    };
    let mut text = Vec::new();
    for (start, samples) in pieces {
        let t = transcriber.transcribe(&samples, &config.transcribe)?;
        let dropped = if raw { None } else { config.judge(&t) };
        match &dropped {
            None => println!("[{start:6.2} s] [{}] {}", t.language, t.text),
            Some(reason) => eprintln!("[{start:6.2} s] dropped: {}", describe(reason)),
        }
        eprintln!(
            "  {:.2} s of audio: encoder {:.2} s, decoder {:.2} s; confidence {:.2}, no-speech {:.2}{}",
            t.audio_secs,
            t.encode_secs,
            t.decode_secs,
            t.confidence(),
            t.no_speech_prob,
            if t.no_speech { " (no speech)" } else { "" }
        );
        if dropped.is_none() {
            text.push(t.text);
        }
    }
    if let Some(reference) = reference {
        let heard = text.join(" ");
        println!("CER {:.3}", vts_stt::cer::cer(reference, &heard));
    }
    Ok(())
}

/// The microphone: events as they come.
fn listen(transcriber: vts_stt::Transcriber, settings: &EarSettings, args: &ListenArgs) -> Result<()> {
    let source = Source::Microphone { device: args.input.clone() };
    let listener = Listener::start(transcriber, source, settings.listener_config())?;
    let ear = listener.handle();
    let (lines, input) = mpsc::channel::<()>();
    if args.ptt {
        std::thread::spawn(move || {
            for _ in std::io::stdin().lock().lines().map_while(Result::ok) {
                if lines.send(()).is_err() {
                    break;
                }
            }
        });
        eprintln!("push-to-talk: Enter to start talking, Enter again to stop; Ctrl+C ends");
    } else {
        drop(lines);
        eprintln!("listening; Ctrl+C ends");
    }
    let started = Instant::now();
    let mut pressed = false;
    let mut meter = Instant::now();
    loop {
        if args.seconds.is_some_and(|s| started.elapsed().as_secs_f64() >= s) {
            ear.stop();
        }
        if input.try_recv().is_ok() {
            pressed = !pressed;
            ear.set_pressed(pressed);
            eprintln!("{}", if pressed { "[talking… Enter to stop]" } else { "[released]" });
        }
        if args.meter && meter.elapsed() >= Duration::from_secs(1) {
            eprintln!("level {:6.1} dBFS{}", ear.level_db(), if ear.gated() { " (gated)" } else { "" });
            meter = Instant::now();
        }
        match listener.events().recv_timeout(Duration::from_millis(20)) {
            Ok(Event::Started { source, sample_rate }) => eprintln!("{source} at {sample_rate} Hz"),
            Ok(Event::SpeechStarted { at }) => eprintln!("[{at:6.2} s] speech…"),
            Ok(Event::SpeechEnded { start, end }) => eprintln!("[{start:6.2}–{end:6.2} s] transcribing…"),
            Ok(Event::Utterance(u)) => {
                println!("[{}] {}", u.language, u.text);
                eprintln!(
                    "  {:.1} s of speech, transcribed in {:.2} s, confidence {:.2}; {:.2} s after the end of speech",
                    u.speech_secs,
                    u.transcribe_secs,
                    u.confidence,
                    u.ended_at.elapsed().as_secs_f64()
                );
            }
            Ok(Event::Discarded { start, end, reason }) => {
                eprintln!("[{start:6.2}–{end:6.2} s] dropped: {}", describe(&reason))
            }
            Ok(Event::Error(e)) => eprintln!("error: {e}"),
            Ok(Event::Finished) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => bail!("the listener ended unexpectedly"),
        }
    }
    let _ = listener.stop();
    Ok(())
}

//! A terminal chat with a character project that speaks: each line typed
//! is a user turn (typing while she speaks cuts her off), `/stop` stops
//! her, `/quit` ends. The voice goes to a WAV file (by default, so nothing
//! plays out loud) or to the speakers.
//!
//! ```sh
//! export VTS_LLM_BASE_URL=http://127.0.0.1:8081/v1 VTS_LLM_MODEL=qwen3-vl-8b
//! cargo run --release -p vts-live --example talk -- --project workspace/out/integrate/projects/silver \
//!     --wav workspace/out/live/talk.wav --device cpu
//! # scripted: each --say after the previous reply (or --barge-after S seconds into it), then exit
//! cargo run --release -p vts-live --example talk -- --project DIR --wav out.wav --say "안녕!" --say "뭐 해?"
//! ```

use std::io::BufRead as _;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context as _, bail};
use clap::Parser;
use vts_live::{
    Character, ConductorOptions, DeviceOutput, FileSink, Live, Llm, Phase, Playout, SystemClock, VoiceSettings,
    VoiceState,
};
use vts_persona::chat::ChatOptions;
use vts_persona::llm::{ApiKey, Client, Endpoint, Timeouts, UreqTransport};

#[derive(Parser)]
struct Args {
    /// The character project folder.
    #[arg(long)]
    project: PathBuf,
    /// Write what is heard (silences included) to this WAV file.
    #[arg(long, conflicts_with = "speakers")]
    wav: Option<PathBuf>,
    /// Play on the default audio output instead.
    #[arg(long)]
    speakers: bool,
    /// Loudness on the speakers, 0..1.
    #[arg(long, default_value_t = 0.5)]
    volume: f32,
    /// Where the voice runs: auto (the GPU if it has room), cpu, gpu.
    #[arg(long, default_value = "auto")]
    device: String,
    /// The Base model: 0.6b or 1.7b.
    #[arg(long, default_value = "0.6b")]
    base: String,
    /// Text only: no voice.
    #[arg(long)]
    no_voice: bool,
    /// The LLM server's API root [env: VTS_LLM_BASE_URL].
    #[arg(long)]
    base_url: Option<String>,
    /// The model [env: VTS_LLM_MODEL].
    #[arg(long)]
    model: Option<String>,
    /// The environment variable that holds the API key.
    #[arg(long, default_value = "VTS_LLM_API_KEY")]
    key_env: String,
    /// The language to answer in (default: the card's).
    #[arg(long)]
    lang: Option<String>,
    /// Scripted turns, sent one after another; the program ends after the
    /// last reply.
    #[arg(long)]
    say: Vec<String>,
    /// Send each scripted turn this many seconds after the previous reply
    /// is first heard (barge-in), instead of after it ends.
    #[arg(long)]
    barge_after: Option<f64>,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let character = Character::open(&args.project)?;
    for note in &character.notes {
        eprintln!("note: {note}");
    }
    let base_url = args
        .base_url
        .clone()
        .or_else(|| std::env::var("VTS_LLM_BASE_URL").ok())
        .filter(|v| !v.is_empty())
        .context("set --base-url or VTS_LLM_BASE_URL")?;
    let model = args.model.clone().or_else(|| std::env::var("VTS_LLM_MODEL").ok()).unwrap_or_default();
    if model.is_empty() {
        bail!("set --model or VTS_LLM_MODEL");
    }
    let endpoint = Endpoint::new(base_url, model).with_api_key(ApiKey::from_env(&args.key_env));
    let timeouts = Timeouts { stream_idle: Duration::from_secs(60), ..Timeouts::default() };
    let llm: Arc<dyn Llm> = Arc::new(Client::with_transport(endpoint, UreqTransport::new(timeouts)));

    let language = args.lang.as_deref().map(|l| vts_persona::Language::parse(l).context("ko or ja")).transpose()?;
    let options =
        ConductorOptions { chat: ChatOptions { language, ..ChatOptions::default() }, ..ConductorOptions::default() };
    let checkpoint = match args.base.as_str() {
        "1.7b" => vts_voice::Checkpoint::Base1_7B,
        _ => vts_voice::Checkpoint::Base0_6B,
    };
    let device = vts_voice::DeviceChoice::parse(&args.device).context("--device: auto, cpu or gpu")?;
    let voice = if args.no_voice {
        None
    } else {
        character.voice_factory(VoiceSettings { checkpoint, device, ..VoiceSettings::default() })
    };

    let playout = Playout::new(vts_voice::SAMPLE_RATE, Arc::new(SystemClock::new()));
    let (sink, speakers) = if args.speakers {
        let output = DeviceOutput::open(playout.clone(), args.volume)?;
        eprintln!("playing on {}", output.description());
        (None, Some(output))
    } else {
        (Some(FileSink::start(playout.clone(), args.wav.as_deref())?), None)
    };
    let live = Live::start(character.card.clone(), options, Some(llm), voice, playout);
    println!("{} — type to talk, /stop to stop her, /quit to end", character.name);

    let (lines, input) = mpsc::channel::<String>();
    // Scripted, the sender stays (unused): the loop below then waits its
    // 20 ms instead of spinning on a closed channel.
    let _scripted = if args.say.is_empty() {
        std::thread::spawn(move || {
            for line in std::io::stdin().lock().lines().map_while(Result::ok) {
                if lines.send(line).is_err() {
                    break;
                }
            }
        });
        None
    } else {
        Some(lines)
    };
    let mut script: std::collections::VecDeque<String> = args.say.iter().cloned().collect();
    let mut last = vts_live::Snapshot::default();
    let mut printed_records = 0;
    let mut sent = 0usize;
    let mut heard_at: Option<Instant> = None;
    let start = Instant::now();
    loop {
        let snapshot = live.snapshot();
        if snapshot.voice != last.voice {
            match &snapshot.voice {
                VoiceState::Loading => println!("[voice] loading…"),
                VoiceState::Ready(place) => println!("[voice] ready: {place} ({:.1} s)", start.elapsed().as_secs_f32()),
                VoiceState::Failed(e) => println!("[voice] failed: {e}"),
                VoiceState::Off => println!("[voice] off: text only"),
            }
        }
        if snapshot.phase != last.phase {
            println!("[{}]", snapshot.phase.label());
            if snapshot.phase == Phase::Speaking {
                heard_at = Some(Instant::now());
            }
        }
        if snapshot.subtitle != last.subtitle && !snapshot.subtitle.is_empty() && snapshot.phase != Phase::Listening {
            println!("  ♪ {}", snapshot.subtitle);
        }
        if snapshot.error != last.error
            && let Some(error) = &snapshot.error
        {
            println!("[error] {error}");
        }
        for record in live.records_from(printed_records) {
            let cut = if record.interrupted { " (cut off)" } else { "" };
            println!("you: {}\nher{cut}: {}\n  {}", record.user, record.said, record.latencies.summary());
            printed_records += 1;
        }
        last = snapshot;

        // Scripted turns: the next after the last reply (or into it).
        // (The first snapshot may come before the voice starts loading.)
        let ready = args.no_voice || matches!(last.voice, VoiceState::Ready(_) | VoiceState::Failed(_));
        let finished = live.record_count() >= sent;
        if ready && let Some(next) = script.front() {
            let barge = args.barge_after.is_some_and(|after| {
                last.phase == Phase::Speaking && heard_at.is_some_and(|h| h.elapsed().as_secs_f64() >= after)
            });
            if sent == 0 || (finished && last.phase == Phase::Listening) || barge {
                println!("> {next}");
                live.say(next.clone());
                script.pop_front();
                sent += 1;
                heard_at = None;
                std::thread::sleep(Duration::from_millis(50));
                continue;
            }
        }
        if !args.say.is_empty() && script.is_empty() && finished {
            break;
        }
        match input.recv_timeout(Duration::from_millis(20)) {
            Ok(line) => match line.trim() {
                "" => {}
                "/quit" => break,
                "/stop" => live.interrupt(),
                text => live.say(text.to_owned()),
            },
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) if args.say.is_empty() => break,
            Err(mpsc::RecvTimeoutError::Disconnected) => {}
        }
    }
    let records = live.records();
    live.shutdown(Duration::from_secs(2));
    drop(speakers);
    if let Some(sink) = sink {
        let path = sink.path().map(|p| p.display().to_string());
        let samples = sink.finish()?;
        if let Some(path) = path {
            println!("wrote {path} ({:.1} s)", samples as f64 / f64::from(vts_voice::SAMPLE_RATE));
        }
    }
    for record in &records {
        println!("turn {}: {}", record.turn, record.latencies.summary());
    }
    Ok(())
}

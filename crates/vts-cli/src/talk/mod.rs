//! `vts talk`: a conversation with a character project in the terminal
//! (`docs/design/live.md`). Turns are typed, spoken into the microphone
//! (push-to-talk with Enter, or always listening) or read from WAV files;
//! her replies stream from the LLM and are spoken sentence by sentence to
//! the speakers or into a WAV file. Scripted runs (`--hear`, `--say`) end
//! after the last reply and can log the lip-sync and expression timeline
//! and a report per turn (`timeline`).

mod timeline;

use std::collections::VecDeque;
use std::io::BufRead as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use clap::Args;
use vts_live::ears::Source;
use vts_live::{
    Character, ConductorOptions, DeviceOutput, EarSnapshot, EarState, Ears, FileSink, Heard, ListenMode, Listening,
    Live, Llm, Phase, Playout, Snapshot, SystemClock, VoiceSettings, VoiceState,
};
use vts_persona::chat::{ChatOptions, PromptOptions};
use vts_persona::llm::{Client, Timeouts, UreqTransport};
use vts_persona::{Emotion, Language};
use vts_voice::DeviceChoice;

use crate::listen::EarArgs;
use crate::persona::{self, EndpointArgs};
use crate::voice::Base;
use timeline::{Timeline, TurnSource};

#[derive(Args)]
pub struct TalkArgs {
    #[command(flatten)]
    endpoint: EndpointArgs,
    /// The character project folder
    #[arg(long, value_name = "DIR")]
    project: PathBuf,
    /// How to listen to the microphone: off (typed turns only), ptt (an
    /// empty line starts talking, another stops), continuous (deaf while
    /// she speaks) or headphones (speaking stops her)
    #[arg(long, value_name = "MODE", default_value = "off")]
    listen: Listening,
    /// The input device (part of its id or name; `vts listen --devices`)
    #[arg(long, value_name = "NAME")]
    input: Option<String>,
    #[command(flatten)]
    ear: EarArgs,
    /// Spoken turns from WAV files, one after another, each after the last
    /// reply (then the --say turns); the run ends after the last reply. A
    /// FILE.txt beside FILE.wav is what it says: the report gives the CER
    #[arg(long, value_name = "WAV")]
    hear: Vec<PathBuf>,
    /// Typed turns, one after another; the run ends after the last reply
    #[arg(long, value_name = "TEXT")]
    say: Vec<String>,
    /// Send each scripted turn this many seconds after her reply is first
    /// heard (barge-in), instead of after it ends
    #[arg(long, value_name = "S")]
    barge_after: Option<f64>,
    /// Write her voice to this WAV file as it is heard (silences included)
    /// instead of playing it
    #[arg(short, long, value_name = "WAV")]
    out: Option<PathBuf>,
    /// Loudness on the speakers, 0 to 1
    #[arg(long, value_name = "X", default_value_t = 0.5, conflicts_with = "out")]
    volume: f32,
    /// Where the voice runs: auto (the GPU when it has room for it), cpu,
    /// gpu, cuda:N or metal
    #[arg(long, value_name = "DEVICE", default_value = "auto")]
    voice_device: DeviceChoice,
    /// The Base model that speaks her voice
    #[arg(long, value_enum, value_name = "MODEL", default_value = "0.6b")]
    base: Base,
    /// Text only: no voice
    #[arg(long)]
    no_voice: bool,
    /// The language: she answers in it and speech recognition hears it
    /// [default: hers, from the card; speech in Korean or Japanese is
    /// detected and she answers in it]
    #[arg(long, value_name = "LANG")]
    lang: Option<String>,
    /// Log what is heard every 10 ms (her mouth, its vowel, her
    /// expression, the cues; tab-separated) to this file
    #[arg(long, value_name = "TSV")]
    timeline: Option<PathBuf>,
    /// Write each turn's results to this JSON file: what was heard and its
    /// CER, the reply, the latencies from the end of speech, and how the
    /// mouth followed the audio (needs --out)
    #[arg(long, value_name = "JSON")]
    report: Option<PathBuf>,
}

/// Where her voice goes.
enum Output {
    Speakers(#[expect(dead_code, reason = "held while it plays")] DeviceOutput),
    File(FileSink),
}

/// A scripted turn.
enum Scripted {
    Hear(PathBuf),
    Say(String),
}

pub fn run(args: TalkArgs) -> Result<()> {
    let character = Character::open(&args.project)?;
    for note in &character.notes {
        eprintln!("note: {note}");
    }
    let language = args
        .lang
        .as_deref()
        .map(|l| Language::parse(l).with_context(|| format!("--lang {l}: ko or ja")))
        .transpose()?;
    if args.report.is_some() && args.out.is_none() {
        bail!("--report measures the lip-sync against the audio: give --out too");
    }
    let scripted = !args.hear.is_empty() || !args.say.is_empty();
    let listen = args.listen.0;

    let endpoint = persona::endpoint(&args.endpoint, true)?;
    // A conversation waits a minute at most for the next token.
    let timeouts = Timeouts { stream_idle: Duration::from_secs(60), ..Timeouts::default() };
    let llm: Arc<dyn Llm> = Arc::new(Client::with_transport(endpoint, UreqTransport::new(timeouts)));

    // The puppet, for the expressions the prompt offers and the timeline.
    let model = character.model.as_deref().map(vts_model::Model::load).transpose()?;
    let expressions = model.as_ref().map(|m| m.expressions.iter().filter_map(|e| Emotion::from_expression_id(&e.id)));
    let chat = ChatOptions {
        language,
        prompt: PromptOptions { expressions: expressions.map(Iterator::collect), ..PromptOptions::default() },
        ..ChatOptions::default()
    };
    let voice = if args.no_voice {
        None
    } else {
        let settings =
            VoiceSettings { checkpoint: args.base.checkpoint(), device: args.voice_device, ..VoiceSettings::default() };
        let factory = character.voice_factory(settings);
        if factory.is_none() {
            eprintln!("note: the project has no voice: replies are text only");
        }
        factory
    };

    let playout = Playout::new(vts_voice::SAMPLE_RATE, Arc::new(SystemClock::new()));
    let started = Instant::now();
    let output = match &args.out {
        Some(path) => {
            Output::File(FileSink::start(playout.clone(), Some(path)).with_context(|| format!("{}", path.display()))?)
        }
        None => {
            let device = DeviceOutput::open(playout.clone(), args.volume.clamp(0.0, 1.0))?;
            eprintln!("playing on {}", device.description());
            Output::Speakers(device)
        }
    };
    let live = Live::start(
        character.card.clone(),
        ConductorOptions { chat, ..ConductorOptions::default() },
        Some(llm),
        voice,
        playout,
    );

    let ears = if listen.is_some() || !args.hear.is_empty() {
        // Files are heard as the always-listening modes hear them.
        let mode = match (listen, args.hear.is_empty()) {
            (Some(mode), true) => mode,
            (Some(ListenMode::FullDuplex), false) => ListenMode::FullDuplex,
            _ => ListenMode::HalfDuplex,
        };
        let source = args.hear.is_empty().then(|| Source::Microphone { device: args.input.clone() });
        Some(Ears::start(live.turns(), args.ear.settings(language, mode), source))
    } else {
        None
    };

    // Only a run that logs or reports samples what is heard.
    let mut timeline = if args.timeline.is_some() || args.report.is_some() {
        Some(Timeline::new(started, model, args.timeline.as_deref())?)
    } else {
        None
    };
    let mut script: VecDeque<Scripted> =
        args.hear.iter().cloned().map(Scripted::Hear).chain(args.say.iter().cloned().map(Scripted::Say)).collect();

    println!(
        "{} — type to talk{}, /stop stops her, /quit ends",
        character.name,
        match listen {
            Some(ListenMode::PushToTalk) if !scripted => "; an empty line starts talking, another sends it",
            Some(_) if !scripted => ", or just speak",
            _ => "",
        }
    );
    let (lines, input) = mpsc::channel::<String>();
    if scripted {
        drop(lines);
    } else {
        std::thread::spawn(move || {
            for line in std::io::stdin().lock().lines().map_while(Result::ok) {
                if lines.send(line).is_err() {
                    break;
                }
            }
        });
    }

    let mut last = Snapshot::default();
    let mut last_ears = EarSnapshot::default();
    let mut printed = 0;
    let mut heard_seen = 0;
    // Turns sent so far, in order: where each came from.
    let mut sources: Vec<TurnSource> = Vec::new();
    // The file being heard, and the turns heard before it started.
    let mut hearing: Option<(PathBuf, usize)> = None;
    let mut first_heard_at: Option<Instant> = None;
    let mut pressed = false;
    loop {
        let snapshot = live.snapshot();
        let ear = ears.as_ref().map(Ears::snapshot).unwrap_or_default();
        report_changes(&last, &snapshot, started);
        if let Some(ears) = &ears {
            report_ears(&last_ears, &ear);
            let heard = ears.heard();
            for h in &heard[heard_seen..] {
                let file = hearing.as_ref().map(|(path, _)| path.clone());
                sources.push(TurnSource::heard(h.clone(), file));
            }
            heard_seen = heard.len();
        }
        if snapshot.phase == Phase::Speaking && last.phase != Phase::Speaking {
            first_heard_at = Some(Instant::now());
        }
        let records = live.records();
        for record in &records[printed..] {
            let cut = if record.interrupted { " (cut off)" } else { "" };
            println!(
                "you: {}\n{}{cut}: {}\n  {}",
                record.user,
                character.name,
                record.said,
                record.latencies.summary()
            );
            printed += 1;
        }
        if let Some(timeline) = &mut timeline {
            timeline.sample(&live, &snapshot);
        }
        last = snapshot;
        last_ears = ear;

        // Scripted turns: the next once the last is answered (or barged
        // into), the voice and the ears ready.
        let voice_ready = !matches!(last.voice, VoiceState::Loading);
        let ears_ready = ears.as_ref().is_none_or(|_| !matches!(last_ears.state, EarState::Loading));
        let file_done = hearing.is_none() || (last_ears.idle && last_ears.transcribing == 0 && !last_ears.hearing);
        if file_done {
            hearing = None;
        }
        let answered = records.len() >= sources.len() && last.phase == Phase::Listening;
        let barge = args.barge_after.is_some_and(|after| {
            last.phase == Phase::Speaking && first_heard_at.is_some_and(|t| t.elapsed().as_secs_f64() >= after)
        });
        if voice_ready
            && ears_ready
            && file_done
            && (answered || barge)
            && let Some(next) = script.pop_front()
        {
            first_heard_at = None;
            match next {
                Scripted::Hear(path) => {
                    println!("> (speaking) {}", path.display());
                    if let Some(ears) = &ears {
                        ears.listen(Source::File { path: path.clone(), realtime: true });
                    }
                    hearing = Some((path, heard_seen));
                }
                Scripted::Say(text) => {
                    println!("> {text}");
                    live.say(text.clone());
                    sources.push(TurnSource::typed(text));
                }
            }
            continue;
        }
        if scripted && script.is_empty() && file_done && answered {
            break;
        }
        if let EarState::Failed(error) = &last_ears.state
            && scripted
        {
            bail!("speech recognition: {error}");
        }

        match input.recv_timeout(Duration::from_millis(10)) {
            Ok(line) => match line.trim() {
                "" if listen == Some(ListenMode::PushToTalk) => {
                    if let Some(ears) = &ears {
                        pressed = !pressed;
                        if pressed {
                            ears.press();
                            println!("[talking… an empty line sends it]");
                        } else {
                            ears.release();
                        }
                    }
                }
                "" => {}
                "/quit" => break,
                "/stop" => live.interrupt(),
                text => {
                    live.say(text.to_owned());
                    sources.push(TurnSource::typed(text.to_owned()));
                }
            },
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) if !scripted => break,
            Err(mpsc::RecvTimeoutError::Disconnected) => {}
        }
    }

    let records = live.records();
    if let Some(ears) = ears {
        ears.shutdown(Duration::from_secs(5));
    }
    live.shutdown(Duration::from_secs(2));
    let wav = match output {
        Output::File(sink) => {
            let path = sink.path().map(Path::to_owned);
            let samples = sink.finish()?;
            if let Some(path) = &path {
                println!("wrote {} ({:.1} s)", path.display(), samples as f64 / f64::from(vts_voice::SAMPLE_RATE));
            }
            path
        }
        Output::Speakers(_) => None,
    };
    let Some(mut timeline) = timeline else { return Ok(()) };
    let rows = timeline.finish()?;
    if let Some(path) = &args.timeline {
        println!("wrote {} ({rows} rows)", path.display());
    }
    if let (Some(report), Some(wav)) = (&args.report, &wav) {
        let turns = timeline::report(&records, &sources, &timeline, wav)?;
        timeline::print(&turns);
        std::fs::write(report, serde_json::to_string_pretty(&turns)?)
            .with_context(|| format!("cannot write {}", report.display()))?;
        println!("wrote {}", report.display());
    }
    Ok(())
}

/// Prints what changed in the conversation.
fn report_changes(last: &Snapshot, now: &Snapshot, started: Instant) {
    if now.voice != last.voice {
        match &now.voice {
            VoiceState::Loading => println!("[voice] loading…"),
            VoiceState::Ready(place) => println!("[voice] {place} ({:.1} s)", started.elapsed().as_secs_f32()),
            VoiceState::Failed(e) => println!("[voice] failed: {e}"),
            VoiceState::Off => println!("[voice] off: text only"),
        }
    }
    if now.phase != last.phase {
        println!("[{}]", now.phase.label());
    }
    if now.subtitle != last.subtitle && !now.subtitle.is_empty() && now.phase != Phase::Listening {
        println!("  ♪ {}", now.subtitle);
    }
    if now.error != last.error
        && let Some(error) = &now.error
    {
        println!("[error] {error}");
    }
}

/// Prints what changed in the ears.
fn report_ears(last: &EarSnapshot, now: &EarSnapshot) {
    if now.state != last.state {
        match &now.state {
            EarState::Loading => println!("[ears] loading…"),
            EarState::Ready(place) => println!("[ears] {place}"),
            EarState::Failed(e) => println!("[ears] failed: {e}"),
        }
    }
    if now.hearing && !last.hearing {
        println!("[hearing…]");
    }
    if now.transcribing > last.transcribing {
        println!("[transcribing…]");
    }
    if now.last != last.last
        && let Some(Heard { text, code, confidence, .. }) = &now.last
    {
        println!("[heard, {code}, confidence {confidence:.2}] {text}");
    }
    if now.note != last.note
        && let Some(note) = &now.note
    {
        println!("[ears] {note}");
    }
    if now.error != last.error
        && let Some(error) = &now.error
    {
        println!("[ears] error: {error}");
    }
}

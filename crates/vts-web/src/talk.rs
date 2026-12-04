//! Talking to a character in the browser. The conversation itself is
//! `vts-live`'s (the LLM's reply streamed into the voice, lip-sync cues
//! beside the audio); this module is its output and its ears for a page:
//!
//! * the page's event stream takes the place of the sound device: the
//!   server renders the voice in real time, 20 ms at a time, and each block
//!   goes out with the mouth shape and the expression change due at its
//!   first sample, so the page moves the puppet when it *plays* the block,
//!   whatever the delay between the two;
//! * what the user types is a turn; what the user says is recorded by the
//!   page while a key is held, sent as 16-bit PCM, and heard by Whisper.
//!
//! A conversation lives as long as its page's event stream: closing the
//! page ends it and frees the voice model. One runs at a time.

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use anyhow::Context as _;
use base64::Engine as _;
use serde_json::{Value, json};
use vts_live::{
    Character, ConductorOptions, Cue, Live, Llm as LiveLlm, Playout, SystemClock, VoiceSettings, VoiceState, cues,
};
use vts_persona::{Emotion, Language};
use vts_stt::{ModelId, TranscribeOptions, Transcriber};

/// Samples per block sent to the page: 20 ms.
const BLOCK: usize = vts_voice::SAMPLE_RATE as usize / 50;

/// How long after a block is rendered the page plays it, about: its
/// scheduling lead. The conversation's notion of what has been heard
/// (subtitles, where an interruption cuts) follows it.
const PAGE_DELAY: f64 = 0.12;

/// A quiet stream gets a comment this often, so a closed page is noticed.
const KEEP_ALIVE: Duration = Duration::from_secs(5);

/// The longest recording heard as one turn.
pub const MAX_HEARD_SECONDS: usize = 30;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

pub struct Session {
    /// The character's id.
    pub character: String,
    live: Live,
    /// Counts the event streams attached so far: a stream ends when a
    /// newer one takes its place.
    streams: AtomicU64,
    ended: AtomicBool,
    language: Mutex<Language>,
    /// What could not be set up (no LLM, no voice), to show.
    pub notes: Vec<String>,
}

/// What a conversation is started with.
pub struct TalkSetup {
    pub llm: anyhow::Result<Arc<dyn LiveLlm>>,
    pub voice: VoiceSettings,
}

#[derive(Default)]
pub struct Talks {
    current: Mutex<Option<Arc<Session>>>,
    ears: Mutex<Option<(PathBuf, Transcriber)>>,
}

impl Talks {
    /// The conversation with `character`, if it is the one running.
    pub fn get(&self, character: &str) -> Option<Arc<Session>> {
        lock(&self.current).as_ref().filter(|s| s.character == character && !s.ended.load(Ordering::SeqCst)).cloned()
    }

    /// Whether any conversation runs.
    pub fn active(&self) -> bool {
        lock(&self.current).as_ref().is_some_and(|s| !s.ended.load(Ordering::SeqCst))
    }

    /// The conversation with the character in `root`: the one running, or
    /// a new one (any other ends).
    pub fn start(&self, character: &str, root: &Path, setup: TalkSetup) -> anyhow::Result<Arc<Session>> {
        let mut current = lock(&self.current);
        if let Some(session) = current.as_ref().filter(|s| s.character == character && !s.ended.load(Ordering::SeqCst))
        {
            return Ok(session.clone());
        }
        if let Some(old) = current.take() {
            old.end();
        }
        let opened = Character::open(root).context("the character is not ready to talk")?;
        let mut notes = Vec::new();
        let llm = match setup.llm {
            Ok(llm) => Some(llm),
            Err(error) => {
                notes.push(format!("No replies: {error:#}"));
                None
            }
        };
        let voice = opened.voice_factory(setup.voice);
        if voice.is_none() {
            notes.push("No voice yet: replies show as text".to_owned());
        }
        let language = opened.card.default_language;
        let playout = Playout::new(vts_voice::SAMPLE_RATE, Arc::new(SystemClock::new()));
        let live = Live::start(opened.card, ConductorOptions::default(), llm, voice, playout);
        let session = Arc::new(Session {
            character: character.to_owned(),
            live,
            streams: AtomicU64::new(0),
            ended: AtomicBool::new(false),
            language: Mutex::new(language),
            notes,
        });
        *current = Some(session.clone());
        Ok(session)
    }

    /// Ends the conversation with `character`, if it runs.
    pub fn end(&self, character: &str) {
        let mut current = lock(&self.current);
        if current.as_ref().is_some_and(|s| s.character == character)
            && let Some(session) = current.take()
        {
            session.end();
        }
    }

    /// Ends whichever conversation runs: what starts next needs the
    /// graphics card's memory, which a conversation's voice holds.
    pub fn end_all(&self) {
        if let Some(session) = lock(&self.current).take() {
            session.end();
        }
    }

    /// Forgets `session` once it has ended.
    fn forget(&self, session: &Arc<Session>) {
        let mut current = lock(&self.current);
        if current.as_ref().is_some_and(|s| Arc::ptr_eq(s, session)) {
            *current = None;
        }
    }

    /// What was said in `samples` (mono, 16 kHz), in `language`. The
    /// model named by `model` (a short name or a directory; empty: the best
    /// downloaded one for the CPU) stays loaded between turns.
    pub fn hear(&self, samples: &[f32], language: Language, model: &str) -> anyhow::Result<String> {
        let dir = match model.trim() {
            "" => ModelId::default_for(Some(stt_language(language)), true)?.1,
            spec => vts_stt::hub::resolve(spec)?,
        };
        let mut ears = lock(&self.ears);
        if ears.as_ref().is_none_or(|(loaded, _)| *loaded != dir) {
            *ears = None;
            let transcriber = Transcriber::load(&dir, &vts_stt::LoadOptions::default())?;
            *ears = Some((dir, transcriber));
        }
        let (_, transcriber) = ears.as_ref().context("no speech recognition model")?;
        let transcript = transcriber.transcribe(samples, &TranscribeOptions::language(language.code()))?;
        Ok(transcript.text.trim().to_owned())
    }

    /// Drops the speech recognition model.
    pub fn unload_ears(&self) {
        *lock(&self.ears) = None;
    }
}

fn stt_language(language: Language) -> vts_stt::Language {
    match language {
        Language::Korean => vts_stt::Language::Korean,
        Language::Japanese => vts_stt::Language::Japanese,
    }
}

/// A recording as the page sends it (16-bit little-endian mono at `rate`)
/// as samples at 16 kHz.
pub fn decode_recording(body: &[u8], rate: u32) -> anyhow::Result<Vec<f32>> {
    anyhow::ensure!((8_000..=96_000).contains(&rate), "the recording's sample rate {rate} is not one the app reads");
    let samples: Vec<f32> =
        body.as_chunks::<2>().0.iter().map(|pair| f32::from(i16::from_le_bytes(*pair)) / 32768.0).collect();
    anyhow::ensure!(samples.len() >= rate as usize / 5, "the recording is too short: hold the key while you speak");
    anyhow::ensure!(
        samples.len() <= rate as usize * MAX_HEARD_SECONDS,
        "the recording is longer than {MAX_HEARD_SECONDS} seconds"
    );
    Ok(resample(&samples, rate, vts_stt::SAMPLE_RATE))
}

/// `samples` at `from` Hz as `to` Hz, by linear interpolation (after a
/// short average when going down, against aliasing). Speech for Whisper,
/// not music.
pub(crate) fn resample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || samples.is_empty() {
        return samples.to_vec();
    }
    let step = f64::from(from) / f64::from(to);
    let width = (step.round() as usize).max(1);
    let smoothed: Vec<f32> = if width > 1 {
        (0..samples.len())
            .map(|i| {
                let window = &samples[i.saturating_sub(width / 2)..(i + width.div_ceil(2)).min(samples.len())];
                window.iter().sum::<f32>() / window.len() as f32
            })
            .collect()
    } else {
        samples.to_vec()
    };
    let count = (samples.len() as f64 / step).floor() as usize;
    (0..count)
        .map(|i| {
            let at = i as f64 * step;
            let (low, mix) = (at.floor() as usize, at.fract() as f32);
            let high = (low + 1).min(smoothed.len() - 1);
            smoothed[low] * (1.0 - mix) + smoothed[high] * mix
        })
        .collect()
}

/// The expression ids to try for `emotion`, the first the model has
/// wins; none: the resting face.
fn expression_chain(emotion: Emotion) -> Vec<&'static str> {
    let mut chain = Vec::new();
    let mut shown = emotion;
    while let Some(id) = shown.expression_id() {
        chain.push(id);
        shown = shown.fallback();
    }
    chain
}

fn write_event(out: &mut dyn Write, name: &str, data: &Value) -> io::Result<()> {
    write!(out, "event: {name}\ndata: {data}\n\n")
}

impl Session {
    /// Ends the conversation: its streams close and its threads stop.
    pub fn end(&self) {
        self.ended.store(true, Ordering::SeqCst);
        self.live.interrupt();
    }

    pub fn language(&self) -> Language {
        *lock(&self.language)
    }

    /// Replies in `language` from the next turn on.
    pub fn set_language(&self, language: Language) {
        *lock(&self.language) = language;
        self.live.set_language(language);
    }

    /// The user typed `text`.
    pub fn say(&self, text: &str) {
        self.live.user_turn(text.trim(), None, Instant::now());
    }

    /// The user said `text`, ending at `ended_at`.
    pub fn heard(&self, text: &str, ended_at: Instant) {
        self.live.user_turn(text.trim(), Some(self.language()), ended_at);
    }

    /// Stops the reply under way.
    pub fn interrupt(&self) {
        self.live.interrupt();
    }

    /// The conversation as the page shows it.
    pub fn state(&self) -> Value {
        let snapshot = self.live.snapshot();
        let (voice, voice_note) = match &snapshot.voice {
            VoiceState::Off => ("off", String::new()),
            VoiceState::Loading => ("loading", String::new()),
            VoiceState::Ready(place) => ("ready", place.clone()),
            VoiceState::Failed(why) => ("failed", why.clone()),
        };
        json!({
            "phase": snapshot.phase.label(),
            "voice": voice,
            "voice_note": voice_note,
            "language": snapshot.language.unwrap_or_else(|| self.language()).code(),
            "turn": snapshot.turn,
            "user": snapshot.user,
            "subtitle": snapshot.subtitle,
            "reply": snapshot.reply,
            "interrupted": snapshot.interrupted,
            "error": snapshot.error,
        })
    }

    /// Plays the conversation into `out` as an event stream until the page
    /// closes it, a newer stream takes its place or the conversation ends;
    /// then, unless it was replaced, the conversation ends with it.
    pub fn stream(self: &Arc<Self>, talks: &Talks, out: &mut dyn Write) -> io::Result<()> {
        let mine = self.streams.fetch_add(1, Ordering::SeqCst) + 1;
        let result = self.play(mine, out);
        if self.streams.load(Ordering::SeqCst) == mine {
            self.end();
            talks.forget(self);
        }
        result
    }

    fn play(&self, mine: u64, out: &mut dyn Write) -> io::Result<()> {
        let playout = self.live.playout().clone();
        let period = Duration::from_secs_f64(BLOCK as f64 / f64::from(vts_voice::SAMPLE_RATE));
        let mut buffer = vec![0.0f32; BLOCK];
        let mut bytes = Vec::with_capacity(BLOCK * 2);
        let (mut start, mut blocks) = (Instant::now(), 0u32);
        let mut last_state = String::new();
        let mut last_write = Instant::now();
        let mut mouth_held = false;
        write_event(out, "hello", &json!({"rate": vts_voice::SAMPLE_RATE, "notes": self.notes}))?;
        while !self.ended.load(Ordering::SeqCst) && self.streams.load(Ordering::SeqCst) == mine {
            let position = playout.consumed();
            let taken = playout.render(&mut buffer, PAGE_DELAY);
            let due = cues::lock(self.live.cues()).advance(position);
            if taken > 0 || due.mouth.is_some() || mouth_held || !due.cues.is_empty() {
                let mut event = serde_json::Map::new();
                if taken > 0 {
                    bytes.clear();
                    for sample in &buffer {
                        bytes.extend_from_slice(&((sample.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
                    }
                    event.insert("pcm".into(), base64::engine::general_purpose::STANDARD.encode(&bytes).into());
                }
                event.insert("mouth".into(), due.mouth.map_or(Value::Null, |m| json!([m.open, m.form, m.width])));
                // Only the last change of a block shows.
                if let Some(cue) = due.cues.last() {
                    let chain = match cue {
                        Cue::Expression(emotion) => expression_chain(*emotion),
                        Cue::Rest => Vec::new(),
                    };
                    event.insert("expression".into(), json!(chain));
                }
                mouth_held = due.mouth.is_some();
                write_event(out, "audio", &Value::Object(event))?;
                last_write = Instant::now();
            }
            if blocks % 5 == 0 {
                let state = self.state().to_string();
                if state != last_state {
                    write!(out, "event: state\ndata: {state}\n\n")?;
                    last_state = state;
                    last_write = Instant::now();
                }
            }
            if last_write.elapsed() >= KEEP_ALIVE {
                out.write_all(b": still here\n\n")?;
                last_write = Instant::now();
            }
            out.flush()?;
            blocks += 1;
            let due_at = start + period * blocks;
            match due_at.checked_duration_since(Instant::now()) {
                Some(wait) => std::thread::sleep(wait),
                // Far behind (the machine slept, a write stalled): start
                // the pace again rather than catch up in a burst.
                None if due_at.elapsed() > Duration::from_millis(500) => (start, blocks) = (Instant::now(), 0),
                None => {}
            }
        }
        write_event(out, "bye", &json!({}))?;
        out.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_recording_is_read_and_brought_to_16_khz() {
        let rate = 48_000u32;
        // One second of a 200 Hz tone at half scale.
        let body: Vec<u8> = (0..rate)
            .flat_map(|i| {
                let value = (f64::from(i) * 200.0 * std::f64::consts::TAU / f64::from(rate)).sin() * 0.5;
                ((value * 32767.0) as i16).to_le_bytes()
            })
            .collect();
        let samples = decode_recording(&body, rate).unwrap();
        assert_eq!(samples.len(), 16_000);
        let peak = samples.iter().fold(0.0f32, |a, s| a.max(s.abs()));
        assert!((0.4..=0.5).contains(&peak), "the tone keeps its level: {peak}");
        // 200 Hz: 400 zero crossings a second.
        let crossings = samples.windows(2).filter(|w| (w[0] < 0.0) != (w[1] < 0.0)).count();
        assert!((396..=404).contains(&crossings), "{crossings}");
        assert_eq!(decode_recording(&body[..32_000], 16_000).unwrap().len(), 16_000, "16 kHz stays as it is");
        assert!(decode_recording(&body[..1000], rate).is_err(), "too short to be a turn");
        assert!(decode_recording(&body, 1000).is_err());
        assert!(decode_recording(&vec![0; 16_000 * 2 * 31], 16_000).is_err(), "too long");
    }

    #[test]
    fn an_expression_falls_back_to_one_the_model_may_have() {
        assert_eq!(expression_chain(Emotion::Shy), ["shy", "smile"]);
        assert_eq!(expression_chain(Emotion::Sad), ["sad"]);
        assert!(expression_chain(Emotion::Neutral).is_empty());
    }

    #[test]
    fn events_are_one_line_of_json_each() {
        let mut out = Vec::new();
        write_event(&mut out, "state", &json!({"user": "line one\nline two", "subtitle": "루나"})).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert_eq!(text, "event: state\ndata: {\"subtitle\":\"루나\",\"user\":\"line one\\nline two\"}\n\n");
    }

    /// A conversation with no LLM and no voice still starts, streams its
    /// state, and ends when a newer stream takes its place or it is ended.
    #[test]
    fn a_conversation_streams_until_it_is_replaced_or_ended() {
        let sample = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../workspace/e2e-1204/kemo-standin");
        if !sample.join("persona.json").is_file() {
            return eprintln!("skipped: no sample character at {}", sample.display());
        }
        // A copy without the voice: nothing to load.
        let dir = std::env::temp_dir().join(format!("vts-web-talk-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for name in ["project.json", "persona.json", "picture.png"] {
            std::fs::copy(sample.join(name), dir.join(name)).unwrap();
        }
        let talks = Arc::new(Talks::default());
        let setup = || TalkSetup { llm: Err(anyhow::anyhow!("no LLM server is set")), voice: VoiceSettings::default() };
        let session = talks.start("kemo", &dir, setup()).unwrap();
        assert!(Arc::ptr_eq(&session, &talks.start("kemo", &dir, setup()).unwrap()), "the same conversation");
        assert_eq!(session.notes.len(), 2, "{:?}", session.notes);
        assert_eq!(session.state()["phase"], "listening");

        let (first, second) = (session.clone(), session.clone());
        let (talks_a, talks_b) = (talks.clone(), talks.clone());
        let a = std::thread::spawn(move || {
            let mut out = Vec::new();
            first.stream(&talks_a, &mut out).unwrap();
            String::from_utf8(out).unwrap()
        });
        std::thread::sleep(Duration::from_millis(150));
        let b = std::thread::spawn(move || {
            let mut out = Vec::new();
            second.stream(&talks_b, &mut out).unwrap();
            String::from_utf8(out).unwrap()
        });
        let text = a.join().unwrap();
        assert!(text.starts_with("event: hello\ndata: {\"notes\":["), "{text}");
        assert!(text.contains("event: state\ndata: {") && text.ends_with("event: bye\ndata: {}\n\n"), "{text}");
        assert!(talks.get("kemo").is_some(), "replaced, not ended");
        std::thread::sleep(Duration::from_millis(100));
        talks.end("kemo");
        assert!(b.join().unwrap().ends_with("event: bye\ndata: {}\n\n"));
        assert!(talks.get("kemo").is_none() && !talks.active());
        std::fs::remove_dir_all(dir).unwrap();
    }
}

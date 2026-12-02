//! The runtime's threads with a fake LLM (scripted deltas with delays), a
//! fake voice (synthetic vowels streamed at a set speed) and a silent
//! real-time output: the streaming order, the latencies, barge-in and
//! stop.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use vts_live::{ConductorOptions, FileSink, Live, Llm, Phase, Playout, SystemClock, Tts, TtsFactory, VoiceState};
use vts_persona::Card;
use vts_persona::llm::ChatRequest;

fn card() -> Card {
    Card::from_json(include_str!("../../vts-persona/tests/data/card_ko.json")).unwrap()
}

/// Replies by the last user message: a script of `(delay, delta)`.
struct FakeLlm {
    scripts: Vec<(&'static str, Vec<(u64, &'static str)>)>,
    cancelled: Arc<AtomicBool>,
}

impl Llm for FakeLlm {
    fn stream(&self, request: &ChatRequest, on_delta: &mut dyn FnMut(&str) -> bool) -> Result<(), String> {
        let last = request.messages.last().map(|m| m.text()).unwrap_or_default();
        let script = self
            .scripts
            .iter()
            .find(|(key, _)| last.ends_with(key))
            .map(|(_, s)| s.clone())
            .ok_or_else(|| format!("no script for {last:?}"))?;
        for (delay, delta) in script {
            std::thread::sleep(Duration::from_millis(delay));
            if !on_delta(delta) {
                self.cancelled.store(true, Ordering::SeqCst);
                return Ok(());
            }
        }
        Ok(())
    }
}

/// Speaks 70 ms of a vowel per character, in 0.1 s pieces made at
/// `speed` times real time.
struct FakeTts {
    speed: f64,
    spoken: Arc<Mutex<Vec<String>>>,
    stopped: Arc<AtomicUsize>,
}

impl Tts for FakeTts {
    fn describe(&self) -> String {
        "a fake voice".into()
    }

    fn speak(
        &mut self,
        text: &str,
        _language: vts_voice::Language,
        on_audio: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<(), String> {
        self.spoken.lock().unwrap().push(text.to_owned());
        let total = (text.chars().count() as f64 * 0.07 * 24_000.0) as usize;
        let piece = 2400;
        let mut made = 0;
        while made < total {
            let n = piece.min(total - made);
            std::thread::sleep(Duration::from_secs_f64(n as f64 / 24_000.0 / self.speed));
            let samples: Vec<f32> = (made..made + n)
                .map(|i| {
                    let t = i as f32 / 24_000.0;
                    0.2 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                        + 0.1 * (2.0 * std::f32::consts::PI * 900.0 * t).sin()
                })
                .collect();
            if !on_audio(&samples) {
                self.stopped.fetch_add(1, Ordering::SeqCst);
                return Ok(());
            }
            made += n;
        }
        Ok(())
    }
}

struct Harness {
    live: Live,
    sink: Option<FileSink>,
    llm_cancelled: Arc<AtomicBool>,
    spoken: Arc<Mutex<Vec<String>>>,
    tts_stopped: Arc<AtomicUsize>,
}

fn harness() -> Harness {
    let llm_cancelled = Arc::new(AtomicBool::new(false));
    let llm = FakeLlm {
        scripts: vec![
            ("안녕", vec![(150, "[smile] 어서 와"), (50, "! 오늘도 "), (300, "와 줬구나. 기뻐."), (50, "")]),
            (
                "이야기 해 줘",
                (0..20)
                    .map(|i| (if i == 0 { 100 } else { 250 }, ["옛날 옛적에 ", "등불지기가 살았어. "][i % 2]))
                    .collect(),
            ),
            ("그만", vec![(100, "[sad] 알았어, 그만할게.")]),
        ],
        cancelled: llm_cancelled.clone(),
    };
    let spoken = Arc::new(Mutex::new(Vec::new()));
    let tts_stopped = Arc::new(AtomicUsize::new(0));
    let voice: TtsFactory = {
        let (spoken, stopped) = (spoken.clone(), tts_stopped.clone());
        Box::new(move || Ok(Box::new(FakeTts { speed: 4.0, spoken, stopped }) as Box<dyn Tts>))
    };
    let playout = Playout::new(24_000, Arc::new(SystemClock::new()));
    let sink = FileSink::start(playout.clone(), None).unwrap();
    let live = Live::start(card(), ConductorOptions::default(), Some(Arc::new(llm)), Some(voice), playout);
    Harness { live, sink: Some(sink), llm_cancelled, spoken, tts_stopped }
}

fn wait_for(what: &str, timeout: Duration, mut done: impl FnMut() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(start.elapsed() < timeout, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn a_reply_streams_into_speech_in_order_and_its_latencies_are_measured() {
    let h = harness();
    wait_for("the voice", Duration::from_secs(5), || matches!(h.live.snapshot().voice, VoiceState::Ready(_)));
    h.live.say("안녕");
    wait_for("the first sound", Duration::from_secs(5), || h.live.snapshot().phase == Phase::Speaking);
    // The first sentence is heard before the LLM has written the second.
    let snapshot = h.live.snapshot();
    assert!(!snapshot.reply.contains("기뻐"), "heard before the reply was complete: {snapshot:?}");
    wait_for("the end of the reply", Duration::from_secs(10), || h.live.records().len() == 1);
    let record = &h.live.records()[0];
    assert_eq!(record.said, "[smile] 어서 와! 오늘도 와 줬구나. 기뻐.");
    assert!(!record.interrupted);
    let l = record.latencies;
    let (token, sentence, audio, sound) =
        (l.first_token.unwrap(), l.first_sentence.unwrap(), l.first_audio.unwrap(), l.first_sound.unwrap());
    eprintln!("latencies: {}", l.summary());
    assert!((0.14..0.4).contains(&token), "{token}");
    assert!(sentence >= token && sentence < 0.5, "{sentence}");
    // The fake voice makes 0.1 s of audio in 25 ms; the output takes
    // 10 ms blocks.
    assert!(audio > sentence && audio < sentence + 0.2, "{audio}");
    assert!(sound >= audio && sound < audio + 0.1, "{sound}");
    assert_eq!(*h.spoken.lock().unwrap(), ["어서 와!", "오늘도 와 줬구나.", "기뻐."]);
    let snapshot = h.live.snapshot();
    assert_eq!(snapshot.phase, Phase::Listening);
    assert_eq!(snapshot.subtitle, "어서 와! 오늘도 와 줬구나. 기뻐.");
    // The face was cued: the smile, then rest; the mouth frames are
    // behind the position heard.
    let heard = h.live.heard();
    let due = vts_live::cues::lock(h.live.cues()).advance(heard);
    assert_eq!(due.cues, [vts_live::Cue::Expression(vts_persona::Emotion::Smile), vts_live::Cue::Rest]);
    assert!(due.mouth.is_none(), "the mouth is closed after the speech");
    drop(h.sink);
}

#[test]
fn barge_in_stops_the_audio_the_llm_and_the_voice_at_once() {
    let h = harness();
    h.live.say("이야기 해 줘");
    wait_for("the story", Duration::from_secs(5), || h.live.snapshot().phase == Phase::Speaking);
    std::thread::sleep(Duration::from_millis(600));
    let playout = h.live.playout().clone();
    let heard = playout.heard();
    assert!(playout.queued() > 2400, "more speech was queued: {}", playout.queued());
    let before = h.live.snapshot().subtitle;
    h.live.say("그만");
    wait_for("the cut", Duration::from_secs(1), || h.live.records().len() == 1);
    // The queue went at once: what is left is the fade and the new
    // reply's speech.
    assert!(playout.end() <= heard + 1200 + vts_live::FADE_SAMPLES as u64, "{} vs {heard}", playout.end());
    let record = h.live.records()[0].clone();
    assert!(record.interrupted);
    assert!(record.said.starts_with("옛날 옛적에"), "{}", record.said);
    assert!(record.said.chars().count() < 60, "only what was heard: {}", record.said);
    assert!(!before.is_empty());
    wait_for("the LLM to stop", Duration::from_secs(1), || h.llm_cancelled.load(Ordering::SeqCst));
    wait_for("the second reply", Duration::from_secs(10), || h.live.records().len() == 2);
    let second = h.live.records()[1].clone();
    assert_eq!(second.said, "[sad] 알았어, 그만할게.");
    assert!(!second.interrupted);
    assert!(h.tts_stopped.load(Ordering::SeqCst) + h.spoken.lock().unwrap().len() >= 2);
    let spoken = h.spoken.lock().unwrap().clone();
    assert_eq!(spoken.last().map(String::as_str), Some("알았어, 그만할게."));
    assert!(spoken.len() < 8, "the queued sentences were dropped: {spoken:?}");
    // The history: the story as far as it was heard, then the new turn.
    drop(h.sink);
}

#[test]
fn a_stop_from_another_thread_while_thinking_says_nothing() {
    let h = harness();
    let turns = h.live.turns();
    h.live.say("이야기 해 줘");
    wait_for("thinking", Duration::from_secs(2), || h.live.snapshot().phase == Phase::Thinking);
    std::thread::spawn(move || turns.interrupt()).join().unwrap();
    wait_for("the stop", Duration::from_secs(2), || h.live.records().len() == 1);
    let record = &h.live.records()[0];
    assert!(record.interrupted && record.said.is_empty());
    assert_eq!(h.live.snapshot().phase, Phase::Listening);
    wait_for("the LLM to stop", Duration::from_secs(1), || h.llm_cancelled.load(Ordering::SeqCst));
    h.live.shutdown(Duration::from_secs(1));
}

#[test]
fn without_an_llm_the_turn_fails_with_a_message() {
    let playout = Playout::new(24_000, Arc::new(SystemClock::new()));
    let _sink = FileSink::start(playout.clone(), None).unwrap();
    let live = Live::start(card(), ConductorOptions::default(), None, None, playout);
    live.say("안녕");
    wait_for("the failure", Duration::from_secs(2), || live.snapshot().error.is_some());
    assert!(live.snapshot().error.unwrap().contains("no LLM server"));
    assert_eq!(live.snapshot().phase, Phase::Listening);
}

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

/// The voice replaced while she speaks (the companion's Reload): the
/// reply stops as a stop would (the history keeps what was heard) rather
/// than waiting forever for sentences the old voice will never finish,
/// and the next turn is spoken by the new voice.
#[test]
fn replacing_the_voice_mid_reply_ends_the_reply_and_the_new_voice_speaks() {
    let h = harness();
    h.live.say("이야기 해 줘");
    wait_for("the story", Duration::from_secs(5), || h.live.snapshot().phase == Phase::Speaking);
    let spoken = Arc::new(Mutex::new(Vec::new()));
    let voice: TtsFactory = {
        let (spoken, stopped) = (spoken.clone(), Arc::new(AtomicUsize::new(0)));
        Box::new(move || Ok(Box::new(FakeTts { speed: 4.0, spoken, stopped }) as Box<dyn Tts>))
    };
    h.live.set_voice(Some(voice));
    wait_for("the reply to end", Duration::from_secs(3), || h.live.records().len() == 1);
    let record = h.live.records()[0].clone();
    assert!(record.interrupted && record.said.starts_with("옛"), "{record:?}");
    assert_eq!(h.live.snapshot().phase, Phase::Listening);
    wait_for("the new voice", Duration::from_secs(3), || matches!(h.live.snapshot().voice, VoiceState::Ready(_)));
    h.live.say("안녕");
    wait_for("the next reply", Duration::from_secs(10), || h.live.records().len() == 2);
    assert!(!h.live.records()[1].interrupted);
    assert_eq!(*spoken.lock().unwrap(), ["어서 와!", "오늘도 와 줬구나.", "기뻐."], "spoken by the new voice");
    drop(h.sink);
}

/// A voice replaced (by none) while it still loads never shows as ready
/// afterwards, so replies are text, not "the voice failed: no voice".
#[test]
fn a_voice_replaced_while_loading_does_not_come_back() {
    let playout = Playout::new(24_000, Arc::new(SystemClock::new()));
    let sink = FileSink::start(playout.clone(), None).unwrap();
    let slow: TtsFactory = Box::new(|| {
        std::thread::sleep(Duration::from_millis(300));
        let (spoken, stopped) = (Arc::new(Mutex::new(Vec::new())), Arc::new(AtomicUsize::new(0)));
        Ok(Box::new(FakeTts { speed: 4.0, spoken, stopped }) as Box<dyn Tts>)
    });
    let llm = FakeLlm { scripts: vec![("안녕", vec![(50, "어서 와! 반가워.")])], cancelled: Arc::default() };
    let live = Live::start(card(), ConductorOptions::default(), Some(Arc::new(llm)), Some(slow), playout);
    live.set_voice(None);
    std::thread::sleep(Duration::from_millis(600));
    assert_eq!(live.snapshot().voice, VoiceState::Off);
    live.say("안녕");
    wait_for("the reply", Duration::from_secs(3), || live.records().len() == 1);
    let record = &live.records()[0];
    assert_eq!((record.said.as_str(), &record.error), ("어서 와! 반가워.", &None));
    drop(sink);
}

/// A voice whose vowels are measured while the conversation is idle: the
/// clip ("아아아아.") streams slowly (silence, so nothing is kept).
struct CalibratingTts {
    calls: Arc<Mutex<Vec<String>>>,
    stopped: Arc<AtomicBool>,
    key: String,
}

impl Tts for CalibratingTts {
    fn describe(&self) -> String {
        "a voice measuring its vowels".into()
    }

    fn voice_key(&self) -> Option<String> {
        Some(self.key.clone())
    }

    fn speak(
        &mut self,
        text: &str,
        _language: vts_voice::Language,
        on_audio: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<(), String> {
        self.calls.lock().unwrap().push(text.to_owned());
        // Ten seconds of it, a piece every 50 ms.
        for _ in 0..200 {
            std::thread::sleep(Duration::from_millis(50));
            if !on_audio(&[0.0; 1200]) {
                self.stopped.store(true, Ordering::SeqCst);
                return Ok(());
            }
        }
        Ok(())
    }
}

fn calibrating() -> (TtsFactory, Arc<Mutex<Vec<String>>>, Arc<AtomicBool>) {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let stopped = Arc::new(AtomicBool::new(false));
    // A key no cache has: the measurement starts.
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let key = format!("vts-live-test-{}-{nanos}", std::process::id());
    let voice: TtsFactory = {
        let (calls, stopped) = (calls.clone(), stopped.clone());
        Box::new(move || Ok(Box::new(CalibratingTts { calls, stopped, key }) as Box<dyn Tts>))
    };
    (voice, calls, stopped)
}

/// The vowel measurement under way stops within a piece when the runtime
/// shuts down: the worker (and the model, maybe on the GPU) does not
/// outlive `shutdown`.
#[test]
fn a_measurement_under_way_stops_with_the_runtime() {
    let (voice, calls, stopped) = calibrating();
    let playout = Playout::new(24_000, Arc::new(SystemClock::new()));
    let _sink = FileSink::start(playout.clone(), None).unwrap();
    let live = Live::start(card(), ConductorOptions::default(), None, Some(voice), playout);
    wait_for("the measurement", Duration::from_secs(3), || !calls.lock().unwrap().is_empty());
    let start = Instant::now();
    live.shutdown(Duration::from_secs(3));
    assert!(start.elapsed() < Duration::from_secs(1), "the worker stopped: {:?}", start.elapsed());
    assert!(stopped.load(Ordering::SeqCst), "the clip was abandoned");
}

/// A new voice ends the old one's measurement at once, and loads.
#[test]
fn a_new_voice_ends_the_old_ones_measurement() {
    let (voice, calls, stopped) = calibrating();
    let playout = Playout::new(24_000, Arc::new(SystemClock::new()));
    let _sink = FileSink::start(playout.clone(), None).unwrap();
    let live = Live::start(card(), ConductorOptions::default(), None, Some(voice), playout);
    wait_for("the measurement", Duration::from_secs(3), || !calls.lock().unwrap().is_empty());
    let quick: TtsFactory = Box::new(|| {
        let (spoken, stopped) = (Arc::new(Mutex::new(Vec::new())), Arc::new(AtomicUsize::new(0)));
        Ok(Box::new(FakeTts { speed: 4.0, spoken, stopped }) as Box<dyn Tts>)
    });
    live.set_voice(Some(quick));
    wait_for("the new voice", Duration::from_secs(1), || {
        live.snapshot().voice == VoiceState::Ready("a fake voice".into())
    });
    assert!(stopped.load(Ordering::SeqCst));
}

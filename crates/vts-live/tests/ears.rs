//! Speech recognition as the conversation's input: the bridge fed with the
//! listener's events (a turn heard becomes a user turn with its language
//! and its end of speech, a start of speech stops her, half-duplex goes
//! deaf while she speaks), and, with whisper-small in the Hugging Face
//! cache and the integration clips present, a real clip heard through
//! [`Ears`] and answered.

use std::sync::Arc;
use std::time::{Duration, Instant};

use vts_live::ears::{Bridge, Source};
use vts_live::{
    ConductorOptions, EarSettings, EarSnapshot, EarState, Ears, FileSink, ListenMode, Live, Llm, Phase, Playout,
    SystemClock, Tts, TtsFactory,
};
use vts_persona::llm::ChatRequest;
use vts_persona::{Card, Language};
use vts_stt::listener::{Discard, Event, Utterance};

fn card() -> Card {
    Card::from_json(include_str!("../../vts-persona/tests/data/card_ko.json")).unwrap()
}

/// Answers every turn with three sentences, a delta every 40 ms.
struct ScriptLlm;

impl Llm for ScriptLlm {
    fn stream(&self, _request: &ChatRequest, on_delta: &mut dyn FnMut(&str) -> bool) -> Result<(), String> {
        for delta in ["[smile] 어서 와! ", "오늘도 와 줬구나. ", "같이 밤하늘을 보자."] {
            std::thread::sleep(Duration::from_millis(40));
            if !on_delta(delta) {
                break;
            }
        }
        Ok(())
    }
}

/// 80 ms of a tone per character, made five times faster than real time.
struct ToneTts;

impl Tts for ToneTts {
    fn describe(&self) -> String {
        "a tone".into()
    }

    fn speak(
        &mut self,
        text: &str,
        _language: vts_voice::Language,
        on_audio: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<(), String> {
        let total = (text.chars().count() as f64 * 0.08 * 24_000.0) as usize;
        for start in (0..total).step_by(2400) {
            std::thread::sleep(Duration::from_millis(20));
            let piece: Vec<f32> = (start..(start + 2400).min(total)).map(|i| 0.2 * (i as f32 * 0.06).sin()).collect();
            if !on_audio(&piece) {
                break;
            }
        }
        Ok(())
    }
}

struct Conversation {
    live: Live,
    _sink: FileSink,
}

fn conversation() -> Conversation {
    let playout = Playout::new(24_000, Arc::new(SystemClock::new()));
    let sink = FileSink::start(playout.clone(), None).unwrap();
    let llm: Arc<dyn Llm> = Arc::new(ScriptLlm);
    let voice: TtsFactory = Box::new(|| Ok(Box::new(ToneTts) as Box<dyn Tts>));
    let live = Live::start(card(), ConductorOptions::default(), Some(llm), Some(voice), playout);
    Conversation { live, _sink: sink }
}

fn utterance(text: &str, language: &str, ended_at: Instant) -> Event {
    Event::Utterance(Utterance {
        text: text.into(),
        language: language.into(),
        start: 0.0,
        end: 1.0,
        confidence: 0.9,
        avg_logprob: -0.1,
        no_speech_prob: 0.01,
        speech_secs: 0.8,
        transcribe_secs: 0.5,
        cut: false,
        ended_at,
    })
}

fn wait_for(what: &str, mut done: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !done() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn a_turn_heard_is_a_user_turn_timed_from_the_end_of_speech() {
    let c = conversation();
    let mut bridge = Bridge::new(c.live.turns(), ListenMode::HalfDuplex);
    let mut ears = EarSnapshot::default();
    assert!(bridge.handle(Event::SpeechStarted { at: 0.2 }, &mut ears).is_none());
    assert!(ears.hearing);
    bridge.handle(Event::SpeechEnded { start: 0.2, end: 1.0 }, &mut ears);
    assert!(!ears.hearing);
    assert_eq!(ears.transcribing, 1);

    let ended_at = Instant::now() - Duration::from_millis(800);
    let heard = bridge.handle(utterance(" 안녕! ", "ko", ended_at), &mut ears).expect("a turn");
    assert_eq!((heard.text.as_str(), heard.language), ("안녕!", Some(Language::Korean)));
    assert!(heard.delay() >= 0.8, "{}", heard.delay());
    assert_eq!(ears.transcribing, 0);
    assert_eq!(ears.last.as_ref(), Some(&heard));

    // Half-duplex: deaf while she speaks, not before or after.
    assert!(!bridge.deaf());
    wait_for("her speech", || c.live.snapshot().phase == Phase::Speaking);
    assert!(bridge.deaf());
    bridge.set_mode(ListenMode::FullDuplex);
    assert!(!bridge.deaf(), "headphones: listening while she speaks");
    bridge.set_mode(ListenMode::PushToTalk);
    assert!(!bridge.deaf(), "push-to-talk: the key opens the microphone, not the phase");
    bridge.set_mode(ListenMode::HalfDuplex);

    wait_for("the reply", || c.live.records().len() == 1);
    let record = &c.live.records()[0];
    assert_eq!(record.user, "안녕!");
    assert!(!record.interrupted);
    let latencies = record.latencies;
    assert!(latencies.received >= 0.79 && latencies.received < 1.5, "counted from the end of speech: {latencies:?}");
    assert!(latencies.first_sound.unwrap() > latencies.received);
    assert!(!bridge.deaf());
}

#[test]
fn speaking_stops_her_and_a_japanese_turn_switches_her_language() {
    let c = conversation();
    let mut bridge = Bridge::new(c.live.turns(), ListenMode::FullDuplex);
    let mut ears = EarSnapshot::default();
    bridge.handle(utterance("이야기 해 줘", "ko", Instant::now()), &mut ears);
    wait_for("her speech", || c.live.snapshot().phase == Phase::Speaking);
    std::thread::sleep(Duration::from_millis(200));
    // The user starts speaking over her (headphones): she stops at once.
    bridge.handle(Event::SpeechStarted { at: 3.0 }, &mut ears);
    wait_for("the cut", || c.live.records().len() == 1);
    assert!(c.live.records()[0].interrupted, "{:?}", c.live.records());
    assert_eq!(c.live.snapshot().phase, Phase::Listening);

    // A cough: dropped, nothing sent.
    bridge.handle(Event::Discarded { start: 3.0, end: 3.1, reason: Discard::TooShort }, &mut ears);
    assert!(!ears.hearing);
    assert_eq!(ears.note.as_deref(), Some("too short to be speech"));
    // Words Whisper was unsure of: dropped after transcription.
    bridge.handle(Event::SpeechEnded { start: 4.0, end: 5.0 }, &mut ears);
    let unsure = Discard::LowConfidence { text: "음".into(), confidence: 0.3 };
    bridge.handle(Event::Discarded { start: 4.0, end: 5.0, reason: unsure }, &mut ears);
    assert_eq!(ears.transcribing, 0);
    assert_eq!(c.live.records().len(), 1);
    // A transcription that failed (out of GPU memory) answers its turn too.
    bridge.handle(Event::SpeechEnded { start: 6.0, end: 7.0 }, &mut ears);
    let failed = Discard::Failed { error: "transcribing 6.00-7.00 s: out of memory".into() };
    bridge.handle(Event::Discarded { start: 6.0, end: 7.0, reason: failed }, &mut ears);
    assert_eq!(ears.transcribing, 0);
    assert!(ears.error.as_deref().unwrap_or_default().contains("out of memory"));

    // Speech recognition says the language: the reply follows it.
    bridge.handle(utterance("こんにちは", "ja", Instant::now()), &mut ears);
    wait_for("the second reply", || c.live.records().len() == 2);
    assert_eq!(c.live.snapshot().language, Some(Language::Japanese));
    bridge.handle(Event::Finished, &mut ears);
    assert!(ears.idle);
}

#[test]
fn listen_modes_parse_and_settings_map_to_the_listener() {
    for mode in ListenMode::ALL {
        assert_eq!(ListenMode::parse(mode.name()), Some(mode));
    }
    assert_eq!(ListenMode::parse("push-to-talk"), Some(ListenMode::PushToTalk));
    assert_eq!(ListenMode::parse("loud"), None);
    let settings = EarSettings {
        mode: ListenMode::HalfDuplex,
        language: Some(Language::Japanese),
        end_silence_ms: 900,
        ..EarSettings::default()
    };
    let config = settings.listener_config();
    assert_eq!(config.mode, vts_stt::vad::Mode::Continuous);
    assert_eq!(config.vad.end_silence_ms, 900);
    assert_eq!(config.transcribe, vts_stt::TranscribeOptions::language("ja"));
    let ptt = EarSettings::default().listener_config();
    assert_eq!(ptt.mode, vts_stt::vad::Mode::PushToTalk);
    assert_eq!(ptt.transcribe, vts_stt::TranscribeOptions::default(), "Korean or Japanese, detected");
}

#[test]
fn a_model_that_is_not_there_fails_to_load_and_says_so() {
    let c = conversation();
    let settings = EarSettings { model: "/nonexistent/whisper".into(), ..EarSettings::default() };
    assert!(!settings.available());
    let ears = Ears::start(c.live.turns(), settings, None);
    wait_for("the failure", || matches!(ears.snapshot().state, EarState::Failed(_)));
    ears.shutdown(Duration::from_secs(1));
}

/// whisper-small hears a Korean clip of the integration run through the
/// listener and the bridge; the conversation answers it.
#[test]
fn a_real_clip_is_heard_and_answered() {
    let clip = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../workspace/out/integrate/voice/luna.wav");
    let settings = EarSettings {
        model: "small".into(),
        mode: ListenMode::HalfDuplex,
        // The clip pauses at its commas: one turn.
        end_silence_ms: 1500,
        ..EarSettings::default()
    };
    if std::env::var_os("VTS_TEST_EARS").is_none() {
        return eprintln!("skipped: set VTS_TEST_EARS=1 (needs whisper-small and {})", clip.display());
    }
    assert!(clip.is_file() && settings.available(), "VTS_TEST_EARS needs whisper-small and {}", clip.display());
    let c = conversation();
    let ears = Ears::start(c.live.turns(), settings, Some(Source::File { path: clip, realtime: false }));
    let deadline = Instant::now() + Duration::from_secs(300);
    while c.live.records().is_empty() {
        assert!(Instant::now() < deadline, "no answer: {:?}", ears.snapshot());
        std::thread::sleep(Duration::from_millis(20));
    }
    let heard = ears.heard();
    assert_eq!(heard.len(), 1, "{heard:?}");
    let reference = "안녕하세요, 오늘은 정말 아름다운 밤이에요. 어제 보았던 꽃이 아직 꽃을 피우는 것 같아요.";
    let cer = vts_stt::cer::cer(reference, &heard[0].text);
    assert!(cer < 0.1, "CER {cer}: {}", heard[0].text);
    assert_eq!(heard[0].language, Some(Language::Korean));
    let record = &c.live.records()[0];
    assert_eq!(record.user, heard[0].text);
    assert!(matches!(ears.snapshot().state, EarState::Ready(ref place) if place.starts_with("whisper small")));
    ears.shutdown(Duration::from_secs(5));
}

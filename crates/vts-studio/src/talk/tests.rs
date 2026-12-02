//! The conversation in the companion window, driven headlessly on wgpu
//! (`egui_kittest`) with a fake LLM and a fake voice: typing a turn, the
//! status line, the subtitle bubble, the mouth moving, Esc stopping her,
//! the push-to-talk key pausing her, leaving companion mode muting the
//! microphone, the settings popover and settings saved without the key;
//! and without a window, what `Talk::update` does with a broken sound
//! device, the bubble, the key's server, the scripted turns. Renders go to
//! `workspace/out/live/` for a look.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use eframe::egui;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable as _;
use vts_live::{Character, ConductorOptions, Live, Llm, Phase, Playout, SystemClock, Tts, TtsFactory};
use vts_persona::Card;
use vts_persona::llm::ChatRequest;

use super::Talk;
use crate::app::{Startup, StudioApp};
use crate::companion::Companion;
use crate::state::{LipSync, Studio};

/// Answers every turn with a script, a delta every 60 ms.
struct ScriptLlm(Vec<&'static str>);

impl Llm for ScriptLlm {
    fn stream(&self, _request: &ChatRequest, on_delta: &mut dyn FnMut(&str) -> bool) -> Result<(), String> {
        for delta in &self.0 {
            std::thread::sleep(Duration::from_millis(60));
            if !on_delta(delta) {
                break;
            }
        }
        Ok(())
    }
}

/// A vowel for 90 ms per character, made four times faster than real time.
struct VowelTts;

impl Tts for VowelTts {
    fn describe(&self) -> String {
        "a test voice".into()
    }

    fn speak(
        &mut self,
        text: &str,
        _language: vts_voice::Language,
        on_audio: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<(), String> {
        let formants = [(880.0, 90.0), (1450.0, 110.0), (3100.0, 180.0), (4100.0, 250.0)];
        let seconds = text.chars().count() as f32 * 0.09;
        let audio = vts_live::lipsync::synthetic_vowel(24_000, 240.0, &formants, seconds, 0.08);
        for piece in audio.chunks(2400) {
            std::thread::sleep(Duration::from_millis(25));
            if !on_audio(piece) {
                break;
            }
        }
        Ok(())
    }
}

fn character() -> Character {
    let card = Card::from_json(include_str!("../../../vts-persona/tests/data/card_ko.json")).unwrap();
    Character { root: std::env::temp_dir(), name: "Lumi".into(), card, model: None, voice: None, notes: Vec::new() }
}

fn talk(script: Vec<String>) -> Talk {
    let llm: Arc<dyn Llm> = Arc::new(ScriptLlm(vec![
        "[smile] 어서 와! ",
        "오늘도 와 줬구나. ",
        "등불이 반짝반짝 빛나고 있어. ",
        "같이 밤하늘을 보자.",
    ]));
    let voice: TtsFactory = Box::new(|| Ok(Box::new(VowelTts) as Box<dyn Tts>));
    let playout = Playout::new(24_000, Arc::new(SystemClock::new()));
    let live = Live::start(character().card, ConductorOptions::default(), Some(llm), Some(voice), playout);
    Talk::with_live(live, character(), script).unwrap()
}

fn harness(talk: Talk) -> crate::Gpu<Harness<'static, StudioApp>> {
    let mut studio = Studio::new(Some(1));
    studio.idle_on_load = false;
    studio.load(crate::state::tests::small_model(), "small.vts.json").unwrap();
    let startup = Startup { studio, companion: Companion::new(true), screenshot: None, wizard: None, talk: Some(talk) };
    // Korean text and the ⚙ glyph come from the system's fonts (eframe's
    // fallback), which the headless harness has none of: tofu there.
    let mut harness = crate::with_gpu(|| {
        Harness::builder()
            .with_size(egui::vec2(360.0, 540.0))
            .allow_missing_glyphs()
            .wgpu()
            .build_eframe(|cc| StudioApp::new(cc, startup).expect("the app starts"))
    });
    harness.run_steps(3);
    harness
}

/// Runs frames in real time until `done` (the conversation's threads
/// work in real time), at most `timeout`.
fn run_until(harness: &mut Harness<'_, StudioApp>, what: &str, timeout: Duration, done: impl Fn(&Talk) -> bool) {
    let start = Instant::now();
    loop {
        harness.step();
        let talk = harness.state().talk_for_test().expect("a conversation");
        if done(talk) {
            return;
        }
        assert!(start.elapsed() < timeout, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Stops the conversation's threads before the harness (and its GPU) goes.
fn finish(mut harness: crate::Gpu<Harness<'static, StudioApp>>) {
    if let Some(talk) = harness.state_mut().take_talk_for_test() {
        talk.shutdown();
    }
}

fn save(harness: &mut Harness<'_, StudioApp>, name: &str) {
    if let Ok(image) = harness.render() {
        let out = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../workspace/out/live");
        if std::fs::create_dir_all(&out).is_ok() {
            image.save(out.join(name)).ok();
        }
    }
}

#[test]
fn a_typed_turn_is_answered_aloud_with_a_subtitle_and_a_moving_mouth() {
    let mut harness = harness(talk(Vec::new()));
    harness.get_by_label_contains("listening");
    let input = harness.get_by_role(egui::accesskit::Role::TextInput);
    input.focus();
    input.type_text("안녕!");
    harness.run_steps(2);
    harness.key_press(egui::Key::Enter);
    run_until(&mut harness, "her voice", Duration::from_secs(5), |t| t.snapshot.phase == Phase::Speaking);
    harness.get_by_label_contains("speaking");
    assert_eq!(harness.state().studio_for_test().lip_sync, LipSync::Live);
    // The mouth opens with what is heard.
    let mut widest = 0.0f32;
    let start = Instant::now();
    while start.elapsed() < Duration::from_millis(600) {
        harness.step();
        let studio = harness.state().studio_for_test();
        let open = studio.loaded.as_ref().unwrap().puppet.params().get_id(vts_model::param::MOUTH_OPEN).unwrap();
        widest = widest.max(open);
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(widest > 0.3, "the mouth opened to {widest}");
    harness.get_by_label_contains("어서 와!");
    save(&mut harness, "kittest-talk-speaking.png");
    run_until(&mut harness, "the end of the reply", Duration::from_secs(10), |t| {
        t.snapshot.phase == Phase::Listening && !t.live().records().is_empty()
    });
    let record = &harness.state().talk_for_test().unwrap().live().records()[0];
    assert_eq!(record.user, "안녕!");
    assert!(!record.interrupted);
    assert!(record.said.starts_with("[smile] 어서 와!"), "{}", record.said);
    // The bubble keeps the whole reply for a while; the box is empty again.
    harness.step();
    harness.get_by_label_contains("같이 밤하늘을 보자.");
    assert!(harness.state().talk_for_test().unwrap().input.is_empty());
    finish(harness);
}

#[test]
fn escape_stops_her_and_stays_in_companion_mode() {
    let mut harness = harness(talk(vec!["이야기 해 줘".into()]));
    run_until(&mut harness, "her voice", Duration::from_secs(5), |t| t.snapshot.phase == Phase::Speaking);
    harness.key_press(egui::Key::Escape);
    run_until(&mut harness, "the stop", Duration::from_secs(2), |t| !t.live().records().is_empty());
    let record = harness.state().talk_for_test().unwrap().live().records()[0].clone();
    assert!(record.interrupted);
    assert!(harness.state().companion_for_test().active, "Esc stopped her, not companion mode");
    // A second Esc, with nothing to stop, leaves companion mode as before.
    harness.run_steps(2);
    harness.key_press(egui::Key::Escape);
    harness.run_steps(2);
    assert!(!harness.state().companion_for_test().active);
    finish(harness);
}

#[test]
fn the_settings_popover_saves_the_server_but_never_the_key() {
    let mut harness = harness(talk(Vec::new()));
    harness.get_by_label("⚙").click();
    harness.run_steps(2);
    harness.get_by_label("LLM server");
    harness.get_by_label("Runs on");
    harness.get_by_label("Listening");
    harness.get_by_label("push-to-talk");
    save(&mut harness, "kittest-talk-settings.png");
    let dir = std::env::temp_dir().join(format!("vts-studio-talk-{}", std::process::id()));
    let path = dir.join("wizard.json");
    {
        let talk = harness.state_mut().talk_for_test_mut().unwrap();
        talk.config = crate::wizard::config::Config::load_from(path.clone());
        talk.drafts.llm.base_url = "http://127.0.0.1:8081/v1".into();
        talk.drafts.llm.model = "qwen3-vl-8b".into();
        talk.drafts.api_key = "sk-very-secret".into();
        // (Set here: choosing it in the popover would open the microphone.)
        talk.drafts.listen = Some(vts_live::ListenMode::HalfDuplex);
    }
    harness.get_by_label("Save").click();
    harness.run_steps(2);
    let saved = std::fs::read_to_string(&path).unwrap();
    assert!(saved.contains("qwen3-vl-8b") && saved.contains("8081"), "{saved}");
    assert!(saved.contains(r#""listen": "continuous""#), "{saved}");
    assert!(!saved.contains("sk-very-secret"), "the key is never saved");
    // A key goes to no other server than the one it was given for.
    {
        let talk = harness.state_mut().talk_for_test_mut().unwrap();
        talk.drafts.llm.base_url = "https://example.invalid/v1".into();
        talk.apply_llm();
        assert!(talk.message.as_deref().unwrap_or_default().contains("is for 127.0.0.1:8081"), "{:?}", talk.message);
        // And none in the clear beyond the local network.
        talk.api_key_host = None;
        talk.drafts.llm.base_url = "http://203.0.113.7:8000/v1".into();
        talk.apply_llm();
        assert!(talk.message.as_deref().unwrap_or_default().contains("plain http"), "{:?}", talk.message);
    }
    harness.key_press(egui::Key::Escape);
    harness.run_steps(2);
    assert!(harness.query_by_label("LLM server").is_none(), "Esc closed the settings");
    assert!(harness.state().companion_for_test().active);
    std::fs::remove_dir_all(dir).ok();
    finish(harness);
}

/// Ears whose model is missing (no microphone is opened in a test).
fn failed_ears(talk: &Talk) -> vts_live::Ears {
    let settings = vts_live::EarSettings { model: "/nonexistent/whisper".into(), ..vts_live::EarSettings::default() };
    vts_live::Ears::start(talk.live().turns(), settings, None)
}

/// The push-to-talk key pauses her (barge-in) whatever the ears are
/// doing; with nothing said (here the ears cannot hear) she goes on when
/// it is let go. Ears that cannot load say so on the status line.
#[test]
fn the_push_to_talk_key_pauses_her_and_failed_ears_say_so() {
    let mut talk = talk(vec!["이야기 해 줘".into()]);
    assert!(!talk.listening());
    talk.ears = Some(failed_ears(&talk));
    talk.drafts.listen = Some(vts_live::ListenMode::PushToTalk);
    let mut harness = harness(talk);
    harness.get_by_label("🎤");
    run_until(&mut harness, "the ears' failure", Duration::from_secs(5), |t| {
        matches!(t.ear.state, vts_live::EarState::Failed(_))
    });
    run_until(&mut harness, "her voice", Duration::from_secs(5), |t| t.snapshot.phase == Phase::Speaking);
    harness.key_down(egui::Key::F2);
    run_until(&mut harness, "the pause", Duration::from_secs(2), |t| t.live().playout().held());
    assert!(harness.state().talk_for_test().unwrap().held);
    let heard = harness.state().talk_for_test().unwrap().live().heard();
    std::thread::sleep(Duration::from_millis(200));
    harness.step();
    assert!(harness.state().talk_for_test().unwrap().live().heard() <= heard + 480, "paused");
    harness.key_up(egui::Key::F2);
    harness.run_steps(2);
    assert!(!harness.state().talk_for_test().unwrap().held);
    run_until(&mut harness, "the rest of the reply", Duration::from_secs(10), |t| !t.live().records().is_empty());
    assert!(!harness.state().talk_for_test().unwrap().live().records()[0].interrupted, "nothing was said");
    harness.step();
    harness.get_by_label_contains("Speech recognition:");
    harness.get_by_label_contains("mic off");
    finish(harness);
}

/// Leaving companion mode (Esc, with nothing to stop) lets go of the key
/// and mutes the microphone: nothing said in the editor is heard or sent.
/// Coming back listens again.
#[test]
fn leaving_companion_mode_mutes_the_microphone() {
    let mut talk = talk(Vec::new());
    talk.ears = Some(failed_ears(&talk));
    talk.drafts.listen = Some(vts_live::ListenMode::PushToTalk);
    let mut harness = harness(talk);
    harness.key_down(egui::Key::F2);
    run_until(&mut harness, "the key", Duration::from_secs(2), |t| t.held);
    harness.key_press(egui::Key::Escape);
    harness.run_steps(2);
    assert!(!harness.state().companion_for_test().active);
    let talk = harness.state().talk_for_test().unwrap();
    assert!(!talk.held, "the key was let go of");
    assert!(talk.ears.as_ref().unwrap().snapshot().muted, "the microphone is muted");
    let deadline = Instant::now() + Duration::from_secs(2);
    while talk.live().playout().held() {
        assert!(Instant::now() < deadline, "she is left paused");
        std::thread::sleep(Duration::from_millis(5));
    }
    harness.key_up(egui::Key::F2);
    harness.run_steps(2);
    harness.get_by_label("Companion mode").click();
    harness.run_steps(3);
    assert!(harness.state().companion_for_test().active);
    assert!(!harness.state().talk_for_test().unwrap().ears.as_ref().unwrap().snapshot().muted, "listening again");
    finish(harness);
}

/// Esc closes the model list first, then the settings; never companion
/// mode with them open.
#[test]
fn escape_closes_an_open_list_before_the_settings() {
    let mut talk = talk(Vec::new());
    talk.model_list = vec!["qwen3-vl-8b".into(), "gemma3".into()];
    let mut harness = harness(talk);
    harness.get_by_label("⚙").click();
    harness.run_steps(2);
    harness.get_by_role(egui::accesskit::Role::ComboBox).click();
    harness.run_steps(2);
    assert!(egui::Popup::is_any_open(&harness.ctx), "the list is open");
    harness.key_press(egui::Key::Escape);
    harness.run_steps(2);
    assert!(!egui::Popup::is_any_open(&harness.ctx), "Esc closed the list");
    harness.get_by_label("LLM server");
    assert!(harness.state().companion_for_test().active);
    harness.key_press(egui::Key::Escape);
    harness.run_steps(2);
    assert!(harness.query_by_label("LLM server").is_none(), "then the settings");
    assert!(harness.state().companion_for_test().active);
    finish(harness);
}

/// A spoken turn in Japanese switched her language: the settings show it,
/// and choosing Korean switches her back.
#[test]
fn the_settings_show_the_language_she_speaks_now() {
    let mut harness = harness(talk(Vec::new()));
    {
        let talk = harness.state().talk_for_test().unwrap();
        talk.live().user_turn("こんにちは", Some(vts_persona::Language::Japanese), Instant::now());
    }
    run_until(&mut harness, "the reply", Duration::from_secs(10), |t| {
        t.snapshot.language == Some(vts_persona::Language::Japanese) && !t.live().records().is_empty()
    });
    harness.get_by_label("⚙").click();
    harness.run_steps(2);
    harness.get_by_label("한국어").click();
    run_until(&mut harness, "Korean again", Duration::from_secs(2), |t| {
        t.live().snapshot().language == Some(vts_persona::Language::Korean)
    });
    finish(harness);
}

/// Answers at once with one sentence (a fast local LLM, text only).
struct QuickLlm;

impl Llm for QuickLlm {
    fn stream(&self, _request: &ChatRequest, on_delta: &mut dyn FnMut(&str) -> bool) -> Result<(), String> {
        on_delta("응, 좋아.");
        Ok(())
    }
}

/// A conversation without a window: text only, answered at once.
fn quick_talk() -> Talk {
    let playout = Playout::new(24_000, Arc::new(SystemClock::new()));
    let live = Live::start(character().card, ConductorOptions::default(), Some(Arc::new(QuickLlm)), None, playout);
    let mut talk = Talk::with_live(live, character(), Vec::new()).unwrap();
    // A model that is not there: no microphone opens in a test.
    talk.config.stt_model = "/nonexistent/whisper".into();
    talk
}

/// A reply that starts and ends between two frames still ends the
/// bubble's wait (it does not stay up for ever).
#[test]
fn a_reply_between_two_frames_ends_the_bubble() {
    let mut talk = quick_talk();
    talk.update();
    talk.send("안녕");
    let deadline = Instant::now() + Duration::from_secs(3);
    while talk.live().records().is_empty() {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(10));
    }
    talk.update();
    assert_eq!(talk.snapshot.phase, Phase::Listening);
    assert!(talk.ended_at.is_some(), "the reply's end was noted");
    talk.shutdown();
}

struct Broken;

impl super::Speakers for Broken {
    fn failed(&self) -> bool {
        true
    }
}

/// A broken sound device is opened again off the UI thread: a frame never
/// waits for it (it can take seconds), and one that does not open leaves
/// a silent output, tried once.
#[test]
fn a_broken_sound_device_is_opened_again_without_blocking_a_frame() {
    let mut talk = quick_talk();
    let opened = Arc::new(AtomicUsize::new(0));
    talk.open_speakers = {
        let opened = opened.clone();
        Arc::new(move |_| {
            opened.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(800));
            Err("no device".to_owned())
        })
    };
    talk.output = super::Output::Speakers(Box::new(Broken));
    let start = Instant::now();
    talk.update();
    assert!(start.elapsed() < Duration::from_millis(200), "the frame did not wait: {:?}", start.elapsed());
    assert!(matches!(talk.output, super::Output::Reopening { .. }));
    let deadline = Instant::now() + Duration::from_secs(3);
    while !matches!(talk.output, super::Output::Silent(_)) {
        assert!(Instant::now() < deadline);
        talk.update();
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(talk.message.as_deref(), Some("No sound: no device"));
    talk.update();
    assert_eq!(opened.load(Ordering::SeqCst), 1, "tried once, not every frame");
    talk.shutdown();
}

/// A typed key goes to the server it was first used with, also through
/// "List models"; a failed save binds nothing; a list request that died
/// frees its button.
#[test]
fn the_typed_key_stays_with_its_server() {
    let mut talk = quick_talk();
    talk.drafts.llm.base_url = "http://127.0.0.1:9/v1".into();
    talk.drafts.api_key = "sk-session".into();
    talk.list_models();
    assert_eq!(talk.api_key_host.as_deref(), Some("127.0.0.1:9"));
    talk.drafts.llm.base_url = "https://example.invalid/v1".into();
    talk.drafts.llm.model = "m".into();
    talk.apply_llm();
    assert!(talk.message.as_deref().unwrap_or_default().contains("is for 127.0.0.1:9"), "{:?}", talk.message);
    // A save that fails does not move the key to the new server.
    talk.config = crate::wizard::config::Config::load_from("/proc/vts-no-such-dir/wizard.json".into());
    talk.save_settings();
    assert!(talk.message.as_deref().unwrap_or_default().starts_with("Cannot save"), "{:?}", talk.message);
    assert_eq!(talk.api_key_host.as_deref(), Some("127.0.0.1:9"));
    // The key cleared, the binding goes with it.
    talk.drafts.api_key.clear();
    talk.apply_llm();
    assert_eq!(talk.api_key_host, None);
    let (tx, rx) = std::sync::mpsc::channel();
    drop(tx);
    talk.models = Some(rx);
    talk.update();
    assert!(talk.models.is_none(), "List models can be pressed again");
    talk.shutdown();
}

/// Ears that cannot start say why, after what was said before (no sound,
/// no LLM); asked for in the settings, they say it at once. A note on a
/// dropped turn shows when nothing else does.
#[test]
fn the_status_line_keeps_the_first_problem_and_shows_notes() {
    let mut talk = quick_talk();
    talk.message = Some("No sound: no device".into());
    talk.drafts.listen = Some(vts_live::ListenMode::PushToTalk);
    assert!(talk.start_ears(true).is_some_and(|p| p.contains("/nonexistent/whisper")));
    assert_eq!(talk.message.as_deref(), Some("No sound: no device"), "not overwritten at the start");
    talk.apply_listen();
    assert!(talk.message.as_deref().unwrap_or_default().starts_with("Speech recognition"), "{:?}", talk.message);
    // A note shows when nothing else is to be said.
    talk.message = None;
    talk.ears = Some(failed_ears(&talk));
    talk.ear.state = vts_live::EarState::Ready("whisper".into());
    talk.ear.note = Some("too short to be speech".into());
    assert_eq!(talk.status_message(), Some(("Not sent: too short to be speech".to_owned(), false)));
    talk.ear.error = Some("microphone: gone".into());
    assert_eq!(talk.status_message(), Some(("microphone: gone".to_owned(), true)));
    talk.shutdown();
}

/// An empty scripted turn is dropped (it would never be answered), and a
/// file is not "heard" by ears that failed (the screenshot would wait for
/// ever).
#[test]
fn scripted_turns_that_cannot_be_answered_are_skipped() {
    let playout = Playout::new(24_000, Arc::new(SystemClock::new()));
    let live = Live::start(character().card, ConductorOptions::default(), Some(Arc::new(QuickLlm)), None, playout);
    let mut talk = Talk::with_live(live, character(), vec![" ".into(), "안녕".into()]).unwrap();
    assert_eq!(talk.script.len(), 1);
    talk.update();
    assert!(talk.script.is_empty() && talk.sent == 1, "the real turn was sent");
    talk.ears = Some(failed_ears(&talk));
    let deadline = Instant::now() + Duration::from_secs(5);
    while !matches!(talk.ear.state, vts_live::EarState::Failed(_)) {
        assert!(Instant::now() < deadline);
        talk.update();
        std::thread::sleep(Duration::from_millis(10));
    }
    talk.script.push_back(super::Scripted::Hear("/nonexistent/q.wav".into()));
    let deadline = Instant::now() + Duration::from_secs(5);
    while !talk.script.is_empty() {
        assert!(Instant::now() < deadline);
        talk.update();
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(!talk.hearing_file && !talk.screenshot_busy());
    assert!(talk.message.as_deref().unwrap_or_default().starts_with("Cannot hear"), "{:?}", talk.message);
    talk.shutdown();
}

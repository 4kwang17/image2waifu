//! The conversation in the companion window, driven headlessly on wgpu
//! (`egui_kittest`) with a fake LLM and a fake voice: typing a turn, the
//! status line, the subtitle bubble, the mouth moving, Esc stopping her,
//! the push-to-talk key stopping her, the settings popover and settings
//! saved without the key. Renders go to `workspace/out/live/` for a look.

use std::sync::Arc;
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

fn harness(talk: Talk) -> Harness<'static, StudioApp> {
    let mut studio = Studio::new(Some(1));
    studio.idle_on_load = false;
    studio.load(crate::state::tests::small_model(), "small.vts.json").unwrap();
    let startup = Startup { studio, companion: Companion::new(true), screenshot: None, wizard: None, talk: Some(talk) };
    // Korean text and the ⚙ glyph come from the system's fonts (eframe's
    // fallback), which the headless harness has none of: tofu there.
    let gpu = crate::gpu_setup_lock();
    let mut harness = Harness::builder()
        .with_size(egui::vec2(360.0, 540.0))
        .allow_missing_glyphs()
        .wgpu()
        .build_eframe(|cc| StudioApp::new(cc, startup).expect("the app starts"));
    drop(gpu);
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
}

/// The push-to-talk key stops her (barge-in) whatever the ears are doing;
/// ears that cannot load say so on the status line. (A model that is not
/// there: no microphone is opened in a test.)
#[test]
fn the_push_to_talk_key_stops_her_and_failed_ears_say_so() {
    let mut talk = talk(vec!["이야기 해 줘".into()]);
    assert!(!talk.listening());
    let settings = vts_live::EarSettings { model: "/nonexistent/whisper".into(), ..vts_live::EarSettings::default() };
    talk.ears = Some(vts_live::Ears::start(talk.live().turns(), settings, None));
    talk.drafts.listen = Some(vts_live::ListenMode::PushToTalk);
    let mut harness = harness(talk);
    harness.get_by_label("🎤");
    run_until(&mut harness, "her voice", Duration::from_secs(5), |t| t.snapshot.phase == Phase::Speaking);
    harness.key_down(egui::Key::F2);
    run_until(&mut harness, "the stop", Duration::from_secs(2), |t| !t.live().records().is_empty());
    assert!(harness.state().talk_for_test().unwrap().held);
    assert!(harness.state().talk_for_test().unwrap().live().records()[0].interrupted);
    harness.key_up(egui::Key::F2);
    harness.run_steps(2);
    assert!(!harness.state().talk_for_test().unwrap().held);
    run_until(&mut harness, "the ears' failure", Duration::from_secs(5), |t| {
        matches!(t.ear.state, vts_live::EarState::Failed(_))
    });
    harness.step();
    harness.get_by_label_contains("Speech recognition:");
    harness.get_by_label_contains("mic off");
}

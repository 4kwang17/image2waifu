//! The wizard driven headlessly through the whole app (`egui_kittest` on
//! wgpu): creating a project, each step's result recorded and shown, the
//! approvals moving the wizard on, and (with the real layer set present)
//! rigging, the live puppet and the way out to the viewer.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use eframe::egui;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT as _, Queryable as _};
use image::{Rgba, RgbaImage};
use vts_layers::{LayerSet, Role, Side};
use vts_project::{ProjectDir, Stage, Status};
use vts_voice::Checkpoint;

use super::config::Config;
use super::{Step, Wizard};
use crate::app::{Startup, StudioApp};
use crate::companion::Companion;
use crate::state::Studio;

/// A fresh scratch folder for one test.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("vts-studio-wizard-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A fresh folder for a test that writes real-sized data, in the
/// gitignored `workspace/out/app` rather than the small `/tmp`.
fn big_scratch(name: &str) -> PathBuf {
    let dir = workspace().join(format!("out/app/kittest-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../workspace")
}

/// A wizard whose settings live in `dir`, not the user's.
fn wizard(dir: &Path) -> Wizard {
    Wizard::with_config(Config::load_from(dir.join("wizard.json")))
}

fn harness(wizard: Wizard) -> Harness<'static, StudioApp> {
    let startup = Startup {
        studio: Studio::new(Some(1)),
        companion: Companion::new(false),
        screenshot: None,
        wizard: Some(wizard),
    };
    // The wizard shows Korean and Japanese text, which the app draws with
    // the system's fonts (eframe's fallback) and the headless harness has
    // none of: tofu there, not a panic.
    let mut harness = Harness::builder()
        .with_size(egui::vec2(1280.0, 860.0))
        .allow_missing_glyphs()
        .wgpu()
        .build_eframe(|cc| StudioApp::new(cc, startup).expect("the app starts"));
    harness.run_steps(2);
    harness
}

fn the_wizard<'a>(harness: &'a mut Harness<'_, StudioApp>) -> &'a mut Wizard {
    harness.state_mut().wizard_for_test().expect("the wizard is open")
}

/// Runs frames until the wizard's background work is done.
fn settle(harness: &mut Harness<'_, StudioApp>) {
    let start = Instant::now();
    loop {
        harness.step();
        if !the_wizard(harness).busy() {
            harness.run_steps(2);
            if !the_wizard(harness).busy() {
                return;
            }
        }
        assert!(start.elapsed() < Duration::from_secs(300), "the wizard's job did not end");
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn status(harness: &mut Harness<'_, StudioApp>, stage: Stage) -> Status {
    the_wizard(harness).project.as_ref().unwrap().project().status(stage)
}

fn step(harness: &mut Harness<'_, StudioApp>) -> Step {
    the_wizard(harness).project.as_ref().unwrap().step
}

fn error(harness: &mut Harness<'_, StudioApp>) -> Option<String> {
    the_wizard(harness).message.clone().filter(|m| m.error).map(|m| m.text)
}

/// A file dropped on the window, as the native integration hands it on.
#[derive(Debug)]
struct Dropped(PathBuf);

impl egui::DroppedFile for Dropped {
    fn path(&self) -> &Path {
        &self.0
    }

    fn bytes(&self) -> Result<Vec<u8>, String> {
        std::fs::read(&self.0).map_err(|e| e.to_string())
    }
}

fn drop_path(harness: &mut Harness<'_, StudioApp>, path: &Path) {
    harness.input_mut().dropped_files.push(std::sync::Arc::new(Dropped(path.to_owned())));
    harness.step();
}

/// A small layer set with the required roles, saved in `dir`.
fn small_layers(dir: &Path) {
    let mut set = LayerSet::new(40, 30);
    for (role, colour) in [
        (Role::Face, [250, 220, 200, 255]),
        (Role::Eye(Side::Left), [255, 255, 255, 255]),
        (Role::Eye(Side::Right), [255, 255, 255, 255]),
        (Role::Mouth, [200, 40, 40, 255]),
    ] {
        set.insert(role, RgbaImage::from_pixel(40, 30, Rgba(colour))).unwrap();
    }
    set.save_dir(dir).unwrap();
}

#[test]
fn the_start_screen_creates_a_project_and_opens_it_at_the_picture() {
    let dir = scratch("start");
    let mut harness = harness(wizard(&dir));
    let create = harness.get_by_label("Create project");
    assert!(create.accesskit_node().is_disabled(), "no name or folder yet");
    let form = &mut the_wizard(&mut harness).start;
    form.name = "미카".into();
    form.parent = Some(dir.clone());
    harness.run_steps(2);
    harness.get_by_label("Create project").click();
    harness.run_steps(2);
    let root = dir.join("미카");
    assert!(ProjectDir::is_project(&root), "created in a folder named after the character");
    assert_eq!(step(&mut harness), Step::Picture);
    harness.get_by_label("Choose a picture…");
    let recent = Config::load_from(dir.join("wizard.json")).recent;
    assert_eq!(recent, [std::path::absolute(&root).unwrap()], "remembered in the wizard's own settings");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn each_step_records_its_result_and_an_approval_moves_on() {
    let dir = scratch("steps");
    let root = dir.join("mika");
    ProjectDir::create(&root, "mika").unwrap();
    let picture = dir.join("mika.png");
    RgbaImage::from_pixel(64, 48, Rgba([30, 60, 90, 255])).save(&picture).unwrap();
    let layers = dir.join("layer-set");
    small_layers(&layers);

    let mut wizard = wizard(&dir);
    wizard.open(&root).unwrap();
    let mut harness = harness(wizard);
    assert_eq!(step(&mut harness), Step::Picture);
    // A folder is not a picture (its job is let finish, so a slow machine
    // cannot have it report after the picture below).
    drop_path(&mut harness, &layers);
    settle(&mut harness);
    assert!(error(&mut harness).is_some() || status(&mut harness, Stage::Picture) == Status::Pending);
    drop_path(&mut harness, &picture);
    settle(&mut harness);
    assert_eq!(error(&mut harness), None);
    assert_eq!(status(&mut harness, Stage::Picture), Status::Ready);
    harness.get_by_label_contains("64 × 48 px");
    harness.get_by_label("Approve").click();
    harness.run_steps(2);
    assert_eq!(status(&mut harness, Stage::Picture), Status::Approved);
    assert_eq!(step(&mut harness), Step::Layers, "the approval moved the wizard on");

    drop_path(&mut harness, &layers);
    settle(&mut harness);
    assert_eq!(error(&mut harness), None);
    assert_eq!(status(&mut harness, Stage::Layers), Status::Ready);
    let open = the_wizard(&mut harness).project.as_ref().unwrap();
    let view = open.layers.as_ref().expect("the layers are shown");
    let roles: Vec<&str> = view.layers.iter().map(|l| l.role.as_str()).collect();
    assert_eq!(roles, ["face", "mouth", "eye_L", "eye_R"], "back to front");
    assert_eq!(open.project().settings.layers.source.as_deref(), Some(layers.display().to_string().as_str()));
    // Hiding a layer is a view setting, not a change to the project.
    harness.get_by_label("mouth").click();
    harness.run_steps(2);
    let open = the_wizard(&mut harness).project.as_ref().unwrap();
    let hidden: Vec<&str> =
        open.layers.as_ref().unwrap().layers.iter().filter(|l| !l.visible).map(|l| l.role.as_str()).collect();
    assert_eq!(hidden, ["mouth"]);

    // Feedback is kept in the project's history.
    the_wizard(&mut harness).project.as_mut().unwrap().drafts.feedback[1] = "the fringe is cut off".into();
    harness.get_by_label("Feedback").click();
    harness.run_steps(2);
    harness.get_by_label("Save feedback").click();
    harness.run_steps(2);
    let project = ProjectDir::open(&root).unwrap();
    assert_eq!(project.project().pending_feedback(Stage::Layers), ["the fringe is cut off"]);

    // A new picture makes the layers stale.
    harness.get_by_label("Picture").click();
    harness.run_steps(2);
    let other = dir.join("other.png");
    RgbaImage::from_pixel(64, 48, Rgba([90, 60, 30, 255])).save(&other).unwrap();
    drop_path(&mut harness, &other);
    settle(&mut harness);
    assert_eq!(status(&mut harness, Stage::Layers), Status::Stale);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// With the real layer set present (`workspace/silver-layers`,
/// gitignored): the rig step rigs it on a job, the puppet is drawn, and
/// the finish step opens it in the viewer. Writes renders to
/// `workspace/out/app/` for a look.
#[test]
fn the_rig_step_rigs_real_layers_and_hands_the_model_to_the_viewer() {
    let workspace = workspace();
    let layers = workspace.join("silver-layers");
    if !layers.join("face.png").is_file() {
        return eprintln!("skipped: no workspace/silver-layers");
    }
    let dir = big_scratch("rig");
    let root = dir.join("silver");
    let mut project = ProjectDir::create(&root, "silver").unwrap();
    project.set_picture(&layers.join("preview.png")).unwrap();
    project.approve(Stage::Picture).unwrap();
    let imported = vts_project::import_layers(&layers, 1100).unwrap();
    project.set_layers(&imported.set, None, "test").unwrap();
    project.approve(Stage::Layers).unwrap();

    let mut wizard = wizard(&dir);
    wizard.open(&root).unwrap();
    let mut harness = harness(wizard);
    assert_eq!(step(&mut harness), Step::Rig);
    harness.get_by_label_contains("Rig the layers to see the puppet move");
    the_wizard(&mut harness).project.as_mut().unwrap().drafts.rig.texture_scale = 0.5;
    harness.get_by_label("Rig the layers").click();
    settle(&mut harness);
    assert_eq!(error(&mut harness), None);
    assert_eq!(status(&mut harness, Stage::Rig), Status::Ready);
    let open = the_wizard(&mut harness).project.as_ref().unwrap();
    assert_eq!(open.project().settings.rig.texture_scale, 0.5, "the settings it rigged with are kept");
    assert!(open.rig.as_ref().unwrap().fold_poses > 0, "the report is shown");
    let loaded = harness.state().studio_for_test().loaded.as_ref().expect("the model runs");
    assert_eq!(loaded.puppet.rig().model().name, "silver");
    harness.run_steps(30);
    let out = workspace.join("out/app");
    std::fs::create_dir_all(&out).unwrap();
    if let Ok(image) = harness.render() {
        image.save(out.join("kittest-wizard-rig.png")).unwrap();
        // The puppet is drawn in the middle of the central panel.
        let ppp = harness.ctx.pixels_per_point();
        let centre = image.get_pixel(((1280.0 - 380.0) / 2.0 * ppp) as u32, (430.0 * ppp) as u32).0;
        let panel = harness.ctx.global_style().visuals.panel_fill;
        assert_ne!(centre[..3], [panel.r(), panel.g(), panel.b()], "the puppet covers the centre");
    }

    harness.get_by_label("Approve").click();
    harness.run_steps(2);
    assert_eq!(status(&mut harness, Stage::Rig), Status::Approved);
    assert_eq!(step(&mut harness), Step::Persona, "on to the next step not approved");
    harness.get_by_label("Draft the card");

    harness.get_by_label("Finish").click();
    harness.run_steps(3);
    harness.get_by_label("Open in the viewer").click();
    harness.run_steps(3);
    assert!(!harness.state().wizard_shown_for_test(), "the viewer shows");
    let loaded = harness.state().studio_for_test().loaded.as_ref().unwrap();
    assert!(loaded.puppet.idle_enabled(), "handed over with idle motion on");
    harness.get_by_label("Create a character…").click();
    harness.run_steps(2);
    assert!(harness.state().wizard_shown_for_test(), "back in the wizard, on the same project");
    assert_eq!(step(&mut harness), Step::Finish);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The layer split command (a stand-in that copies See-through's real
/// output for the sample character, when it is present outside this
/// repository): run from the layers step, its output found one folder
/// down and mapped, with the mapping's notes shown.
#[cfg(unix)]
#[test]
fn the_layer_split_command_runs_and_its_output_is_mapped() {
    let output = workspace().join("../../see-through/workspace/layerdiff_output/silver");
    if !output.join("eyewhite.png").is_file() {
        return eprintln!("skipped: no See-through output at {}", output.display());
    }
    let dir = big_scratch("split");
    let root = dir.join("silver");
    let mut project = ProjectDir::create(&root, "silver").unwrap();
    project.set_picture(&output.join("src_img.png")).unwrap();
    project.approve(Stage::Picture).unwrap();
    let mut wizard = wizard(&dir);
    wizard.open(&root).unwrap();
    // The command line the user set up, kept in their settings.
    let command = format!("mkdir -p {{out}}/silver && cp '{}'/*.png {{out}}/silver/ && echo copied", output.display());
    wizard.project.as_mut().unwrap().drafts.command = command.clone();
    let mut harness = harness(wizard);
    assert_eq!(step(&mut harness), Step::Layers);
    harness.get_by_label("Run the layer split (external command)").click();
    harness.run_steps(2);
    harness.get_by_label("Run").click();
    settle(&mut harness);
    assert_eq!(error(&mut harness), None);
    assert_eq!(status(&mut harness, Stage::Layers), Status::Ready);
    assert_eq!(Config::load_from(dir.join("wizard.json")).layer_command, command, "the command was saved");
    let open = the_wizard(&mut harness).project.as_ref().unwrap();
    let view = open.layers.as_ref().unwrap();
    assert!(view.notes.mapped && view.missing.is_empty());
    assert_eq!(view.canvas[0], 1100);
    assert!(root.join("seethrough/silver/face.png").is_file(), "the command wrote into the project");
    let note = &open.project().record(Stage::Layers).output.as_ref().unwrap().note;
    assert!(note.ends_with("seethrough/silver"), "{note}");
    harness.run_steps(3);
    if let Ok(image) = harness.render() {
        image.save(workspace().join("out/app/kittest-wizard-split.png")).unwrap();
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A minimal OpenAI-compatible server on a local port: answers
/// `GET /models` with one model and each `POST /chat/completions` with the
/// next of `replies` (as the message's content), keeping connections open.
/// Returns its base URL and the request bodies it saw.
fn mock_llm(replies: Vec<String>) -> (String, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
    use std::io::{BufRead, BufReader, Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let replies = std::sync::Arc::new(std::sync::Mutex::new(std::collections::VecDeque::from(replies)));
    let log = seen.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(stream) = stream else { return };
            let (log, replies) = (log.clone(), replies.clone());
            std::thread::spawn(move || {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut writer = stream;
                loop {
                    let mut request_line = String::new();
                    if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
                        return;
                    }
                    let mut length = 0usize;
                    loop {
                        let mut header = String::new();
                        reader.read_line(&mut header).unwrap();
                        if header.trim().is_empty() {
                            break;
                        }
                        if let Some((name, value)) = header.split_once(':')
                            && name.eq_ignore_ascii_case("content-length")
                        {
                            length = value.trim().parse().unwrap();
                        }
                    }
                    let mut body = vec![0; length];
                    reader.read_exact(&mut body).unwrap();
                    let answer = if request_line.starts_with("GET") {
                        serde_json::json!({"object": "list", "data": [{"id": "mock-vl", "object": "model"}]})
                    } else {
                        log.lock().unwrap().push(String::from_utf8_lossy(&body).into_owned());
                        let content = replies.lock().unwrap().pop_front().unwrap_or_default();
                        serde_json::json!({"choices": [{"message": {"role": "assistant", "content": content},
                            "finish_reason": "stop"}]})
                    }
                    .to_string();
                    let head = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                        answer.len()
                    );
                    if writer.write_all(head.as_bytes()).and_then(|()| writer.write_all(answer.as_bytes())).is_err() {
                        return;
                    }
                }
            });
        }
    });
    (url, seen)
}

/// The sample card as a model writes it (without the fields the caller sets).
fn card_reply() -> serde_json::Value {
    let mut body: serde_json::Value =
        serde_json::from_str(include_str!("../../../vts-persona/tests/data/card_ko.json")).unwrap();
    for header in ["format", "version", "default_language"] {
        body.as_object_mut().unwrap().remove(header);
    }
    body
}

/// A project whose picture is approved, opened at `step`.
fn persona_project(dir: &Path, step: Step) -> (PathBuf, Wizard) {
    let root = dir.join("lumi");
    let mut project = ProjectDir::create(&root, "루미").unwrap();
    let picture = dir.join("lumi.png");
    RgbaImage::from_pixel(64, 48, Rgba([200, 210, 230, 255])).save(&picture).unwrap();
    project.set_picture(&picture).unwrap();
    project.approve(Stage::Picture).unwrap();
    let mut wizard = wizard(dir);
    wizard.open(&root).unwrap();
    wizard.go(step);
    (root, wizard)
}

/// The persona step against a mock LLM server: the models listed, a card
/// drafted from the picture, edited by hand and saved, one field rewritten,
/// the settings saved without the key, the approval moving on to the voice;
/// and a draft that still breaks rules opened in the editor, unsaved.
#[test]
fn the_persona_step_drafts_edits_rewrites_and_approves_the_card() {
    let dir = scratch("persona");
    let new_pitch = serde_json::json!({"value": "a little lower, calm"}).to_string();
    let (url, seen) = mock_llm(vec![card_reply().to_string(), new_pitch]);
    let (root, mut wizard) = persona_project(&dir, Step::Persona);
    let open = wizard.project.as_mut().unwrap();
    open.drafts.llm.base_url = url;
    open.drafts.llm.model = String::new();
    open.drafts.api_key = "sk-test-only".into();
    let mut harness = harness(wizard);
    settle(&mut harness);
    assert_eq!(step(&mut harness), Step::Persona);

    harness.get_by_label("List models").click();
    settle(&mut harness);
    assert_eq!(error(&mut harness), None);
    let open = the_wizard(&mut harness).project.as_ref().unwrap();
    assert_eq!(open.persona.models, ["mock-vl"]);
    assert_eq!(open.drafts.llm.model, "mock-vl", "the first model is picked when none was set");
    harness.get_by_label("Save settings").click();
    harness.run_steps(2);
    let saved = std::fs::read_to_string(dir.join("wizard.json")).unwrap();
    assert!(saved.contains("mock-vl") && !saved.contains("sk-test-only"), "the key is never saved: {saved}");
    assert!(!std::fs::read_to_string(root.join("project.json")).unwrap().contains("sk-test-only"));

    the_wizard(&mut harness).project.as_mut().unwrap().drafts.persona.vibe = "calm and kind".into();
    harness.get_by_label("Draft the card").click();
    settle(&mut harness);
    assert_eq!(error(&mut harness), None);
    assert_eq!(status(&mut harness, Stage::Persona), Status::Ready);
    let request = seen.lock().unwrap()[0].clone();
    assert!(request.contains("image_url") && request.contains("calm and kind"), "the picture and the vibe went");
    let card = vts_persona::Card::load(&root.join("persona.json")).unwrap();
    assert_eq!(card.name.ko, "루미");
    let description = std::fs::read_to_string(root.join("voice-description.txt")).unwrap();
    assert_eq!(description, card.voice.instruction());
    let open = the_wizard(&mut harness).project.as_ref().unwrap();
    let editor = open.persona.editor.as_ref().expect("the card is in the editor");
    assert!(editor.issues.is_empty() && !editor.dirty());

    // Edited by hand: a broken edit cannot be saved, a good one can.
    let editor = the_wizard(&mut harness).project.as_mut().unwrap().persona.editor.as_mut().unwrap();
    editor.value["speech_ko"]["examples"] = serde_json::json!(["하나뿐"]);
    editor.issues = super::work::card_issues(&editor.value);
    harness.run_steps(2);
    assert!(harness.get_by_label("Save edits").accesskit_node().is_disabled(), "it breaks a rule");
    let editor = the_wizard(&mut harness).project.as_mut().unwrap().persona.editor.as_mut().unwrap();
    editor.value["speech_ko"]["examples"] = serde_json::to_value(&card.speech_ko.examples).unwrap();
    editor.value["concept"] = "밤마다 등불을 드는 은발의 등불지기 버튜버".into();
    editor.issues = super::work::card_issues(&editor.value);
    harness.run_steps(2);
    harness.get_by_label("Save edits").click();
    harness.run_steps(2);
    assert_eq!(error(&mut harness), None);
    let edited = vts_persona::Card::load(&root.join("persona.json")).unwrap();
    assert_eq!(edited.concept, "밤마다 등불을 드는 은발의 등불지기 버튜버");
    let history = &ProjectDir::open(&root).unwrap().project().record(Stage::Persona).history.clone();
    assert_eq!(history.last().unwrap().note, "edited in the wizard");

    // One field rewritten from feedback; the rest stays.
    let open = the_wizard(&mut harness).project.as_mut().unwrap();
    open.drafts.persona.rewrite_path = "voice.pitch".into();
    open.drafts.persona.rewrite_feedback = "lower, please".into();
    harness.get_by_label("Rewrite").click();
    settle(&mut harness);
    assert_eq!(error(&mut harness), None);
    let rewritten = vts_persona::Card::load(&root.join("persona.json")).unwrap();
    assert_eq!(rewritten.voice.pitch, "a little lower, calm");
    assert_eq!(rewritten.concept, edited.concept);
    assert!(std::fs::read_to_string(root.join("voice-description.txt")).unwrap().contains("a little lower, calm"));

    harness.get_by_label("Approve").click();
    harness.run_steps(2);
    assert_eq!(status(&mut harness, Stage::Persona), Status::Approved);
    assert_eq!(step(&mut harness), Step::Layers, "on to the first step not approved");
    harness.get_by_label("Voice").click();
    harness.run_steps(2);
    harness.get_by_label("Design the voice");
    let open = the_wizard(&mut harness).project.as_ref().unwrap();
    assert_eq!(open.drafts.voice.sample, rewritten.speech_ko.examples[0], "the sample is the card's first line");
    assert_eq!(open.drafts.voice.say, rewritten.speech_ja.examples[0], "and the try is in the other language");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_draft_that_breaks_rules_opens_unsaved_in_the_editor() {
    let dir = scratch("persona-unfinished");
    let mut broken = card_reply();
    broken["speech_ja"]["examples"] = serde_json::json!(["おはよう！"]);
    let repair = serde_json::json!({"speech_ja": broken["speech_ja"]}).to_string();
    let (url, _) = mock_llm(vec![broken.to_string(), repair.clone(), repair]);
    let (root, mut wizard) = persona_project(&dir, Step::Persona);
    let open = wizard.project.as_mut().unwrap();
    open.drafts.llm.base_url = url;
    open.drafts.llm.model = "mock-vl".into();
    let mut harness = harness(wizard);
    settle(&mut harness);
    harness.get_by_label("Draft the card").click();
    settle(&mut harness);
    assert_eq!(status(&mut harness, Stage::Persona), Status::Pending, "nothing was written");
    assert!(!root.join("persona.json").exists());
    let message = the_wizard(&mut harness).message.clone().unwrap();
    assert!(message.text.contains("still breaks"), "{}", message.text);
    let editor = the_wizard(&mut harness).project.as_ref().unwrap().persona.editor.clone().unwrap();
    assert!(editor.fingerprint.is_none() && editor.dirty());
    assert!(editor.issues.iter().any(|i| i.starts_with("speech_ja.examples")), "{:?}", editor.issues);
    assert!(harness.get_by_label("Save the card").accesskit_node().is_disabled());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// With the Qwen3-TTS 0.6B Base checkpoint and a designed voice present
/// (`workspace/out/integrate/voice/luna.voice.json`, from `vts voice
/// design`): the voice step shows the voice's clip and says a Japanese line
/// in it with the Base model. With `VTS_TEST_VOICE_DESIGN=1` it also
/// designs a voice with the 1.7B VoiceDesign model (a minute or two).
#[test]
fn the_voice_step_plays_the_voice_and_reuses_it() {
    let voices = workspace().join("out/integrate/voice");
    let profile = voices.join("luna.voice.json");
    if !profile.is_file() || Checkpoint::Base0_6B.locate().is_err() {
        return eprintln!("skipped: no designed voice in {} or no 0.6B Base checkpoint", voices.display());
    }
    let dir = big_scratch("voice");
    let (root, _) = persona_project(&dir, Step::Voice);
    let mut project = ProjectDir::open(&root).unwrap();
    let card = vts_persona::Card::from_json(include_str!("../../../vts-persona/tests/data/card_ko.json")).unwrap();
    let output = super::work::persona_output(&card).unwrap();
    project.set_persona(&output, "test").unwrap();
    project.approve(Stage::Persona).unwrap();
    let mut voice = vts_voice::VoiceProfile::load(&profile).unwrap();
    let clip = std::fs::read(voices.join(&voice.reference.as_ref().unwrap().audio)).unwrap();
    voice.reference.as_mut().unwrap().audio = vts_project::VOICE_CLIP.into();
    let output = vts_project::VoiceOutput { profile: voice.to_json().into_bytes(), clip: Some(clip) };
    project.set_voice(&output, "from the CLI").unwrap();

    let mut wizard = wizard(&dir);
    wizard.open(&root).unwrap();
    wizard.go(Step::Voice);
    let mut harness = harness(wizard);
    settle(&mut harness);
    assert_eq!(error(&mut harness), None);
    let open = the_wizard(&mut harness).project.as_ref().unwrap();
    let data = open.voice.data.as_ref().expect("the voice is shown");
    assert!(data.clip.as_ref().is_some_and(|c| c.duration().as_secs_f32() > 1.0));
    assert!(data.prepared.iter().any(|m| m.contains("0.6B")));
    harness.get_by_label("▶ Play");

    let open = the_wizard(&mut harness).project.as_mut().unwrap();
    open.drafts.voice.say = "こんばんは。".into();
    open.drafts.voice.say_language = super::voice::SayLanguage::Japanese;
    harness.get_by_label("Say it").click();
    settle(&mut harness);
    let message = the_wizard(&mut harness).message.clone();
    assert!(message.as_ref().is_none_or(|m| !m.error || m.text.contains("audio output")), "{message:?}");
    let open = the_wizard(&mut harness).project.as_ref().unwrap();
    assert_eq!(open.voice.takes.len(), 1);
    assert!(open.voice.takes[0].clip.duration().as_secs_f32() > 0.3, "it said something");
    assert_eq!(open.project().status(Stage::Voice), Status::Ready, "saying does not change the voice");

    if std::env::var_os("VTS_TEST_VOICE_DESIGN").is_some() && Checkpoint::VoiceDesign1_7B.locate().is_ok() {
        let open = the_wizard(&mut harness).project.as_mut().unwrap();
        open.drafts.voice.sample = "안녕하세요, 루미예요.".into();
        open.drafts.voice.seed = 3;
        harness.get_by_label("Design again").click();
        settle(&mut harness);
        assert_eq!(error(&mut harness), None);
        let open = the_wizard(&mut harness).project.as_ref().unwrap();
        assert_eq!(open.project().status(Stage::Voice), Status::Ready);
        assert_eq!(open.voice.data.as_ref().unwrap().text, "안녕하세요, 루미예요.");
        let saved = vts_voice::VoiceProfile::load(root.join("voice.json")).unwrap();
        assert!(saved.reference.unwrap().frames.len() > 5, "prepared for reuse");
        harness.run_steps(3);
        if let Ok(image) = harness.render() {
            image.save(workspace().join("out/app/kittest-wizard-voice.png")).unwrap();
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

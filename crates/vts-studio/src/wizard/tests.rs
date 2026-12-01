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
    // A folder is not a picture.
    drop_path(&mut harness, &layers);
    harness.run_steps(2);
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
    harness.get_by_label_contains("vts-persona is being built");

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

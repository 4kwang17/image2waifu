//! The desktop entry point: command-line arguments, an optional model loaded
//! before the window opens (so companion mode can fit the window to it), and
//! eframe's native runner.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use anyhow::{Context as _, anyhow, bail};
use clap::Parser;
use eframe::egui_wgpu::{WgpuConfiguration, WgpuSetupCreateNew};
use vts_model::Model;
use vts_render::wgpu;

use crate::app::{Startup, StudioApp, display_name};
use crate::companion::Companion;
use crate::screenshot::{Outcome, Screenshot};
use crate::state::Studio;
use crate::talk::{Talk, TalkOptions};
use crate::wizard::config::Config;
use crate::wizard::{self, Wizard};
use vts_live::Character;
use vts_persona::Emotion;

/// View an image2vtuber model and run it as a desktop companion.
#[derive(Debug, Parser)]
#[command(name = "vts-studio", version)]
pub struct Args {
    /// A model file (.vts.json) to open.
    pub model: Option<PathBuf>,
    /// Start in desktop companion mode: a transparent, borderless,
    /// always-on-top window fitted to the puppet.
    #[arg(long)]
    pub companion: bool,
    /// Render some frames, save a capture of the window to this PNG and exit
    /// (for agents and CI).
    #[arg(long, value_name = "PNG")]
    pub screenshot: Option<PathBuf>,
    /// Frames to render before the screenshot.
    #[arg(long, value_name = "N", default_value_t = 30, requires = "screenshot")]
    pub frames: u32,
    /// Seed for the idle motion (default: random), for repeatable runs.
    #[arg(long, value_name = "N")]
    pub seed: Option<u64>,
    /// Start with idle motion off.
    #[arg(long)]
    pub no_idle: bool,
    /// Switch between the editor and companion mode after N frames of a
    /// screenshot run, to check the switch in a real window.
    #[arg(long, value_name = "N", hide = true, requires = "screenshot")]
    pub toggle_companion_at: Option<u32>,
    /// Start the editor maximized (with `--toggle-companion-at`, to check
    /// that companion mode leaves a maximized window).
    #[arg(long, hide = true, conflicts_with = "companion")]
    pub maximized: bool,
    /// Start in the character creation wizard.
    #[arg(long, conflicts_with_all = ["model", "companion"])]
    pub wizard: bool,
    /// Open this character project in the wizard; with `--companion`,
    /// talk to the character in companion mode.
    #[arg(long, value_name = "DIR", conflicts_with = "model")]
    pub project: Option<PathBuf>,
    /// The wizard step to show: picture, layers, rig, persona, voice or
    /// finish (default: the first one not approved yet).
    #[arg(long, value_name = "STEP", requires = "project", conflicts_with = "companion", value_parser = parse_step)]
    pub step: Option<wizard::Step>,
    /// Say this to the character (repeat for more turns, each after the
    /// last reply): for scripted screenshots.
    #[arg(long, value_name = "TEXT", requires_all = ["project", "companion"])]
    pub say: Vec<String>,
    /// Write the character's voice to this WAV file instead of the
    /// speakers.
    #[arg(long, value_name = "WAV", requires_all = ["project", "companion"])]
    pub audio_out: Option<PathBuf>,
    /// Where the voice runs this session: auto (the GPU when it has room),
    /// cpu or gpu (default: the settings' choice).
    #[arg(long, value_name = "DEVICE", requires_all = ["project", "companion"], value_parser = parse_device)]
    pub voice_device: Option<vts_voice::DeviceChoice>,
    /// How she listens this session: off, ptt (hold F2 or the button),
    /// continuous (deaf while she speaks) or headphones (speaking stops
    /// her) (default: the settings' choice, push-to-talk).
    #[arg(long, value_name = "MODE", requires_all = ["project", "companion"])]
    pub listen: Option<vts_live::Listening>,
    /// Hear this WAV file as a spoken turn (repeat for more, each after the
    /// last reply, before any --say): for scripted screenshots; the
    /// microphone stays closed.
    #[arg(long, value_name = "WAV", requires_all = ["project", "companion"])]
    pub hear: Vec<PathBuf>,
}

fn parse_device(text: &str) -> Result<vts_voice::DeviceChoice, String> {
    text.parse()
}

fn parse_step(text: &str) -> Result<wizard::Step, String> {
    text.parse()
}

pub fn main() -> anyhow::Result<()> {
    // Warnings by default, without two harmless ones every Wayland run prints
    // (an unknown titlebar button setting, a clipboard protocol fallback).
    let filter = "warn,sctk_adwaita=error,arboard=error";
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or(filter)).init();
    let args = Args::parse();

    let mut studio = Studio::new(args.seed);
    studio.idle_on_load = !args.no_idle;
    if let Some(path) = &args.model {
        let model = Model::load(path).with_context(|| format!("cannot open {}", path.display()))?;
        studio.load(model, display_name(path)).with_context(|| format!("cannot run {}", path.display()))?;
    }
    let talk = match (&args.project, args.companion) {
        (Some(dir), true) => Some(open_talk(dir, &args, &mut studio)?),
        _ => None,
    };
    let wizard = if let Some(dir) = args.project.as_ref().filter(|_| talk.is_none()) {
        let mut wizard = Wizard::new();
        wizard.open(dir).with_context(|| format!("cannot open the project {}", dir.display()))?;
        if let Some(step) = args.step {
            wizard.go(step);
        }
        Some(wizard)
    } else {
        args.wizard.then(Wizard::new)
    };
    let mut companion = Companion::new(args.companion);
    companion.chat = talk.is_some();
    let mut viewport = companion.root_viewport(studio.loaded.as_ref().map(|l| l.framing));
    if args.maximized {
        viewport = viewport.with_maximized(true);
    }
    let options = eframe::NativeOptions { viewport, wgpu_options: wgpu_options(), ..Default::default() };

    let outcome = Outcome::default();
    let screenshot = args
        .screenshot
        .clone()
        .map(|path| Screenshot::new(path, args.frames, args.toggle_companion_at, outcome.clone()));
    if let Some(screenshot) = &screenshot {
        screenshot.spawn_watchdog();
    }
    let startup = Startup { studio, companion, screenshot, wizard, talk };
    // eframe flattens the app's error into one line; keep it whole.
    let startup_error: Arc<Mutex<Option<anyhow::Error>>> = Arc::default();
    let slot = Arc::clone(&startup_error);
    let run = eframe::run_native(
        "vts-studio",
        options,
        Box::new(move |cc| match StudioApp::new(cc, startup) {
            Ok(app) => Ok(Box::new(app)),
            Err(error) => {
                let message = format!("{error:#}");
                *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(error);
                Err(message.into())
            }
        }),
    );
    if let Some(error) = startup_error.lock().unwrap_or_else(|e| e.into_inner()).take() {
        return Err(error);
    }
    run.map_err(|e| anyhow!("the window failed: {e}"))?;

    if args.screenshot.is_some() {
        match outcome.lock().unwrap_or_else(|e| e.into_inner()).take() {
            Some(Ok(summary)) => println!("{summary}"),
            Some(Err(error)) => return Err(error.context("screenshot failed")),
            None => bail!("the window closed before the screenshot was taken"),
        }
    }
    Ok(())
}

/// Opens a character project to talk to: its model in the viewer's state
/// (so the companion window fits it before it opens) and the conversation.
fn open_talk(dir: &std::path::Path, args: &Args, studio: &mut Studio) -> anyhow::Result<Talk> {
    let character = Character::open(dir).with_context(|| format!("cannot open the project {}", dir.display()))?;
    for note in &character.notes {
        log::warn!("{}: {note}", dir.display());
    }
    let path = character.model.clone().context("the project has no rigged model yet: rig it in the wizard first")?;
    let model = Model::load(&path).with_context(|| format!("cannot open {}", path.display()))?;
    let loaded = studio.load(model, display_name(&path)).with_context(|| format!("cannot run {}", path.display()))?;
    let expressions =
        loaded.puppet.rig().model().expressions.iter().filter_map(|e| Emotion::from_expression_id(&e.id)).collect();
    let options = TalkOptions {
        audio_out: args.audio_out.clone(),
        script: args.say.clone(),
        voice_device: args.voice_device,
        expressions: Some(expressions),
        listen: args.listen.map(|l| l.0),
        hear: args.hear.clone(),
    };
    Talk::open(character, Config::load(), options)
}

/// eframe's wgpu setup: the device limits vts-render is written against
/// (WebGL2's, with the adapter's texture sizes, rather than egui's default
/// with 8192 px textures), so the viewer checks what the web build needs
/// and opens every model `vts render` can; and on Windows a DX12 swapchain
/// that can be transparent for companion mode (`WGPU_BACKEND` and
/// `WGPU_DX12_PRESENTATION_SYSTEM` still override both choices).
fn wgpu_options() -> WgpuConfiguration {
    let mut setup = WgpuSetupCreateNew::without_display_handle();
    setup.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
        label: Some("vts-studio"),
        required_limits: vts_render::required_limits(&adapter.limits()),
        ..Default::default()
    });
    let instance = &mut setup.instance_descriptor;
    // wgpu's default DX12 swapchain is made from the window handle and only
    // offers an opaque alpha mode, so the companion window would show its
    // cleared background; one made from a DirectComposition visual can be
    // transparent.
    instance.backend_options.dx12.presentation_system = wgpu::Dx12SwapchainKind::DxgiFromVisual.with_env();
    if let Some(backends) = default_backends(cfg!(windows), wgpu::Backends::from_env()) {
        instance.backends = backends;
    }
    WgpuConfiguration { wgpu_setup: setup.into(), ..Default::default() }
}

/// The backends to offer instead of egui-wgpu's default, if any: on
/// Windows DX12 (and GL as a fallback) without Vulkan, which wgpu would
/// otherwise prefer and whose Windows swapchains are opaque, unless
/// `WGPU_BACKEND` (`from_env`) chose.
fn default_backends(windows: bool, from_env: Option<wgpu::Backends>) -> Option<wgpu::Backends> {
    (windows && from_env.is_none()).then_some(wgpu::Backends::DX12 | wgpu::Backends::GL)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_wgpu_setup_asks_for_a_transparent_dx12_swapchain_and_webgl2_limits() {
        let options = wgpu_options();
        let eframe::egui_wgpu::WgpuSetup::CreateNew(setup) = &options.wgpu_setup else {
            panic!("a new wgpu setup");
        };
        if std::env::var_os("WGPU_DX12_PRESENTATION_SYSTEM").is_none() {
            let dx12 = &setup.instance_descriptor.backend_options.dx12;
            assert_eq!(dx12.presentation_system, wgpu::Dx12SwapchainKind::DxgiFromVisual);
        }
        assert_eq!(default_backends(true, None), Some(wgpu::Backends::DX12 | wgpu::Backends::GL));
        assert_eq!(default_backends(true, Some(wgpu::Backends::VULKAN)), None, "WGPU_BACKEND wins");
        assert_eq!(default_backends(false, None), None, "egui-wgpu's default elsewhere");

        // (The lock is held until the adapter is gone too.)
        let _gpu = crate::gpu_setup_lock();
        let adapter = pollster::block_on(async {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
            instance.request_adapter(&wgpu::RequestAdapterOptions::default()).await.ok()
        });
        let Some(adapter) = adapter else {
            return eprintln!("skipped the device check: no graphics adapter");
        };
        let descriptor = (setup.device_descriptor)(&adapter);
        assert_eq!(descriptor.required_limits, vts_render::required_limits(&adapter.limits()));
        assert!(
            descriptor.required_limits.max_texture_dimension_2d >= 8192,
            "at least egui's own 8192: {:?}",
            descriptor.required_limits.max_texture_dimension_2d
        );
    }

    #[test]
    fn parses_the_screenshot_flags() {
        let args = Args::try_parse_from(["vts-studio", "m.vts.json", "--companion", "--screenshot", "o.png"]).unwrap();
        assert_eq!(args.model, Some(PathBuf::from("m.vts.json")));
        assert!(args.companion && !args.no_idle);
        assert_eq!((args.screenshot, args.frames), (Some(PathBuf::from("o.png")), 30));
        let args =
            Args::try_parse_from(["vts-studio", "--screenshot", "o.png", "--frames", "5", "--seed", "9", "--no-idle"])
                .unwrap();
        assert_eq!((args.frames, args.seed, args.no_idle, args.model), (5, Some(9), true, None));
        assert!(Args::try_parse_from(["vts-studio", "--frames", "5"]).is_err(), "--frames needs --screenshot");
        let args =
            Args::try_parse_from(["vts-studio", "--screenshot", "o.png", "--toggle-companion-at", "10"]).unwrap();
        assert_eq!(args.toggle_companion_at, Some(10));
        assert!(Args::try_parse_from(["vts-studio", "--maximized"]).unwrap().maximized);
        assert!(Args::try_parse_from(["vts-studio", "--maximized", "--companion"]).is_err());
    }

    #[test]
    fn parses_the_wizard_flags() {
        let args = Args::try_parse_from(["vts-studio", "--project", "mika", "--step", "rig"]).unwrap();
        assert_eq!((args.project, args.step), (Some(PathBuf::from("mika")), Some(wizard::Step::Rig)));
        assert!(Args::try_parse_from(["vts-studio", "--wizard"]).unwrap().wizard);
        assert!(Args::try_parse_from(["vts-studio", "--step", "rig"]).is_err(), "--step needs --project");
        assert!(Args::try_parse_from(["vts-studio", "--project", "p", "--step", "nope"]).is_err());
        assert!(Args::try_parse_from(["vts-studio", "m.vts.json", "--project", "p"]).is_err());
        assert!(Args::try_parse_from(["vts-studio", "--wizard", "--companion"]).is_err());
    }

    #[test]
    fn parses_the_talk_flags() {
        let args = Args::try_parse_from([
            "vts-studio",
            "--companion",
            "--project",
            "luna",
            "--say",
            "안녕!",
            "--say",
            "뭐 해?",
            "--audio-out",
            "talk.wav",
            "--voice-device",
            "cpu",
            "--listen",
            "continuous",
            "--hear",
            "question.wav",
        ])
        .unwrap();
        assert!(args.companion);
        assert_eq!(args.listen, Some(vts_live::Listening(Some(vts_live::ListenMode::HalfDuplex))));
        assert_eq!(args.hear, [PathBuf::from("question.wav")]);
        let off = Args::try_parse_from(["vts-studio", "--companion", "--project", "p", "--listen", "off"]).unwrap();
        assert_eq!(off.listen, Some(vts_live::Listening(None)));
        assert!(Args::try_parse_from(["vts-studio", "--companion", "--project", "p", "--listen", "loud"]).is_err());
        assert!(Args::try_parse_from(["vts-studio", "--project", "p", "--hear", "q.wav"]).is_err());
        assert_eq!(args.say, ["안녕!", "뭐 해?"]);
        assert_eq!(args.audio_out, Some(PathBuf::from("talk.wav")));
        assert_eq!(args.voice_device, Some(vts_voice::DeviceChoice::Cpu));
        assert!(
            Args::try_parse_from(["vts-studio", "--project", "p", "--say", "hi"]).is_err(),
            "talk needs --companion"
        );
        assert!(Args::try_parse_from(["vts-studio", "--companion", "--project", "p", "--step", "rig"]).is_err());
        assert!(
            Args::try_parse_from(["vts-studio", "--companion", "--project", "p", "--voice-device", "tpu"]).is_err()
        );
    }
}

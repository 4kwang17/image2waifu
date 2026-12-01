//! The desktop entry point: command-line arguments, an optional model loaded
//! before the window opens (so companion mode can fit the window to it), and
//! eframe's native runner.

use std::path::PathBuf;

use anyhow::{Context as _, anyhow, bail};
use clap::Parser;
use vts_model::Model;

use crate::app::{Startup, StudioApp, display_name};
use crate::companion::Companion;
use crate::screenshot::{Outcome, Screenshot};
use crate::state::Studio;

/// View a vtuber-studio model and run it as a desktop companion.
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
    let companion = Companion::new(args.companion);
    let viewport = companion.root_viewport(studio.loaded.as_ref().map(|l| l.framing));
    let options = eframe::NativeOptions { viewport, ..Default::default() };

    let outcome = Outcome::default();
    let screenshot = args
        .screenshot
        .clone()
        .map(|path| Screenshot::new(path, args.frames, args.toggle_companion_at, outcome.clone()));
    let startup = Startup { studio, companion, screenshot };
    eframe::run_native("vts-studio", options, Box::new(|cc| Ok(Box::new(StudioApp::new(cc, startup)?))))
        .map_err(|e| anyhow!("the window failed: {e}"))?;

    if args.screenshot.is_some() {
        match outcome.lock().unwrap_or_else(|e| e.into_inner()).take() {
            Some(Ok(summary)) => println!("{summary}"),
            Some(Err(error)) => return Err(error.context("screenshot failed")),
            None => bail!("the window closed before the screenshot was taken"),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
    }
}

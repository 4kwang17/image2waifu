//! `--screenshot <PNG> [--frames N]`: headless verification for agents and
//! CI. After N frames the app asks for a capture of its window
//! (`ViewportCommand::Screenshot`), writes it as a PNG and closes.
//!
//! The capture is what the app rendered into the window's surface, alpha
//! included, before any compositing: around the puppet in companion mode it
//! is alpha 0, which the compositor shows as see-through where it supports
//! transparent windows.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::Context as _;
use eframe::egui;

/// How long a screenshot run may take before it gives up, e.g. when the
/// compositor never shows the window.
const TIMEOUT: Duration = Duration::from_secs(60);

/// The outcome a screenshot run hands back to `main` after the window
/// closes.
pub type Outcome = Arc<Mutex<Option<anyhow::Result<String>>>>;

/// A pending screenshot.
pub struct Screenshot {
    path: PathBuf,
    frames: u32,
    /// Switch between the editor and companion mode after this many frames
    /// (`--toggle-companion-at`), to check the switch in a real window.
    toggle_at: Option<u32>,
    seen: u32,
    requested: bool,
    sender: Sender<Arc<egui::ColorImage>>,
    receiver: Receiver<Arc<egui::ColorImage>>,
    outcome: Outcome,
}

impl Screenshot {
    /// A screenshot to `path` after `frames` frames (at least 1), switching
    /// modes after `toggle_at` frames if given. Starts a watchdog that ends
    /// the process if the run takes longer than [`TIMEOUT`].
    pub fn new(path: PathBuf, frames: u32, toggle_at: Option<u32>, outcome: Outcome) -> Self {
        let (sender, receiver) = mpsc::channel();
        std::thread::spawn(|| {
            std::thread::sleep(TIMEOUT);
            eprintln!("error: no screenshot after {} s; is the window visible?", TIMEOUT.as_secs());
            std::process::exit(2);
        });
        Self { path, frames: frames.max(1), toggle_at, seen: 0, requested: false, sender, receiver, outcome }
    }

    /// Call at the start of a frame: true on the frame the app should switch
    /// between the editor and companion mode.
    pub fn toggle_now(&self) -> bool {
        self.toggle_at == Some(self.seen)
    }

    /// Call once per frame, after the UI is laid out.
    pub fn on_frame(&mut self, ctx: &egui::Context) {
        ctx.request_repaint();
        self.seen = self.seen.saturating_add(1);
        if !self.requested && self.seen >= self.frames {
            self.requested = true;
            let (inner, monitor, ppp) =
                ctx.input(|i| (i.viewport().inner_rect, i.viewport().monitor_size, i.pixels_per_point()));
            log::info!("capturing after {} frames: inner {inner:?}, monitor {monitor:?}, {ppp} px/pt", self.seen);
            let sender = self.sender.clone();
            let repaint = ctx.clone();
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::ScreenshotCallback::new(move |image| {
                // The app outlives the capture; a closed channel only means
                // it is shutting down.
                let _ = sender.send(image);
                repaint.request_repaint();
            })));
        }
        if let Ok(image) = self.receiver.try_recv() {
            let result = save_png(&self.path, &image);
            *self.outcome.lock().unwrap_or_else(|e| e.into_inner()) = Some(result);
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }
}

/// Writes `image` (premultiplied, as egui captures it) as a straight-alpha
/// PNG and describes it.
fn save_png(path: &Path, image: &egui::ColorImage) -> anyhow::Result<String> {
    let [width, height] = image.size;
    let rgba: Vec<u8> = image.pixels.iter().flat_map(|c| c.to_srgba_unmultiplied()).collect();
    let transparent = image.pixels.iter().filter(|c| c.a() == 0).count();
    let buffer = image::RgbaImage::from_raw(width as u32, height as u32, rgba)
        .context("the screenshot's size does not match its pixels")?;
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
    }
    buffer.save(path).with_context(|| format!("cannot write {}", path.display()))?;
    let share = 100.0 * transparent as f64 / (width * height).max(1) as f64;
    Ok(format!("{}: {width}x{height} px, {share:.1}% fully transparent", path.display()))
}

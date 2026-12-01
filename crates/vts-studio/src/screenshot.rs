//! `--screenshot <PNG> [--frames N]`: headless verification for agents and
//! CI. After N frames the app asks for a capture of its window
//! (`ViewportCommand::Screenshot`), writes it as a PNG and closes.
//!
//! The capture is what the app rendered into the window's surface, alpha
//! included, before any compositing: around the puppet in companion mode it
//! is alpha 0, which the compositor shows as see-through where it supports
//! transparent windows.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Context as _;
use eframe::egui;
use vts_render::wgpu;

/// How long a screenshot run may go without progress before it gives up:
/// without a new frame (a window the compositor never shows), or, once the
/// capture is requested, without the capture. A long `--frames` run keeps
/// going as long as frames keep coming.
const TIMEOUT: Duration = Duration::from_secs(60);

/// How long the app may stay busy (the wizard loading a step's result)
/// with its frames still counting as progress. A load that never ends then
/// stalls the run like a window that never shows.
const BUSY_TIMEOUT: Duration = Duration::from_secs(600);

/// Whether egui-wgpu can capture a framebuffer of `format`: it reads back
/// only these two and on any other logs an error and never answers.
pub fn capturable(format: wgpu::TextureFormat) -> bool {
    matches!(format, wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Bgra8Unorm)
}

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
    watchdog: Arc<Watchdog>,
    /// Since when the app has been busy, frame after frame.
    busy_since: Option<Instant>,
}

/// The run's progress, which the watchdog thread checks.
#[derive(Debug)]
struct Watchdog {
    start: Instant,
    /// Milliseconds from `start` to the last progress.
    last: AtomicU64,
    /// Whether the capture was requested (so only its arrival is progress).
    requested: AtomicBool,
    /// Whether the app was busy for longer than [`BUSY_TIMEOUT`].
    stuck: AtomicBool,
}

impl Watchdog {
    fn new() -> Self {
        Self {
            start: Instant::now(),
            last: AtomicU64::new(0),
            requested: AtomicBool::new(false),
            stuck: AtomicBool::new(false),
        }
    }

    fn now_ms(&self) -> u64 {
        u64::try_from(self.start.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    /// Notes progress at `now_ms`.
    fn beat(&self, now_ms: u64) {
        self.last.store(now_ms, Ordering::Relaxed);
    }

    /// Why the run should give up at `now_ms`, if it has gone [`TIMEOUT`]
    /// without progress.
    fn stalled(&self, now_ms: u64) -> Option<String> {
        let idle = now_ms.saturating_sub(self.last.load(Ordering::Relaxed));
        if u128::from(idle) <= TIMEOUT.as_millis() {
            return None;
        }
        let seconds = TIMEOUT.as_secs();
        Some(if self.requested.load(Ordering::Relaxed) {
            format!("the window capture did not arrive {seconds} s after it was requested")
        } else if self.stuck.load(Ordering::Relaxed) {
            format!("the app's background work did not finish in {} s", BUSY_TIMEOUT.as_secs() + seconds)
        } else {
            format!("no new frame for {seconds} s; is the window visible?")
        })
    }
}

impl Screenshot {
    /// A screenshot to `path` after `frames` frames (at least 1), switching
    /// modes after `toggle_at` frames if given. [`Screenshot::spawn_watchdog`]
    /// guards the run against hanging.
    pub fn new(path: PathBuf, frames: u32, toggle_at: Option<u32>, outcome: Outcome) -> Self {
        let (sender, receiver) = mpsc::channel();
        let watchdog = Arc::new(Watchdog::new());
        Self {
            path,
            frames: frames.max(1),
            toggle_at,
            seen: 0,
            requested: false,
            sender,
            receiver,
            outcome,
            watchdog,
            busy_since: None,
        }
    }

    /// Starts a thread that ends the process (status 2) when the run goes
    /// [`TIMEOUT`] without progress: no new frame before the capture is
    /// requested, no capture after.
    pub fn spawn_watchdog(&self) {
        let watchdog = Arc::clone(&self.watchdog);
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(Duration::from_secs(1));
                if let Some(why) = watchdog.stalled(watchdog.now_ms()) {
                    eprintln!("error: {why}");
                    std::process::exit(2);
                }
            }
        });
    }

    /// Call at the start of a frame: true on the frame the app should switch
    /// between the editor and companion mode.
    pub fn toggle_now(&self) -> bool {
        self.toggle_at == Some(self.seen)
    }

    /// Call once per frame, after the UI is laid out. Frames while the app
    /// is `busy` (background work the picture should show, such as the
    /// wizard loading a step's result) do not count towards the capture,
    /// and are progress only for [`BUSY_TIMEOUT`].
    pub fn on_frame(&mut self, ctx: &egui::Context, busy: bool) {
        ctx.request_repaint();
        let progress = if busy {
            let since = *self.busy_since.get_or_insert_with(Instant::now);
            let within = since.elapsed() <= BUSY_TIMEOUT;
            self.watchdog.stuck.store(!within, Ordering::Relaxed);
            within
        } else {
            self.busy_since = None;
            self.seen = self.seen.saturating_add(1);
            true
        };
        if !self.requested && progress {
            self.watchdog.beat(self.watchdog.now_ms());
        }
        if !self.requested && self.seen >= self.frames {
            self.requested = true;
            self.watchdog.requested.store(true, Ordering::Relaxed);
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
    // PNG whatever the file is named: `save` picks the format from the
    // extension and fails on any other.
    buffer
        .save_with_format(path, image::ImageFormat::Png)
        .with_context(|| format!("cannot write {}", path.display()))?;
    let share = 100.0 * transparent as f64 / (width * height).max(1) as f64;
    Ok(format!("{}: {width}x{height} px, {share:.1}% fully transparent", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_watchdog_waits_for_progress_not_for_the_whole_run() {
        let watchdog = Watchdog::new();
        let limit = TIMEOUT.as_millis() as u64;
        assert_eq!(watchdog.stalled(limit), None);
        assert!(watchdog.stalled(limit + 1).unwrap().contains("no new frame"));
        // Frames keep coming: a run far longer than the timeout goes on.
        for second in 1..=600 {
            watchdog.beat(second * 1000);
            assert_eq!(watchdog.stalled(second * 1000 + 500), None);
        }
        watchdog.requested.store(true, Ordering::Relaxed);
        let why = watchdog.stalled(600_000 + limit + 1).unwrap();
        assert!(why.contains("capture did not arrive"), "{why}");
    }

    #[test]
    fn frames_before_the_request_count_as_progress_and_frames_after_do_not() {
        let ctx = egui::Context::default();
        let path = std::env::temp_dir().join("vts-studio-unused.png");
        let mut shot = Screenshot::new(path, 3, None, Outcome::default());
        let frame = |shot: &mut Screenshot| {
            ctx.run_ui(egui::RawInput::default(), |ui| shot.on_frame(ui.ctx(), false)).textures_delta.clear();
        };
        frame(&mut shot);
        shot.watchdog.last.store(0, Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(5));
        frame(&mut shot);
        assert!(shot.watchdog.last.load(Ordering::Relaxed) > 0, "a frame beats");
        frame(&mut shot);
        assert!(shot.requested && shot.watchdog.requested.load(Ordering::Relaxed));
        let at_request = shot.watchdog.last.load(Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(5));
        frame(&mut shot);
        assert_eq!(shot.watchdog.last.load(Ordering::Relaxed), at_request, "waiting for the capture is not progress");
    }

    /// Background work that never ends (a hung load) stops beating the
    /// watchdog once it has run for [`BUSY_TIMEOUT`].
    #[test]
    fn busy_frames_are_progress_only_for_a_while() {
        let ctx = egui::Context::default();
        let path = std::env::temp_dir().join("vts-studio-unused-busy.png");
        let mut shot = Screenshot::new(path, 3, None, Outcome::default());
        let frame = |shot: &mut Screenshot| {
            ctx.run_ui(egui::RawInput::default(), |ui| shot.on_frame(ui.ctx(), true)).textures_delta.clear();
        };
        frame(&mut shot);
        shot.watchdog.last.store(0, Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(5));
        frame(&mut shot);
        assert!(shot.watchdog.last.load(Ordering::Relaxed) > 0, "a busy frame beats at first");
        assert_eq!(shot.seen, 0, "busy frames do not count");
        // Busy for longer than the limit.
        shot.busy_since = Instant::now().checked_sub(BUSY_TIMEOUT + Duration::from_secs(1));
        shot.watchdog.last.store(0, Ordering::Relaxed);
        frame(&mut shot);
        assert_eq!(shot.watchdog.last.load(Ordering::Relaxed), 0, "no longer progress");
        let limit = TIMEOUT.as_millis() as u64;
        let why = shot.watchdog.stalled(limit + 1).unwrap();
        assert!(why.contains("background work did not finish"), "{why}");
    }

    #[test]
    fn only_rgba8_and_bgra8_unorm_framebuffers_can_be_captured() {
        assert!(capturable(wgpu::TextureFormat::Rgba8Unorm) && capturable(wgpu::TextureFormat::Bgra8Unorm));
        assert!(!capturable(wgpu::TextureFormat::Bgra8UnormSrgb));
        assert!(!capturable(wgpu::TextureFormat::Rgba16Float));
    }

    #[test]
    fn a_screenshot_is_a_png_whatever_its_file_is_called() {
        let path = std::env::temp_dir().join(format!("vts-studio-shot-{}", std::process::id()));
        let image = egui::ColorImage::new([3, 2], vec![egui::Color32::from_rgba_premultiplied(100, 0, 0, 128); 6]);
        let summary = save_png(&path, &image).expect("written without a .png extension");
        assert!(summary.contains("3x2 px"), "{summary}");
        let bytes = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).ok();
        let png = image::load_from_memory_with_format(&bytes, image::ImageFormat::Png).unwrap().into_rgba8();
        assert_eq!(png.get_pixel(0, 0).0, [199, 0, 0, 128], "straight alpha");
    }
}

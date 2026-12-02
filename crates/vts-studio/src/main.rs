//! vts-studio: the vtuber-studio app, one eframe app on the wgpu backend: on
//! the desktop the character creation wizard, the viewer and the desktop
//! companion; in the browser the player. The viewer's design is section 5
//! of `docs/design/rig.md`; the wizard and the web build are
//! `docs/design/app.md`.
//!
//! - `state`: the loaded puppet and how the host drives it; no GPU, no egui.
//! - `panels`: the viewer's side panel.
//! - `render`: vts-render into an offscreen texture, shown through an
//!   `egui_wgpu` paint callback.
//! - `companion`: the transparent, always-on-top companion window.
//! - `wizard` (native): picture → layers → rig → persona → voice, each
//!   step checked by the user, over a `vts-project` folder.
//! - `talk` (native): talking to a character project in companion mode
//!   (vts-live: the reply spoken as it streams, lip-sync, expressions).
//! - `app`: the eframe app tying them together; `native` (command line,
//!   `--screenshot` in `screenshot`) and `web` are the entry points.

mod app;
mod companion;
#[cfg(not(target_arch = "wasm32"))]
mod native;
mod panels;
mod render;
#[cfg(not(target_arch = "wasm32"))]
mod screenshot;
mod state;
#[cfg(not(target_arch = "wasm32"))]
mod talk;
#[cfg(target_arch = "wasm32")]
mod web;
#[cfg(not(target_arch = "wasm32"))]
mod wizard;

#[cfg(not(target_arch = "wasm32"))]
fn main() -> anyhow::Result<()> {
    native::main()
}

#[cfg(target_arch = "wasm32")]
fn main() {
    web::start();
}

/// Tests set wgpu up on several threads at once, and the Vulkan loader can
/// crash when instances are created at the same time (seen in
/// `vkEnumerateInstanceExtensionProperties`), so they take turns.
#[cfg(test)]
pub(crate) fn gpu_setup_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

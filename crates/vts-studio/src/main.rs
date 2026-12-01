//! vts-studio: the vtuber-studio viewer and desktop companion, one eframe app
//! on the wgpu backend for the desktop and the browser. The design is section 5
//! of `docs/design/rig.md`.
//!
//! - `state`: the loaded puppet and how the host drives it; no GPU, no egui.
//! - `panels`: the editor's side panel.
//! - `render`: vts-render into an offscreen texture, shown through an
//!   `egui_wgpu` paint callback.
//! - `companion`: the transparent, always-on-top companion window.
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
#[cfg(target_arch = "wasm32")]
mod web;

#[cfg(not(target_arch = "wasm32"))]
fn main() -> anyhow::Result<()> {
    native::main()
}

#[cfg(target_arch = "wasm32")]
fn main() {
    web::start();
}

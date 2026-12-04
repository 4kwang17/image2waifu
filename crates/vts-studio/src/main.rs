//! vts-studio: the image2waifu app, one eframe app on the wgpu backend: on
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
//! - `poses`: the rig's check poses, cycled by the wizard's rig step and
//!   by the embedded player.
//! - `embed` (web): the player embedded in another page, which drives it
//!   with messages.
//! - `wizard` (native): picture → layers → rig → persona → voice, each
//!   step checked by the user, over a `vts-project` folder.
//! - `talk` (native): talking to a character project in companion mode
//!   (vts-live: the reply spoken as it streams, lip-sync, expressions).
//! - `app`: the eframe app tying them together; `native` (command line,
//!   `--screenshot` in `screenshot`) and `web` are the entry points.

mod app;
mod companion;
// Pure, so its tests run natively; only the web build uses it.
#[cfg(any(target_arch = "wasm32", test))]
mod embed;
#[cfg(not(target_arch = "wasm32"))]
mod native;
mod panels;
mod poses;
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
/// `vkEnumerateInstanceExtensionProperties`), or when one test's device is
/// torn down while another's is made (a segfault in `libvulkan.so` on a
/// test thread), so they take turns: each holds the lock for as long as it
/// has a device ([`with_gpu`]).
#[cfg(test)]
pub(crate) fn gpu_setup_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// A value made with the GPU lock held, which keeps it for as long as the
/// value lives (a test's harness: its renders and its teardown take turns
/// with the other tests' too). It reads as the value.
#[cfg(test)]
pub(crate) struct Gpu<T> {
    // Dropped before the lock is released (fields drop in this order).
    value: T,
    _lock: std::sync::MutexGuard<'static, ()>,
}

#[cfg(test)]
pub(crate) fn with_gpu<T>(make: impl FnOnce() -> T) -> Gpu<T> {
    let lock = gpu_setup_lock();
    Gpu { value: make(), _lock: lock }
}

/// [`with_gpu`] for a value that may not be made (no graphics adapter).
#[cfg(test)]
pub(crate) fn try_with_gpu<T>(make: impl FnOnce() -> Option<T>) -> Option<Gpu<T>> {
    let lock = gpu_setup_lock();
    make().map(|value| Gpu { value, _lock: lock })
}

#[cfg(test)]
impl<T> std::ops::Deref for Gpu<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.value
    }
}

#[cfg(test)]
impl<T> std::ops::DerefMut for Gpu<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.value
    }
}

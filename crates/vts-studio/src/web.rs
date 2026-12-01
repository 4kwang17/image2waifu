//! The browser entry point: eframe's `WebRunner` on the page's canvas
//! (`index.html`, built with trunk), and the browser's ways of getting a
//! model: `?model=<url>` fetched at start, the file picker, and files
//! dropped on the page (read in `app`). The packaging is section 4 of
//! `docs/design/app.md`.

use std::sync::mpsc::Sender;

use eframe::egui;
use eframe::egui_wgpu::{WgpuConfiguration, WgpuSetupCreateNew};
use wasm_bindgen::JsCast as _;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;

use crate::app::{Startup, StudioApp};
use crate::companion::Companion;
use crate::state::Studio;

/// The id of the `<canvas>` element the app runs on.
pub const CANVAS_ID: &str = "vts-studio";

/// The id of the page's status line (`Loading…`), which shows start
/// errors and panics, since the canvas cannot once the app is gone.
const STATUS_ID: &str = "vts-status";

/// A model file the browser read: its name, and its bytes or why it could
/// not be read.
pub type Incoming = (String, Result<Vec<u8>, String>);

pub fn start() {
    // A second init (a hot reload) keeps the first logger.
    let _ = eframe::WebLogger::init(log::LevelFilter::Info);
    // `WebRunner::new` installs eframe's panic hook, which logs the message
    // and the stack with `console.error`; the hook added here then also
    // shows the panic on the page.
    let runner = eframe::WebRunner::new();
    show_panics_on_page();
    wasm_bindgen_futures::spawn_local(async move {
        let Some(canvas) = element(CANVAS_ID).and_then(|e| e.dyn_into::<web_sys::HtmlCanvasElement>().ok()) else {
            log::error!("vts-studio: no <canvas id=\"{CANVAS_ID}\"> on the page");
            return;
        };
        let startup = Startup { studio: Studio::new(None), companion: Companion::new(false), model_url: model_url() };
        let options = eframe::WebOptions { wgpu_options: wgpu_options(), ..Default::default() };
        let started = runner.start(canvas, options, Box::new(|cc| Ok(Box::new(StudioApp::new(cc, startup)?)))).await;
        match started {
            Ok(()) => {
                if let Some(status) = element(STATUS_ID) {
                    status.remove();
                }
            }
            Err(error) => {
                let message = error.as_string().unwrap_or_else(|| format!("{error:?}"));
                log::error!("vts-studio failed to start: {message}");
                set_status(&format!("vts-studio could not start: {message}"));
            }
        }
    });
}

/// The device the renderer is written against (WebGL2's limits with the
/// adapter's texture sizes, as natively): egui-wgpu's default asks WebGL2
/// for 8192 px textures, which a device with a smaller limit refuses.
fn wgpu_options() -> WgpuConfiguration {
    let mut setup = WgpuSetupCreateNew::without_display_handle();
    setup.device_descriptor = std::sync::Arc::new(|adapter| vts_render::wgpu::DeviceDescriptor {
        label: Some("vts-studio"),
        required_limits: vts_render::required_limits(&adapter.limits()),
        ..Default::default()
    });
    WgpuConfiguration { wgpu_setup: setup.into(), ..Default::default() }
}

/// The `model` query parameter: `index.html?model=models/mika.vts.json`.
fn model_url() -> Option<String> {
    let search = web_sys::window()?.location().search().ok()?;
    let url = web_sys::UrlSearchParams::new_with_str(&search).ok()?.get("model")?;
    (!url.trim().is_empty()).then_some(url)
}

/// Fetches `url` (relative to the page) and sends its bytes to the app.
pub fn fetch(url: String, sender: Sender<Incoming>, ctx: egui::Context) {
    wasm_bindgen_futures::spawn_local(async move {
        let bytes = fetch_bytes(&url).await;
        if let Err(error) = &bytes {
            log::warn!("cannot fetch {url}: {error}");
        }
        // The app outlives the fetch; a closed channel only means the page
        // is going away.
        let _ = sender.send((url, bytes));
        ctx.request_repaint();
    });
}

async fn fetch_bytes(url: &str) -> Result<Vec<u8>, String> {
    let window = web_sys::window().ok_or("no browser window")?;
    let response = JsFuture::from(window.fetch_with_str(url)).await.map_err(js_error)?;
    let response: web_sys::Response = response.dyn_into().map_err(|_| "the fetch gave no response".to_owned())?;
    if !response.ok() {
        return Err(format!("the server answered {} {}", response.status(), response.status_text()));
    }
    let buffer = JsFuture::from(response.array_buffer().map_err(js_error)?).await.map_err(js_error)?;
    Ok(js_sys::Uint8Array::new(&buffer).to_vec())
}

/// Opens the browser's file picker for a model and sends the chosen file's
/// bytes to the app. Browsers allow this only shortly after a user gesture;
/// the button click that calls it is one.
pub fn pick_file(sender: Sender<Incoming>, ctx: egui::Context) {
    let Some(input) = web_sys::window()
        .and_then(|w| w.document())
        .and_then(|d| d.create_element("input").ok())
        .and_then(|e| e.dyn_into::<web_sys::HtmlInputElement>().ok())
    else {
        log::warn!("cannot open the file picker");
        return;
    };
    input.set_type("file");
    input.set_accept(".json,application/json");
    let picked = input.clone();
    // Called once, when a file is chosen (never when the picker is
    // cancelled, which leaves this small closure behind).
    let on_change = Closure::once_into_js(move || {
        let Some(file) = picked.files().and_then(|files| files.get(0)) else {
            return;
        };
        let name = file.name();
        wasm_bindgen_futures::spawn_local(async move {
            let bytes = JsFuture::from(file.array_buffer()).await.map(|b| js_sys::Uint8Array::new(&b).to_vec());
            let _ = sender.send((name, bytes.map_err(js_error)));
            ctx.request_repaint();
        });
    });
    input.set_onchange(Some(on_change.unchecked_ref()));
    input.click();
}

/// Shows any later panic on the page as well, after the hooks before it
/// (eframe's) have logged it.
fn show_panics_on_page() {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        previous(info);
        set_status(&format!("vts-studio stopped on a bug: {info}. The browser console has the details."));
    }));
}

/// Puts `text` in the page's status line, adding the line back if the app
/// had removed it after starting.
fn set_status(text: &str) {
    let Some(document) = web_sys::window().and_then(|w| w.document()) else {
        return;
    };
    let status = document.get_element_by_id(STATUS_ID).or_else(|| {
        let status = document.create_element("div").ok()?;
        status.set_id(STATUS_ID);
        document.body()?.append_child(&status).ok()?;
        Some(status)
    });
    if let Some(status) = status {
        status.set_text_content(Some(text));
        let _ = status.set_attribute("class", "error");
    }
}

/// Sets the page's title (the browser tab's name).
pub fn set_title(title: &str) {
    if let Some(document) = web_sys::window().and_then(|w| w.document()) {
        document.set_title(title);
    }
}

fn element(id: &str) -> Option<web_sys::Element> {
    web_sys::window()?.document()?.get_element_by_id(id)
}

fn js_error(value: JsValue) -> String {
    value.as_string().unwrap_or_else(|| format!("{value:?}"))
}

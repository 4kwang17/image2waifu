//! The browser entry point: eframe's `WebRunner` on the page's canvas
//! (`index.html`, built with trunk), and the browser's ways of getting a
//! model: `?model=<url>` fetched at start, the file picker, and files
//! dropped on the page. Each load is numbered as it starts and only the
//! last one started is opened, so a slow fetch cannot replace a model the
//! user opened since; a model larger than [`MAX_MODEL_BYTES`] is refused
//! before it is read into the player's memory, and a fetch gives up after
//! [`FETCH_TIMEOUT_MS`]. With `?embed=1` the page shows only the puppet,
//! for another page of the same origin to embed in an `<iframe>` and drive
//! with messages (`embed`). The packaging is section 4 of
//! `docs/design/app.md`.

use std::cell::Cell;
use std::rc::Rc;
use std::sync::mpsc::{Receiver, Sender};

use eframe::egui;
use eframe::egui_wgpu::{WgpuConfiguration, WgpuSetupCreateNew};
use wasm_bindgen::JsCast as _;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;

use crate::app::{Startup, StudioApp};
use crate::companion::Companion;
use crate::embed::{self, Embed, Message};
use crate::state::Studio;

/// The id of the `<canvas>` element the app runs on.
pub const CANVAS_ID: &str = "vts-studio";

/// The id of the page's status line (`Loading…`), which shows start
/// errors and panics, since the canvas cannot once the app is gone.
const STATUS_ID: &str = "vts-status";

/// The largest model file the player reads: a model is a few MB (its atlas
/// pages inside), and the player's memory (wasm32) is a few GB at most.
pub const MAX_MODEL_BYTES: u64 = 256 << 20;

/// How long a `?model=` fetch may take, answer and body.
const FETCH_TIMEOUT_MS: i32 = 120_000;

/// What the browser tells the app about a model it reads.
pub enum Incoming {
    /// A load started (a file chosen in the picker): its number and name.
    Started { load: u64, name: String },
    /// A load ended: its bytes, or why it could not be read.
    Done { load: u64, name: String, bytes: Result<Vec<u8>, String> },
}

/// Numbers model loads in the order they start (shared with the file
/// picker, whose file is chosen after the button's frame).
#[derive(Clone, Default)]
pub struct Loads(Rc<Cell<u64>>);

impl Loads {
    /// The number of a load starting now.
    pub fn start(&self) -> u64 {
        let load = self.0.get() + 1;
        self.0.set(load);
        load
    }

    /// The number of the last load started: the one to open.
    pub fn latest(&self) -> u64 {
        self.0.get()
    }
}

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
            let message = format!("vts-studio could not start: the page has no <canvas id=\"{CANVAS_ID}\">");
            log::error!("{message}");
            set_status(&message);
            return;
        };
        let embed = embed_options();
        let mut studio = Studio::new(None);
        if let Some(options) = &embed {
            // The gaze follows the pointer over the puppet, as the side
            // panel's "follow mouse" does; the page has no other way to ask.
            studio.follow_mouse = true;
            if let Some([r, g, b]) = options.bg {
                set_background(&format!("#{r:02x}{g:02x}{b:02x}"));
            }
        }
        let startup = Startup { studio, companion: Companion::new(false), model_url: query("model"), embed };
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

/// A query parameter of the page, unless empty: `model` in
/// `index.html?model=models/mika.vts.json`.
fn query(name: &str) -> Option<String> {
    let search = web_sys::window()?.location().search().ok()?;
    let value = web_sys::UrlSearchParams::new_with_str(&search).ok()?.get(name)?;
    (!value.trim().is_empty()).then_some(value)
}

/// How the page that embeds the player asked for it (`?embed=1`).
pub struct EmbedOptions {
    /// The background, `bg=RRGGBB`; the panel colour without it.
    pub bg: Option<[u8; 3]>,
}

/// Embed mode's options, when the page's query has `embed=1`.
fn embed_options() -> Option<EmbedOptions> {
    if query("embed").as_deref() != Some("1") {
        return None;
    }
    let bg = query("bg").and_then(|text| {
        let colour = embed::parse_colour(&text);
        if colour.is_none() {
            log::warn!("ignoring bg={text}: it is not six hex digits (RRGGBB)");
        }
        colour
    });
    Some(EmbedOptions { bg })
}

/// Embed mode in the app: the page's hold on the puppet and its messages.
pub struct Embedded {
    pub driver: Embed,
    /// The clear colour, `bg=`; `None` keeps the panel colour.
    pub bg: Option<egui::Color32>,
    messages: Receiver<Message>,
    /// Removes the page's message listener when the app goes.
    _listener: Option<Listener>,
}

impl Embedded {
    /// Starts listening for the embedding page's messages, which wake
    /// `ctx` up.
    pub fn new(options: EmbedOptions, ctx: &egui::Context) -> Self {
        let (sender, messages) = std::sync::mpsc::channel();
        Self {
            driver: Embed::default(),
            bg: options.bg.map(|[r, g, b]| egui::Color32::from_rgb(r, g, b)),
            messages,
            _listener: listen(sender, ctx.clone()),
        }
    }

    /// The next message the page sent, in order.
    pub fn next(&self) -> Option<Message> {
        self.messages.try_recv().ok()
    }
}

/// The `message` listener on the player's window; removed when dropped,
/// since a dropped closure still listening would throw on the next
/// message.
struct Listener {
    window: web_sys::Window,
    closure: Closure<dyn FnMut(web_sys::MessageEvent)>,
}

impl Drop for Listener {
    fn drop(&mut self) {
        let _ = self.window.remove_event_listener_with_callback("message", self.closure.as_ref().unchecked_ref());
    }
}

/// Listens for messages from the page that embeds the player and sends
/// ours on to the app. Only a message from the parent window
/// (`event.source === window.parent`) of this page's origin is read, as
/// JSON text (`JSON.stringify`); others are ignored without a word, and
/// malformed ones are logged at debug level.
fn listen(sender: Sender<Message>, ctx: egui::Context) -> Option<Listener> {
    let window = web_sys::window()?;
    let closure = Closure::<dyn FnMut(web_sys::MessageEvent)>::new(move |event: web_sys::MessageEvent| {
        let Some(window) = web_sys::window() else {
            return;
        };
        let same_origin = window.location().origin().is_ok_and(|origin| event.origin() == origin);
        let parent = window.parent().ok().flatten();
        let from_parent = match (event.source(), parent) {
            (Some(source), Some(parent)) => js_sys::Object::is(&source, &parent),
            _ => false,
        };
        if !(same_origin && from_parent) {
            return;
        }
        // `undefined` and functions stringify to `undefined`; cycles and
        // BigInts throw.
        let text = js_sys::JSON::stringify(&event.data()).ok().and_then(|text| text.as_string());
        match text.as_deref().map(embed::parse) {
            Some(Ok(message)) => {
                // The app outlives its listener; a closed channel only
                // means the page is going away.
                let _ = sender.send(message);
                ctx.request_repaint();
            }
            Some(Err(error)) => log::debug!("ignoring a message: {error}"),
            None => log::debug!("ignoring a message that is not JSON"),
        }
    });
    match window.add_event_listener_with_callback("message", closure.as_ref().unchecked_ref()) {
        Ok(()) => Some(Listener { window, closure }),
        Err(error) => {
            log::warn!("cannot listen for the embedding page's messages: {}", js_error(error));
            None
        }
    }
}

/// Posts `message` to the page that embeds the player, if it is of this
/// page's origin (`postMessage` drops it otherwise); nothing when the
/// player is not in a frame.
pub fn post_to_parent(message: &serde_json::Value) {
    let Some(window) = web_sys::window() else {
        return;
    };
    let Some(parent) = window.parent().ok().flatten().filter(|parent| !js_sys::Object::is(parent, &window)) else {
        return;
    };
    let Ok(origin) = window.location().origin() else {
        return;
    };
    let posted = js_sys::JSON::parse(&message.to_string()).and_then(|value| parent.post_message(&value, &origin));
    if let Err(error) = posted {
        log::warn!("cannot post {message} to the embedding page: {}", js_error(error));
    }
}

/// Sets the page's background (behind the canvas, before the first frame).
fn set_background(css: &str) {
    if let Some(body) = web_sys::window().and_then(|w| w.document()).and_then(|d| d.body()) {
        let _ = body.set_attribute("style", &format!("background: {css}"));
    }
}

/// Fetches `url` (relative to the page) as load `load` and sends its bytes
/// to the app.
pub fn fetch(url: String, load: u64, sender: Sender<Incoming>, ctx: egui::Context) {
    wasm_bindgen_futures::spawn_local(async move {
        let bytes = fetch_bytes(&url).await;
        if let Err(error) = &bytes {
            log::warn!("cannot fetch {url}: {error}");
        }
        // The app outlives the fetch; a closed channel only means the page
        // is going away.
        let _ = sender.send(Incoming::Done { load, name: url, bytes });
        ctx.request_repaint();
    });
}

/// Fetches `url`, refusing a body larger than [`MAX_MODEL_BYTES`] (by its
/// `Content-Length` before reading it, else by its size before copying it
/// into the player's memory) and giving up after [`FETCH_TIMEOUT_MS`].
async fn fetch_bytes(url: &str) -> Result<Vec<u8>, String> {
    let window = web_sys::window().ok_or("no browser window")?;
    let controller = web_sys::AbortController::new().map_err(js_error)?;
    let init = web_sys::RequestInit::new();
    init.set_signal(Some(&controller.signal()));
    let timed_out = Rc::new(Cell::new(false));
    let abort = Closure::once_into_js({
        let (controller, timed_out) = (controller.clone(), timed_out.clone());
        move || {
            timed_out.set(true);
            controller.abort();
        }
    });
    let timer = window
        .set_timeout_with_callback_and_timeout_and_arguments_0(abort.unchecked_ref(), FETCH_TIMEOUT_MS)
        .map_err(js_error)?;
    let result = async {
        let response = JsFuture::from(window.fetch_with_str_and_init(url, &init)).await.map_err(js_error)?;
        let response: web_sys::Response = response.dyn_into().map_err(|_| "the fetch gave no response".to_owned())?;
        if !response.ok() {
            return Err(format!("the server answered {} {}", response.status(), response.status_text()));
        }
        let length = response.headers().get("content-length").ok().flatten().and_then(|l| l.trim().parse::<u64>().ok());
        if let Some(length) = length {
            check_size(length)?;
        }
        let buffer = JsFuture::from(response.array_buffer().map_err(js_error)?).await.map_err(js_error)?;
        let buffer: js_sys::ArrayBuffer = buffer.dyn_into().map_err(|_| "the fetch gave no bytes".to_owned())?;
        check_size(buffer.byte_length() as u64)?;
        Ok(js_sys::Uint8Array::new(&buffer).to_vec())
    }
    .await;
    window.clear_timeout_with_handle(timer);
    if timed_out.get() {
        controller.abort();
        return Err(format!("no answer in {} s", FETCH_TIMEOUT_MS / 1000));
    }
    result
}

/// Refuses a model of `bytes` larger than [`MAX_MODEL_BYTES`].
fn check_size(bytes: u64) -> Result<(), String> {
    if bytes > MAX_MODEL_BYTES {
        return Err(format!(
            "it is {:.0} MB, more than the player reads ({} MB)",
            bytes as f64 / 1e6,
            MAX_MODEL_BYTES >> 20
        ));
    }
    Ok(())
}

/// Reads a file dropped on the page as load `load` and sends its bytes to
/// the app, refusing one larger than [`MAX_MODEL_BYTES`] unread.
pub fn read_dropped(file: egui::DroppedFileHandle, load: u64, sender: Sender<Incoming>, ctx: egui::Context) {
    let name = file.path().display().to_string();
    wasm_bindgen_futures::spawn_local(async move {
        let size = file.web_file().map(|f| f.size() as u64);
        let bytes = match size.map(check_size) {
            Some(Err(error)) => Err(error),
            _ => file.bytes_async().await,
        };
        let _ = sender.send(Incoming::Done { load, name, bytes });
        ctx.request_repaint();
    });
}

/// Opens the browser's file picker for a model and sends the chosen file's
/// bytes to the app (a load numbered when the file is chosen). Browsers
/// allow this only shortly after a user gesture; the button click that
/// calls it is one.
pub fn pick_file(loads: Loads, sender: Sender<Incoming>, ctx: egui::Context) {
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
    // Called once: when a file is chosen, or when the picker is cancelled
    // (its `cancel` event), which frees it either way. It takes itself off
    // both events first, so a second event finds nothing to call.
    let on_change = Closure::once_into_js(move || {
        picked.set_onchange(None);
        picked.set_oncancel(None);
        let Some(file) = picked.files().and_then(|files| files.get(0)) else {
            return;
        };
        let name = file.name();
        let load = loads.start();
        let _ = sender.send(Incoming::Started { load, name: name.clone() });
        wasm_bindgen_futures::spawn_local(async move {
            let bytes = match check_size(file.size() as u64) {
                Ok(()) => JsFuture::from(file.array_buffer())
                    .await
                    .map(|b| js_sys::Uint8Array::new(&b).to_vec())
                    .map_err(js_error),
                Err(error) => Err(error),
            };
            let _ = sender.send(Incoming::Done { load, name, bytes });
            ctx.request_repaint();
        });
    });
    input.set_onchange(Some(on_change.unchecked_ref()));
    input.set_oncancel(Some(on_change.unchecked_ref()));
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

/// A JavaScript error's message (a thrown `Error` or `DOMException`, or a
/// string).
fn js_error(value: JsValue) -> String {
    if let Some(error) = value.dyn_ref::<js_sys::Error>() {
        return String::from(error.message());
    }
    value.as_string().unwrap_or_else(|| format!("{value:?}"))
}

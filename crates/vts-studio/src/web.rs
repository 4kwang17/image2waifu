//! The browser entry point: eframe's `WebRunner` on a canvas. Packaging (an
//! `index.html` with the canvas, a trunk build) comes with the web build;
//! until then this only has to compile for `wasm32-unknown-unknown`.

use eframe::wasm_bindgen::JsCast as _;
use eframe::web_sys;

use crate::app::{Startup, StudioApp};
use crate::companion::Companion;
use crate::state::Studio;

/// The id of the `<canvas>` element the app runs on.
pub const CANVAS_ID: &str = "vts-studio";

pub fn start() {
    // A second init (a hot reload) keeps the first logger.
    let _ = eframe::WebLogger::init(log::LevelFilter::Info);
    wasm_bindgen_futures::spawn_local(async {
        let Some(canvas) = canvas() else {
            log::error!("vts-studio: no <canvas id=\"{CANVAS_ID}\"> on the page");
            return;
        };
        let startup = Startup { studio: Studio::new(None), companion: Companion::new(false) };
        let started = eframe::WebRunner::new()
            .start(canvas, eframe::WebOptions::default(), Box::new(|cc| Ok(Box::new(StudioApp::new(cc, startup)?))))
            .await;
        if let Err(error) = started {
            log::error!("vts-studio failed to start: {error:?}");
        }
    });
}

fn canvas() -> Option<web_sys::HtmlCanvasElement> {
    web_sys::window()?.document()?.get_element_by_id(CANVAS_ID)?.dyn_into().ok()
}

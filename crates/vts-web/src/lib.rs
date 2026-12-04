//! image2waifu in the browser: a local server whose pages walk through
//! creating a character from one picture (picture → layers → rig →
//! persona → voice, each result checked before the next is made) and
//! talking to it. The design is in `docs/design/web.md`.

use std::path::Path;
use std::sync::Arc;

use anyhow::Context as _;

pub mod app;
pub mod card_form;
pub mod detect;
pub mod guard;
pub mod html;
pub mod http;
pub mod jobs;
pub mod library;
pub mod local;
pub mod pages;
pub mod process;
pub mod routes;
pub mod settings;
pub mod stages;
pub mod talk;

pub use crate::app::App;
pub use crate::settings::Settings;

/// The port the app listens on unless told otherwise.
pub const DEFAULT_PORT: u16 = 3939;

/// The app, listening.
pub struct Web {
    server: http::Server,
    app: Arc<App>,
    port: u16,
}

impl Web {
    /// Listens on `port` of this machine only (0: any free port). The
    /// player's files are looked for in `player`, or the usual places.
    pub fn bind(port: u16, settings: Settings, player: Option<&Path>) -> anyhow::Result<Self> {
        let server = http::Server::bind(port)
            .with_context(|| format!("cannot listen on port {port} (is the app already running? try --port)"))?;
        let port = server.address().context("cannot read the server's address")?.port();
        Ok(Self { server, app: Arc::new(App::new(port, settings, player)), port })
    }

    /// The address to open in a browser.
    pub fn url(&self) -> String {
        format!("http://127.0.0.1:{}/", self.port)
    }

    pub fn app(&self) -> &Arc<App> {
        &self.app
    }

    /// Something that stops [`run`](Self::run) from another thread.
    pub fn stopper(&self) -> std::io::Result<http::Stopper> {
        self.server.stopper()
    }

    /// Serves until stopped.
    pub fn run(self) {
        self.server.run(routes::handler(self.app));
    }
}

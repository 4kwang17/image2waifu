//! The eframe app: loading models, the per-frame loop (update with
//! `stable_dt`, render, repaint policy), the switch between the editor and
//! companion mode, (natively) the creation wizard, and (on the web) embed
//! mode, which shows only the puppet for the page that embeds the player.

use anyhow::Context as _;
use eframe::egui;
use eframe::egui_wgpu::RenderState;
use vts_model::Model;
use vts_render::View;

use crate::companion::{self, Action, Companion};
#[cfg(target_arch = "wasm32")]
use crate::embed;
use crate::panels;
use crate::render;
#[cfg(not(target_arch = "wasm32"))]
use crate::screenshot::Screenshot;
use crate::state::{Loaded, Studio, gaze_from_pointer};
#[cfg(not(target_arch = "wasm32"))]
use crate::talk::Talk;
#[cfg(not(target_arch = "wasm32"))]
use crate::wizard::{self, Wizard};

/// What the app starts with.
pub struct Startup {
    /// The state, possibly with a model already loaded (from the command
    /// line, so a companion window can be fitted to it before it opens).
    pub studio: Studio,
    pub companion: Companion,
    #[cfg(not(target_arch = "wasm32"))]
    pub screenshot: Option<Screenshot>,
    /// The wizard, when the app starts in it (`--wizard`, `--project`).
    #[cfg(not(target_arch = "wasm32"))]
    pub wizard: Option<Wizard>,
    /// A conversation with a character project in companion mode
    /// (`--companion --project`).
    #[cfg(not(target_arch = "wasm32"))]
    pub talk: Option<Talk>,
    /// A model to fetch at start (`?model=<url>`).
    #[cfg(target_arch = "wasm32")]
    pub model_url: Option<String>,
    /// Embed mode (`?embed=1`).
    #[cfg(target_arch = "wasm32")]
    pub embed: Option<crate::web::EmbedOptions>,
}

pub struct StudioApp {
    studio: Studio,
    companion: Companion,
    /// The last load error, shown in the side panel, or over the top of the
    /// companion window until clicked.
    error: Option<String>,
    /// The generation of the model the title and companion window were last
    /// set for, so a model the wizard loads updates them too.
    shown_generation: Option<u64>,
    #[cfg(not(target_arch = "wasm32"))]
    screenshot: Option<Screenshot>,
    /// The creation wizard, once opened; it keeps its project while the
    /// viewer shows.
    #[cfg(not(target_arch = "wasm32"))]
    wizard: Option<Wizard>,
    /// Whether the wizard, not the viewer, fills the window.
    #[cfg(not(target_arch = "wasm32"))]
    wizard_shown: bool,
    /// The conversation, shown in companion mode.
    #[cfg(not(target_arch = "wasm32"))]
    talk: Option<Talk>,
    /// Model files the browser reads asynchronously (dropped, picked or
    /// fetched) arrive here.
    #[cfg(target_arch = "wasm32")]
    incoming: (std::sync::mpsc::Sender<crate::web::Incoming>, std::sync::mpsc::Receiver<crate::web::Incoming>),
    /// The browser's loads, numbered as they start: only the last one
    /// started is opened.
    #[cfg(target_arch = "wasm32")]
    loads: crate::web::Loads,
    /// What the browser is reading or fetching (the last load started), for
    /// the side panel.
    #[cfg(target_arch = "wasm32")]
    loading: Option<String>,
    /// Embed mode: only the puppet, driven by the page that embeds the
    /// player.
    #[cfg(target_arch = "wasm32")]
    embedded: Option<crate::web::Embedded>,
}

impl StudioApp {
    /// The app on eframe's wgpu renderer, with the startup model (if any)
    /// uploaded.
    ///
    /// # Errors
    ///
    /// No wgpu renderer; a startup model that cannot be drawn (a corrupt
    /// page, a page beyond the device's texture limit, a GPU error), so a
    /// model given on the command line fails the run as a model that does
    /// not parse does; and a `--screenshot` run on a framebuffer egui-wgpu
    /// cannot capture.
    #[cfg_attr(target_arch = "wasm32", expect(unused_mut, reason = "the talk is native"))]
    pub fn new(cc: &eframe::CreationContext<'_>, mut startup: Startup) -> anyhow::Result<Self> {
        let render_state =
            cc.wgpu_render_state.as_ref().context("vts-studio needs eframe's wgpu renderer, which did not start")?;
        #[cfg(not(target_arch = "wasm32"))]
        if startup.screenshot.is_some() && !crate::screenshot::capturable(render_state.target_format) {
            anyhow::bail!(
                "--screenshot cannot capture this window: its framebuffer is {:?}, and egui-wgpu captures only \
                 Rgba8Unorm and Bgra8Unorm ones",
                render_state.target_format
            );
        }
        render::install(render_state);
        #[cfg(not(target_arch = "wasm32"))]
        let wizard_shown = startup.wizard.is_some();
        #[cfg(not(target_arch = "wasm32"))]
        let mut companion = startup.companion;
        #[cfg(target_arch = "wasm32")]
        let companion = startup.companion;
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(talk) = &mut startup.talk {
            talk.set_repaint(&cc.egui_ctx);
            companion.chat = true;
        }
        let mut app = Self {
            studio: startup.studio,
            companion,
            error: None,
            shown_generation: None,
            #[cfg(not(target_arch = "wasm32"))]
            screenshot: startup.screenshot,
            #[cfg(not(target_arch = "wasm32"))]
            wizard: startup.wizard,
            #[cfg(not(target_arch = "wasm32"))]
            wizard_shown,
            #[cfg(not(target_arch = "wasm32"))]
            talk: startup.talk,
            #[cfg(target_arch = "wasm32")]
            incoming: std::sync::mpsc::channel(),
            #[cfg(target_arch = "wasm32")]
            loads: crate::web::Loads::default(),
            #[cfg(target_arch = "wasm32")]
            loading: None,
            #[cfg(target_arch = "wasm32")]
            embedded: startup.embed.map(|options| crate::web::Embedded::new(options, &cc.egui_ctx)),
        };
        if let Some(loaded) = &app.studio.loaded {
            upload(render_state, loaded)?;
            app.loaded_changed(&cc.egui_ctx);
        }
        #[cfg(target_arch = "wasm32")]
        if let Some(url) = startup.model_url {
            app.fetch(&cc.egui_ctx, url);
        }
        Ok(app)
    }

    /// Fetches the model at `url` (`?model=`, or the embedding page's
    /// `model` message) as the latest load.
    #[cfg(target_arch = "wasm32")]
    fn fetch(&mut self, ctx: &egui::Context, url: String) {
        self.loading = Some(url.clone());
        let load = self.loads.start();
        crate::web::fetch(url, load, self.incoming.0.clone(), ctx.clone());
    }

    /// Loads `model` (or reports why it could not be read) as the running
    /// model. The model replaces the running one only once it is uploaded,
    /// so a model that fails to load or to upload leaves the running model,
    /// its GPU side and the title as they were, and shows why.
    fn open(&mut self, ctx: &egui::Context, frame: &eframe::Frame, model: anyhow::Result<Model>, source: String) {
        let result = model.and_then(|model| {
            let render_state = frame.wgpu_render_state().context("no wgpu renderer")?;
            load_model(&mut self.studio, render_state, model, source.clone())
        });
        match result {
            Ok(()) => {
                self.error = None;
                self.loaded_changed(ctx);
                #[cfg(target_arch = "wasm32")]
                if let (Some(embedded), Some(loaded)) = (&mut self.embedded, &self.studio.loaded) {
                    embedded.driver.loaded();
                    let name = &loaded.puppet.rig().model().name;
                    crate::web::post_to_parent(&embed::ready(
                        name,
                        loaded.expressions.iter().map(|(id, _)| id.as_str()),
                    ));
                }
            }
            Err(error) => {
                log::warn!("cannot open {source}: {error:#}");
                let message = format!("Cannot open {source}: {error:#}");
                #[cfg(target_arch = "wasm32")]
                if self.embedded.is_some() {
                    crate::web::post_to_parent(&embed::error(&message));
                }
                self.error = Some(message);
            }
        }
        self.studio.touch(ctx.input(|i| i.time));
    }

    fn loaded_changed(&mut self, ctx: &egui::Context) {
        self.shown_generation = self.studio.loaded.as_ref().map(|l| l.generation);
        let title = match &self.studio.loaded {
            Some(loaded) => format!("{} — vts-studio", loaded.puppet.rig().model().name),
            None => "vts-studio".to_owned(),
        };
        // eframe's web backend has no window title to set: the page's is.
        #[cfg(target_arch = "wasm32")]
        crate::web::set_title(&title);
        #[cfg(not(target_arch = "wasm32"))]
        ctx.send_viewport_cmd(egui::ViewportCommand::Title(title));
        let framing = self.framing();
        self.companion.fit(ctx, framing);
    }

    fn framing(&self) -> Option<vts_model::Rect> {
        self.studio.loaded.as_ref().map(|l| l.framing)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn open_path(&mut self, ctx: &egui::Context, frame: &eframe::Frame, path: &std::path::Path) {
        let model = Model::load(path).map_err(anyhow::Error::from);
        self.open(ctx, frame, model, display_name(path));
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn open_dialog(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        let picked = rfd::FileDialog::new()
            .set_title("Open an image2waifu model")
            .add_filter("image2waifu model (.vts.json)", &["json"])
            .pick_file();
        if let Some(path) = picked {
            self.open_path(ctx, frame, &path);
        }
    }

    /// Opens files dropped on the window: natively by path, on the web from
    /// bytes the browser reads asynchronously (`Model::from_slice`), as it
    /// does for picked and fetched files.
    fn receive_files(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        // One model runs at a time: of several files, the last one wins.
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(file) = dropped.last() {
            self.open_path(ctx, frame, file.path());
        }
        #[cfg(target_arch = "wasm32")]
        {
            use crate::web::Incoming;
            // An embedded player opens only what its page asks for.
            if let Some(file) = dropped.last().cloned().filter(|_| self.embedded.is_none()) {
                self.loading = Some(file.path().display().to_string());
                let load = self.loads.start();
                crate::web::read_dropped(file, load, self.incoming.0.clone(), ctx.clone());
            }
            while let Ok(incoming) = self.incoming.1.try_recv() {
                match incoming {
                    Incoming::Started { load, name } => {
                        if load == self.loads.latest() {
                            self.loading = Some(name);
                        }
                    }
                    // A load another one replaced since it started.
                    Incoming::Done { load, name, .. } if load != self.loads.latest() => {
                        log::info!("not opening {name}: a model opened after it was asked for");
                    }
                    Incoming::Done { name, bytes, .. } => {
                        self.loading = None;
                        let model = bytes
                            .map_err(|e| anyhow::anyhow!("the browser could not read it: {e}"))
                            .and_then(|b| Model::from_slice(&b).map_err(anyhow::Error::from));
                        self.open(ctx, frame, model, name);
                    }
                }
            }
            if let Some(error) = render::take_gpu_error() {
                let message = format!("The GPU reported an error: {error}");
                if self.embedded.is_some() {
                    crate::web::post_to_parent(&embed::error(&message));
                }
                self.error = Some(message);
            }
        }
    }

    /// Carries out the messages the embedding page sent since the last
    /// frame, in order.
    #[cfg(target_arch = "wasm32")]
    fn embed_messages(&mut self, ctx: &egui::Context, now: f64) {
        let Some(embedded) = &mut self.embedded else {
            return;
        };
        let mut replies = Vec::new();
        while let Some(message) = embedded.next() {
            self.studio.touch(now);
            replies.extend(embedded.driver.handle(message, &mut self.studio, now));
        }
        for reply in replies {
            match reply {
                embed::Reply::Load(url) => self.fetch(ctx, url),
                embed::Reply::Error(message) => {
                    log::warn!("{message}");
                    crate::web::post_to_parent(&embed::error(&message));
                }
            }
        }
    }

    /// Embed mode: the puppet alone over the whole page, on the clear
    /// colour, fitted to the canvas, moved by the embedding page.
    #[cfg(target_arch = "wasm32")]
    fn embedded(&mut self, ui: &mut egui::Ui) {
        egui::CentralPanel::default().frame(egui::Frame::NONE).show(ui, |ui| {
            if let Some(embedded) = &mut self.embedded {
                let (now, dt) = ui.input(|i| (i.time, i.stable_dt));
                embedded.driver.drive(&mut self.studio, now, dt);
            }
            puppet_view(&mut self.studio, ui, egui::Sense::hover());
        });
    }

    fn editor(&mut self, ui: &mut egui::Ui, frame: &eframe::Frame) {
        #[cfg(target_arch = "wasm32")]
        let loading = self.loading.as_deref();
        #[cfg(not(target_arch = "wasm32"))]
        let loading = None;
        let actions = egui::Panel::left("controls")
            .default_size(360.0)
            .min_size(260.0)
            .show(ui, |ui| panels::side_panel(ui, &mut self.studio, self.error.as_deref(), loading))
            .inner;
        egui::CentralPanel::default().show(ui, |ui| {
            puppet_view(&mut self.studio, ui, egui::Sense::hover());
        });
        if actions.open {
            #[cfg(not(target_arch = "wasm32"))]
            self.open_dialog(ui.ctx(), frame);
            #[cfg(target_arch = "wasm32")]
            crate::web::pick_file(self.loads.clone(), self.incoming.0.clone(), ui.ctx().clone());
        }
        #[cfg(target_arch = "wasm32")]
        let _ = frame;
        if actions.companion {
            self.companion.enter(ui.ctx(), self.framing());
        }
        #[cfg(not(target_arch = "wasm32"))]
        if actions.wizard {
            self.wizard.get_or_insert_with(Wizard::new);
            self.wizard_shown = true;
        }
    }

    fn companion(&mut self, ui: &mut egui::Ui) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(talk) = &mut self.talk {
            talk.update();
            // Esc stops her first; companion mode has it otherwise.
            talk.take_escape(ui.ctx());
            egui::Panel::bottom("talk")
                .frame(egui::Frame::NONE)
                .exact_size(crate::companion::CHAT_BAR)
                .show(ui, |ui| talk.bar(ui));
        }
        let action = egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ui, |ui| {
                #[cfg(not(target_arch = "wasm32"))]
                if let Some(talk) = &mut self.talk {
                    let dt = ui.input(|i| i.stable_dt);
                    talk.drive(&mut self.studio, dt);
                }
                let response = puppet_view(&mut self.studio, ui, egui::Sense::click_and_drag());
                #[cfg(not(target_arch = "wasm32"))]
                if let Some(talk) = &mut self.talk {
                    talk.overlays(ui.ctx(), response.rect);
                }
                if self.studio.loaded.is_none() {
                    companion::empty_hint(ui, response.rect, "Drop a .vts.json model here");
                } else if self.studio.shows_nothing() {
                    companion::empty_hint(ui, response.rect, "This model shows no part");
                }
                if let Some(error) = &self.error
                    && companion::error_banner(ui.ctx(), response.rect, error)
                {
                    self.error = None;
                }
                self.companion.interact(ui, &response)
            })
            .inner;
        let ctx = ui.ctx();
        let framing = self.framing();
        match action {
            Some(Action::Resize(size)) => {
                self.companion.size = size;
                self.companion.fit(ctx, framing);
            }
            Some(Action::Leave) => {
                #[cfg(not(target_arch = "wasm32"))]
                if let Some(talk) = &mut self.talk {
                    talk.release(&mut self.studio);
                }
                self.companion.leave(ctx);
            }
            Some(Action::Quit) => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
            None => {}
        }
    }

    /// The wizard fills the window; returns whether it did (else the
    /// viewer shows).
    #[cfg(not(target_arch = "wasm32"))]
    fn wizard(&mut self, ui: &mut egui::Ui, frame: &eframe::Frame) -> bool {
        let Some(wizard) = self.wizard.as_mut().filter(|_| self.wizard_shown && !self.companion.active) else {
            return false;
        };
        let action = wizard.ui(ui, frame, &mut self.studio);
        if action != wizard::Action::Stay {
            self.wizard_shown = false;
            // The wizard's check poses leave the viewer's sliders alone
            // unless it was posing the model the viewer now shows.
            if wizard.posed(&self.studio) {
                self.studio.hand_over();
            }
        }
        if action == wizard::Action::Companion {
            self.companion.enter(ui.ctx(), self.framing());
        }
        true
    }

    /// The conversation follows companion mode, however it was entered or
    /// left (Esc, the menu, the wizard, a screenshot's toggle): leaving
    /// stops her and mutes the microphone, coming back listens again.
    #[cfg(not(target_arch = "wasm32"))]
    fn sync_talk(&mut self) {
        let active = self.companion.active;
        if let Some(talk) = &mut self.talk
            && talk.engaged() != active
        {
            if active {
                talk.resume();
            } else {
                talk.release(&mut self.studio);
            }
        }
    }

    /// Whether the wizard is working in the background (a screenshot waits
    /// for it).
    #[cfg(not(target_arch = "wasm32"))]
    fn busy(&self) -> bool {
        let talking = self.companion.active && self.talk.as_ref().is_some_and(Talk::screenshot_busy);
        talking || (self.wizard_shown && self.wizard.as_ref().is_some_and(Wizard::busy))
    }
}

#[cfg(test)]
impl StudioApp {
    pub(crate) fn wizard_for_test(&mut self) -> Option<&mut Wizard> {
        self.wizard.as_mut()
    }

    pub(crate) fn studio_for_test(&self) -> &Studio {
        &self.studio
    }

    pub(crate) fn wizard_shown_for_test(&self) -> bool {
        self.wizard_shown
    }

    pub(crate) fn talk_for_test(&self) -> Option<&Talk> {
        self.talk.as_ref()
    }

    pub(crate) fn talk_for_test_mut(&mut self) -> Option<&mut Talk> {
        self.talk.as_mut()
    }

    pub(crate) fn take_talk_for_test(&mut self) -> Option<Talk> {
        self.talk.take()
    }

    pub(crate) fn companion_for_test(&self) -> &Companion {
        &self.companion
    }
}

impl eframe::App for StudioApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let screen = ui.max_rect();
        let (now, active, hovering) = ctx.input(|i| {
            let active = !i.events.is_empty() || i.pointer.is_moving() || i.pointer.any_down();
            (i.time, active, !i.raw.hovered_files.is_empty())
        });
        if active {
            self.studio.touch(now);
        }
        #[cfg(not(target_arch = "wasm32"))]
        let wizard_takes_files = self.wizard_shown && !self.companion.active;
        #[cfg(target_arch = "wasm32")]
        let wizard_takes_files = false;
        if !wizard_takes_files {
            self.receive_files(&ctx, frame);
        }
        #[cfg(target_arch = "wasm32")]
        self.embed_messages(&ctx, now);
        #[cfg(target_arch = "wasm32")]
        let embedded = self.embedded.is_some();
        #[cfg(not(target_arch = "wasm32"))]
        let embedded = false;
        #[cfg(not(target_arch = "wasm32"))]
        if !wizard_takes_files && ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::O)) {
            self.open_dialog(&ctx, frame);
        }
        let framing = self.framing();
        #[cfg(not(target_arch = "wasm32"))]
        if self.screenshot.as_ref().is_some_and(Screenshot::toggle_now) {
            if self.companion.active {
                self.companion.leave(&ctx);
            } else {
                self.companion.enter(&ctx, framing);
            }
        }
        self.companion.refit_when_settled(&ctx, framing);

        #[cfg(not(target_arch = "wasm32"))]
        let in_wizard = self.wizard(ui, frame);
        #[cfg(target_arch = "wasm32")]
        let in_wizard = false;
        if !in_wizard {
            if embedded {
                #[cfg(target_arch = "wasm32")]
                self.embedded(ui);
            } else if self.companion.active {
                self.companion(ui);
            } else {
                self.editor(ui, frame);
            }
        }
        if self.studio.loaded.as_ref().map(|l| l.generation) != self.shown_generation {
            self.loaded_changed(&ctx);
        }
        #[cfg(not(target_arch = "wasm32"))]
        self.sync_talk();

        if hovering && !embedded {
            let painter = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::unique("vts-studio drop overlay"),
            ));
            painter.rect_filled(screen, 0.0, egui::Color32::from_black_alpha(160));
            let text = if wizard_takes_files { "Drop to use it in this step" } else { "Drop to open" };
            painter.text(
                screen.center(),
                egui::Align2::CENTER_CENTER,
                text,
                egui::FontId::proportional(24.0),
                egui::Color32::WHITE,
            );
        }
        #[cfg(target_arch = "wasm32")]
        let embed_animates = self.embedded.as_ref().is_some_and(|e| e.driver.animating());
        #[cfg(not(target_arch = "wasm32"))]
        let embed_animates = false;
        if self.studio.wants_repaint(now) || embed_animates {
            ctx.request_repaint();
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let busy = self.busy();
            if let Some(screenshot) = &mut self.screenshot {
                screenshot.on_frame(&ctx, busy);
            }
        }
    }

    /// Opaque behind the editor; fully transparent in companion mode, so
    /// only the puppet shows; the page's `bg=` colour in embed mode.
    fn clear_color(&self, visuals: &egui::Visuals) -> [f32; 4] {
        #[cfg(target_arch = "wasm32")]
        if let Some(embedded) = &self.embedded {
            return embedded.bg.unwrap_or(visuals.panel_fill).to_normalized_gamma_f32();
        }
        if self.companion.active { [0.0; 4] } else { visuals.panel_fill.to_normalized_gamma_f32() }
    }

    /// The wizard's work stops with the app: a layer split command would
    /// otherwise keep running (and holding the GPU) in a process group of
    /// its own.
    fn on_exit(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(wizard) = &mut self.wizard {
            wizard.shutdown();
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(talk) = self.talk.take() {
            talk.shutdown();
        }
    }
}

/// Sets `model` up and uploads it, then makes it `studio`'s running model;
/// on failure the running model, its GPU side and the title stay.
pub fn load_model(studio: &mut Studio, render_state: &RenderState, model: Model, source: String) -> anyhow::Result<()> {
    let loaded = studio.prepare(model, source)?;
    upload(render_state, &loaded)?;
    studio.commit(loaded);
    Ok(())
}

/// The puppet over the rest of `ui`, advanced by this frame's
/// `stable_dt`; returns the view's response.
pub fn puppet_view(studio: &mut Studio, ui: &mut egui::Ui, sense: egui::Sense) -> egui::Response {
    let rect = ui.available_rect_before_wrap();
    let response = ui.allocate_rect(rect, sense);
    let (dt, pointer) = ui.input(|i| (i.stable_dt, i.pointer.hover_pos()));
    let pixels_per_point = ui.ctx().pixels_per_point();
    let size = render::viewport_size(rect, pixels_per_point);
    let gaze = studio.loaded.as_ref().and_then(|loaded| {
        let pointer = pointer?;
        let view = View::new(loaded.framing, size);
        let at = [(pointer.x - rect.min.x) * pixels_per_point, (pointer.y - rect.min.y) * pixels_per_point];
        gaze_from_pointer(at, view.to_target(loaded.gaze_origin), [size[0] as f32 / 2.0, size[1] as f32 / 2.0])
    });
    studio.step(dt, gaze);
    if let Some(loaded) = &studio.loaded {
        render::paint(ui, rect, loaded.generation, loaded.puppet.frame(), loaded.framing);
    }
    response
}

/// Uploads `loaded`'s rig as the puppet's GPU side; on failure the running
/// model's GPU side stays.
fn upload(render_state: &RenderState, loaded: &Loaded) -> anyhow::Result<()> {
    render::set_model(render_state, loaded.generation, loaded.puppet.rig())
        .with_context(|| format!("cannot draw {}", loaded.source))
}

/// A path's file name for the title and messages.
#[cfg(not(target_arch = "wasm32"))]
pub fn display_name(path: &std::path::Path) -> String {
    path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned())
}

#[cfg(test)]
mod tests {
    use egui_kittest::Harness;
    use egui_kittest::kittest::{NodeT as _, Queryable as _};

    use super::*;
    use crate::state::tests::small_model;

    /// The whole app on a headless wgpu device, `size` points large, with
    /// the small test model (red quads) loaded and idle motion off.
    fn harness(size: egui::Vec2) -> crate::Gpu<Harness<'static, StudioApp>> {
        harness_with(small_model(), size)
    }

    /// [`harness`] with `model` loaded as `small.vts.json`.
    fn harness_with(model: Model, size: egui::Vec2) -> crate::Gpu<Harness<'static, StudioApp>> {
        let mut studio = Studio::new(Some(1));
        studio.idle_on_load = false;
        studio.load(model, "small.vts.json").unwrap();
        let startup = Startup { studio, companion: Companion::new(false), screenshot: None, wizard: None, talk: None };
        let mut harness = crate::with_gpu(|| {
            Harness::builder()
                .with_size(size)
                .wgpu()
                .build_eframe(|cc| StudioApp::new(cc, startup).expect("the app starts"))
        });
        harness.run_steps(3);
        harness
    }

    fn pixel(image: &image::RgbaImage, at: egui::Pos2, pixels_per_point: f32) -> [u8; 4] {
        image.get_pixel((at.x * pixels_per_point) as u32, (at.y * pixels_per_point) as u32).0
    }

    /// The window's size in points, as the harness has it now (companion
    /// mode resizes it with `ViewportCommand::InnerSize`).
    fn window(harness: &Harness<'_, StudioApp>) -> egui::Rect {
        harness.ctx.content_rect()
    }

    /// The small model with page 0 cut after its PNG header: it validates
    /// (validation reads only the header) but cannot be decoded.
    fn broken_model() -> Model {
        let mut model = small_model();
        model.textures[0].png.truncate(33);
        model.validate().expect("the header still validates");
        model
    }

    /// Saves `model` to a file named `name` in a directory of its own (tests
    /// run in parallel and remove their directories) and returns its path.
    fn saved(model: &Model, name: &str) -> std::path::PathBuf {
        static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("vts-studio-test-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        model.save(&path).unwrap();
        path
    }

    /// A file dropped on the window, as the native integration hands it on.
    #[derive(Debug)]
    struct Dropped(std::path::PathBuf);

    impl egui::DroppedFile for Dropped {
        fn path(&self) -> &std::path::Path {
            &self.0
        }

        fn bytes(&self) -> Result<Vec<u8>, String> {
            std::fs::read(&self.0).map_err(|e| e.to_string())
        }
    }

    /// Drops the file at `path` on the window and runs one frame.
    fn drop_file(harness: &mut Harness<'_, StudioApp>, path: &std::path::Path) {
        harness.input_mut().dropped_files.push(std::sync::Arc::new(Dropped(path.to_owned())));
        harness.step();
    }

    /// The title commands the last frame sent.
    fn titles(harness: &Harness<'_, StudioApp>) -> Vec<String> {
        let output = harness.output().viewport_output.get(&egui::ViewportId::ROOT);
        output
            .into_iter()
            .flat_map(|v| &v.commands)
            .filter_map(|c| match c {
                egui::ViewportCommand::Title(title) => Some(title.clone()),
                _ => None,
            })
            .collect()
    }

    fn right_click(harness: &mut Harness<'_, StudioApp>, at: egui::Pos2) {
        let modifiers = egui::Modifiers::NONE;
        harness.event(egui::Event::PointerMoved(at));
        for pressed in [true, false] {
            harness.event(egui::Event::PointerButton {
                pos: at,
                button: egui::PointerButton::Secondary,
                pressed,
                modifiers,
            });
        }
        harness.run_steps(2);
    }

    /// The puppet reaches the screen through the paint callback inside
    /// egui's own frame, in the editor and in companion mode, and companion
    /// mode draws nothing but the puppet.
    #[test]
    fn the_puppet_is_drawn_in_the_editor_and_alone_in_companion_mode() {
        let mut harness = harness(egui::vec2(900.0, 600.0));
        let ppp = harness.ctx.pixels_per_point();
        let Ok(editor) = harness.render() else {
            eprintln!("skipped: no graphics adapter");
            return;
        };
        // The side panel takes the left 360 points; the puppet is centred in
        // the rest.
        let centre = egui::pos2(360.0 + (900.0 - 360.0) / 2.0, 300.0);
        assert_eq!(pixel(&editor, centre, ppp), [255, 0, 0, 255]);
        assert_eq!(pixel(&editor, egui::pos2(880.0, 20.0), ppp)[3], 255, "the editor is opaque");

        harness.get_by_label("Companion mode").click();
        harness.run_steps(2);
        assert!(harness.state().companion.active);
        // The window was fitted to the puppet: the framing (the quads' box
        // plus margin, 116.8 × 156.8) at the medium height of 480 points.
        let rect = window(&harness);
        assert_eq!((rect.width().round(), rect.height()), (358.0, 480.0));
        let companion = harness.render().unwrap();
        assert_eq!(pixel(&companion, rect.center(), ppp), [255, 0, 0, 255]);
        // The eye quads sit inside the face; outside the face's top edge,
        // within the framing margin, nothing is drawn: no panel, no fill.
        assert_eq!(pixel(&companion, egui::pos2(rect.center().x, 3.0), ppp)[3], 0);
        assert_eq!(pixel(&companion, egui::pos2(3.0, rect.center().y), ppp)[3], 0);
        assert!(harness.query_by_label("Companion mode").is_none(), "panels are hidden");
    }

    #[test]
    fn the_companion_menu_and_escape_return_to_the_editor() {
        let mut harness = harness(egui::vec2(900.0, 600.0));
        harness.get_by_label("Companion mode").click();
        harness.run_steps(2);
        assert!(harness.state().companion.active);

        // With the menu open, Esc only closes the menu.
        let centre = window(&harness).center();
        right_click(&mut harness, centre);
        harness.get_by_label("Large");
        harness.key_press(egui::Key::Escape);
        harness.run_steps(2);
        assert!(harness.query_by_label("Large").is_none(), "Esc closed the menu");
        assert!(harness.state().companion.active, "and stayed in companion mode");

        right_click(&mut harness, centre);
        harness.get_by_label("Large").click();
        harness.run_steps(2);
        assert_eq!(harness.state().companion.size, companion::Size::Large);
        assert_eq!(window(&harness).height(), 720.0, "refitted at the large height");

        let centre = window(&harness).center();
        right_click(&mut harness, centre);
        harness.get_by_label("Back to the editor").click();
        harness.run_steps(2);
        assert!(!harness.state().companion.active);
        harness.get_by_label("Open…");

        harness.get_by_label("Companion mode").click();
        harness.run_steps(2);
        harness.key_press(egui::Key::Escape);
        harness.run_steps(2);
        assert!(!harness.state().companion.active, "Esc leaves companion mode");
    }

    /// rig.md section 5: a failed load shows its error and keeps the running
    /// model. A page that cannot be decoded fails only at the GPU upload,
    /// after the model has parsed and been set up.
    #[test]
    fn a_model_that_fails_to_upload_keeps_the_running_model_its_picture_and_title() {
        let mut harness = harness(egui::vec2(900.0, 600.0));
        let ppp = harness.ctx.pixels_per_point();
        let centre = egui::pos2(360.0 + (900.0 - 360.0) / 2.0, 300.0);
        let broken = saved(&broken_model(), "broken.vts.json");
        drop_file(&mut harness, &broken);
        let state = harness.state();
        assert_eq!(state.studio.loaded.as_ref().map(|l| l.source.as_str()), Some("small.vts.json"));
        let error = state.error.clone().expect("the error is shown");
        assert!(error.contains("cannot draw broken.vts.json: texture page 0 cannot be decoded"), "{error}");
        assert_eq!(error.matches("cannot encode or decode a PNG texture").count(), 1, "each cause once: {error}");
        assert!(titles(&harness).is_empty(), "the title stays: {:?}", titles(&harness));
        harness.get_by_label_contains("texture page 0 cannot be decoded");
        harness.run_steps(2);
        if let Ok(image) = harness.render() {
            assert_eq!(pixel(&image, centre, ppp), [255, 0, 0, 255], "the running model is still drawn");
        }

        // A good model still loads afterwards, and clears the error.
        let mut other = small_model();
        other.name = "other".into();
        let good = saved(&other, "other.vts.json");
        drop_file(&mut harness, &good);
        assert_eq!(harness.state().studio.loaded.as_ref().unwrap().source, "other.vts.json");
        assert!(harness.state().error.is_none());
        assert_eq!(titles(&harness), ["other — vts-studio"]);
        for path in [broken, good] {
            std::fs::remove_dir_all(path.parent().unwrap()).ok();
        }
    }

    /// A model given on the command line that cannot be drawn fails the
    /// app (and so a `--screenshot` run) instead of opening an empty window.
    #[test]
    fn a_startup_model_that_cannot_be_drawn_fails_the_app() {
        let mut studio = Studio::new(Some(1));
        studio.load(broken_model(), "broken.vts.json").unwrap();
        let startup = Startup { studio, companion: Companion::new(false), screenshot: None, wizard: None, talk: None };
        let mut failure = None;
        let _gpu = crate::gpu_setup_lock();
        let harness = Harness::builder().wgpu().build_eframe(|cc| {
            StudioApp::new(cc, startup).unwrap_or_else(|error| {
                failure = Some(format!("{error:#}"));
                let empty = Startup {
                    studio: Studio::new(Some(1)),
                    companion: Companion::new(false),
                    screenshot: None,
                    wizard: None,
                    talk: None,
                };
                StudioApp::new(cc, empty).expect("the app starts without a model")
            })
        });
        drop(harness);
        let failure = failure.expect("the broken startup model is an error");
        assert!(failure.starts_with("cannot draw broken.vts.json: texture page 0 cannot be decoded"), "{failure}");
    }

    /// Companion mode has no side panel: a failed load shows its error over
    /// the window until clicked, and the running model stays.
    #[test]
    fn companion_mode_shows_load_errors_until_clicked() {
        let mut harness = harness(egui::vec2(900.0, 600.0));
        harness.get_by_label("Companion mode").click();
        harness.run_steps(2);
        assert!(harness.query_by_label("Click to dismiss").is_none(), "no error yet");
        let broken = saved(&broken_model(), "broken.vts.json");
        drop_file(&mut harness, &broken);
        harness.run_steps(2);
        assert!(harness.state().companion.active);
        assert_eq!(harness.state().studio.loaded.as_ref().unwrap().source, "small.vts.json");
        harness.get_by_label_contains("texture page 0 cannot be decoded");
        if let Ok(image) = harness.render() {
            let out = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../workspace/out/studio");
            if std::fs::create_dir_all(&out).is_ok() {
                image.save(out.join("kittest-companion-error.png")).ok();
            }
        }
        harness.get_by_label("Click to dismiss").click();
        harness.run_steps(2);
        assert!(harness.state().error.is_none(), "dismissed");
        assert!(harness.query_by_label("Click to dismiss").is_none());
        assert!(harness.state().companion.active, "the click did not leave companion mode");
        std::fs::remove_dir_all(broken.parent().unwrap()).ok();
    }

    /// A model whose parts are all invisible gets the hint card in companion
    /// mode, like an empty window, instead of a fully transparent window.
    #[test]
    fn a_companion_window_of_an_invisible_model_shows_the_hint() {
        let mut hidden = small_model();
        for part in &mut hidden.parts {
            part.opacity = 0.0;
        }
        let mut harness = harness_with(hidden, egui::vec2(900.0, 600.0));
        let ppp = harness.ctx.pixels_per_point();
        harness.get_by_label("Companion mode").click();
        harness.run_steps(2);
        let Ok(image) = harness.render() else {
            return eprintln!("skipped: no graphics adapter");
        };
        let rect = window(&harness);
        assert!(pixel(&image, rect.center(), ppp)[3] > 128, "the card is drawn");
        assert_eq!(pixel(&image, egui::pos2(2.0, 2.0), ppp)[3], 0, "outside the card stays see-through");
    }

    #[test]
    fn the_side_panel_drives_expressions_lip_sync_idle_and_gaze() {
        // Tall enough that every section of the side panel is on screen.
        let mut harness = harness(egui::vec2(900.0, 1400.0));
        let mouth_form = |h: &Harness<'_, StudioApp>| {
            h.state().studio.loaded.as_ref().unwrap().puppet.params().get_id(vts_model::param::MOUTH_FORM).unwrap()
        };
        harness.get_by_label("smile").click();
        harness.run_steps(3);
        let loaded = harness.state().studio.loaded.as_ref().unwrap();
        assert_eq!(loaded.puppet.expressions().current(), Some("smile"));
        assert_eq!(mouth_form(&harness), 1.0);
        harness.get_by_label("Stop").click();
        harness.run_steps(3);
        assert_eq!(mouth_form(&harness), 0.0);

        harness.get_by_label("Talk").click();
        harness.run_steps(2);
        assert_eq!(harness.state().studio.lip_sync, crate::state::LipSync::Talk);

        harness.get_by_label("Idle motion").click();
        harness.run_steps(2);
        assert!(harness.state().studio.loaded.as_ref().unwrap().puppet.idle_enabled());
        harness.get_by_label("blink").click();
        harness.run_steps(2);
        let channels = harness.state_mut().studio.loaded.as_mut().unwrap().puppet.idle_mut().channels();
        assert!(!channels.blink && channels.gaze);

        harness.get_by_label("Follow mouse").click();
        harness.run_steps(2);
        assert!(harness.state().studio.follow_mouse);
        // Physics outputs are listed, read-only.
        let hair = harness.get_by_role_and_label(egui::accesskit::Role::Slider, "Front hair sway");
        assert!(hair.accesskit_node().is_disabled());
    }

    /// With the rigger's sample model present (`workspace/out`, gitignored):
    /// an expression and the lip-sync slider, set through the side panel,
    /// visibly change the puppet. Writes the renders to
    /// `workspace/out/studio/` for a look.
    #[test]
    fn panel_controls_move_the_real_sample_model() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../workspace/out");
        let Ok(model) = Model::load(&root.join("sample.vts.json")) else {
            eprintln!("skipped: no workspace/out/sample.vts.json");
            return;
        };
        let mut studio = Studio::new(Some(1));
        studio.idle_on_load = false;
        studio.load(model, "sample.vts.json").unwrap();
        let startup = Startup { studio, companion: Companion::new(false), screenshot: None, wizard: None, talk: None };
        let mut harness = crate::with_gpu(|| {
            Harness::builder()
                .with_size(egui::vec2(1000.0, 1300.0))
                .wgpu()
                .build_eframe(|cc| StudioApp::new(cc, startup).expect("the app starts"))
        });
        harness.run_steps(3);
        let Ok(neutral) = harness.render() else {
            eprintln!("skipped: no graphics adapter");
            return;
        };
        harness.get_by_label("surprised").click();
        harness.get_by_label("Slider").click();
        harness.run_steps(2);
        harness.state_mut().studio.mouth_open = 1.0;
        // Long enough for the expression's fade-in at the harness's frame time.
        harness.run_steps(60);
        let posed = harness.render().unwrap();
        let out = root.join("studio");
        std::fs::create_dir_all(&out).unwrap();
        neutral.save(out.join("kittest-neutral.png")).unwrap();
        posed.save(out.join("kittest-surprised-talking.png")).unwrap();
        let changed = neutral
            .pixels()
            .zip(posed.pixels())
            .filter(|(a, b)| a.0.iter().zip(b.0).any(|(x, y)| x.abs_diff(y) > 24))
            .count();
        assert!(changed > 500, "only {changed} pixels changed");
    }
}

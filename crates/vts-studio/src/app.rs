//! The eframe app: loading models, the per-frame loop (update with
//! `stable_dt`, render, repaint policy) and the switch between the editor
//! and companion mode.

use anyhow::Context as _;
use eframe::egui;
use eframe::egui_wgpu::RenderState;
use vts_model::Model;
use vts_render::View;

use crate::companion::{self, Action, Companion};
use crate::panels;
use crate::render;
#[cfg(not(target_arch = "wasm32"))]
use crate::screenshot::Screenshot;
use crate::state::{Studio, gaze_from_pointer};

/// What the app starts with.
pub struct Startup {
    /// The state, possibly with a model already loaded (from the command
    /// line, so a companion window can be fitted to it before it opens).
    pub studio: Studio,
    pub companion: Companion,
    #[cfg(not(target_arch = "wasm32"))]
    pub screenshot: Option<Screenshot>,
}

pub struct StudioApp {
    studio: Studio,
    companion: Companion,
    /// The last load error, shown in the side panel.
    error: Option<String>,
    #[cfg(not(target_arch = "wasm32"))]
    screenshot: Option<Screenshot>,
    /// Files dropped on the web arrive asynchronously, read by a browser
    /// future: (file name, bytes or error).
    #[cfg(target_arch = "wasm32")]
    dropped: (std::sync::mpsc::Sender<DroppedBytes>, std::sync::mpsc::Receiver<DroppedBytes>),
}

/// A file dropped on the web page: its name, and its bytes or why the
/// browser could not read them.
#[cfg(target_arch = "wasm32")]
type DroppedBytes = (String, Result<Vec<u8>, String>);

impl StudioApp {
    pub fn new(cc: &eframe::CreationContext<'_>, startup: Startup) -> anyhow::Result<Self> {
        let render_state =
            cc.wgpu_render_state.as_ref().context("vts-studio needs eframe's wgpu renderer, which did not start")?;
        render::install(render_state);
        let mut app = Self {
            studio: startup.studio,
            companion: startup.companion,
            error: None,
            #[cfg(not(target_arch = "wasm32"))]
            screenshot: startup.screenshot,
            #[cfg(target_arch = "wasm32")]
            dropped: std::sync::mpsc::channel(),
        };
        if app.studio.loaded.is_some() {
            if let Err(error) = app.upload(render_state) {
                app.error = Some(format!("{error:#}"));
            }
            app.loaded_changed(&cc.egui_ctx);
        }
        Ok(app)
    }

    /// Uploads the loaded model to the GPU; on failure the model is dropped,
    /// since it could not be drawn.
    fn upload(&mut self, render_state: &RenderState) -> anyhow::Result<()> {
        let Some(loaded) = &self.studio.loaded else {
            render::clear_model(render_state);
            return Ok(());
        };
        let result = render::set_model(render_state, loaded.generation, loaded.puppet.rig())
            .with_context(|| format!("cannot draw {}", loaded.source));
        if result.is_err() {
            self.studio.unload();
        }
        result
    }

    /// Loads `model` (or reports why it could not be read) as the running
    /// model.
    fn open(&mut self, ctx: &egui::Context, frame: &eframe::Frame, model: anyhow::Result<Model>, source: String) {
        let result = model.and_then(|model| {
            self.studio.load(model, source.clone()).map_err(anyhow::Error::from)?;
            let render_state = frame.wgpu_render_state().context("no wgpu renderer")?;
            self.upload(render_state)
        });
        match result {
            Ok(()) => {
                self.error = None;
                self.loaded_changed(ctx);
            }
            Err(error) => {
                log::warn!("cannot open {source}: {error:#}");
                self.error = Some(format!("Cannot open {source}: {error:#}"));
            }
        }
        self.studio.touch(ctx.input(|i| i.time));
    }

    fn loaded_changed(&self, ctx: &egui::Context) {
        let title = match &self.studio.loaded {
            Some(loaded) => format!("{} — vts-studio", loaded.puppet.rig().model().name),
            None => "vts-studio".to_owned(),
        };
        ctx.send_viewport_cmd(egui::ViewportCommand::Title(title));
        self.companion.fit(ctx, self.framing());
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
            .set_title("Open a vtuber-studio model")
            .add_filter("vtuber-studio model (.vts.json)", &["json"])
            .pick_file();
        if let Some(path) = picked {
            self.open_path(ctx, frame, &path);
        }
    }

    /// Opens files dropped on the window: natively by path, on the web from
    /// bytes the browser reads asynchronously (`Model::from_slice`).
    fn receive_files(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        // One model runs at a time: of several files, the last one wins.
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(file) = dropped.last() {
            self.open_path(ctx, frame, file.path());
        }
        #[cfg(target_arch = "wasm32")]
        {
            if let Some(file) = dropped.last().cloned() {
                let sender = self.dropped.0.clone();
                let repaint = ctx.clone();
                wasm_bindgen_futures::spawn_local(async move {
                    let name = file.path().display().to_string();
                    let bytes = file.bytes_async().await;
                    // The app outlives the read; a closed channel only means
                    // the page is going away.
                    let _ = sender.send((name, bytes));
                    repaint.request_repaint();
                });
            }
            while let Ok((name, bytes)) = self.dropped.1.try_recv() {
                let model = bytes
                    .map_err(|e| anyhow::anyhow!("the browser could not read the file: {e}"))
                    .and_then(|b| Model::from_slice(&b).map_err(anyhow::Error::from));
                self.open(ctx, frame, model, name);
            }
        }
    }

    /// The puppet over the rest of `ui`, advanced by this frame's
    /// `stable_dt`; returns the view's response.
    fn puppet_view(&mut self, ui: &mut egui::Ui, sense: egui::Sense) -> egui::Response {
        let rect = ui.available_rect_before_wrap();
        let response = ui.allocate_rect(rect, sense);
        let (dt, pointer) = ui.input(|i| (i.stable_dt, i.pointer.hover_pos()));
        let pixels_per_point = ui.ctx().pixels_per_point();
        let size = render::viewport_size(rect, pixels_per_point);
        let gaze = self.studio.loaded.as_ref().and_then(|loaded| {
            let pointer = pointer?;
            let view = View::new(loaded.framing, size);
            let at = [(pointer.x - rect.min.x) * pixels_per_point, (pointer.y - rect.min.y) * pixels_per_point];
            gaze_from_pointer(at, view.to_target(loaded.gaze_origin), [size[0] as f32 / 2.0, size[1] as f32 / 2.0])
        });
        self.studio.step(dt, gaze);
        if let Some(loaded) = &self.studio.loaded {
            render::paint(ui, rect, loaded.generation, loaded.puppet.frame(), loaded.framing);
        }
        response
    }

    fn editor(&mut self, ui: &mut egui::Ui, frame: &eframe::Frame) {
        let actions = egui::Panel::left("controls")
            .default_size(360.0)
            .min_size(260.0)
            .show(ui, |ui| panels::side_panel(ui, &mut self.studio, self.error.as_deref()))
            .inner;
        egui::CentralPanel::default().show(ui, |ui| {
            self.puppet_view(ui, egui::Sense::hover());
        });
        #[cfg(not(target_arch = "wasm32"))]
        if actions.open {
            self.open_dialog(ui.ctx(), frame);
        }
        #[cfg(target_arch = "wasm32")]
        let _ = (frame, actions.open);
        if actions.companion {
            self.companion.enter(ui.ctx(), self.framing());
        }
    }

    fn companion(&mut self, ui: &mut egui::Ui) {
        let action = egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ui, |ui| {
                let response = self.puppet_view(ui, egui::Sense::click_and_drag());
                if self.studio.loaded.is_none() {
                    companion::empty_hint(ui, response.rect);
                }
                self.companion.interact(ui, &response)
            })
            .inner;
        let ctx = ui.ctx();
        match action {
            Some(Action::Resize(size)) => {
                self.companion.size = size;
                self.companion.fit(ctx, self.framing());
            }
            Some(Action::Leave) => self.companion.leave(ctx),
            Some(Action::Quit) => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
            None => {}
        }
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
        self.receive_files(&ctx, frame);
        #[cfg(not(target_arch = "wasm32"))]
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::O)) {
            self.open_dialog(&ctx, frame);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if self.screenshot.as_ref().is_some_and(Screenshot::toggle_now) {
            if self.companion.active {
                self.companion.leave(&ctx);
            } else {
                self.companion.enter(&ctx, self.framing());
            }
        }

        if self.companion.active {
            self.companion(ui);
        } else {
            self.editor(ui, frame);
        }

        if hovering {
            let painter = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::unique("vts-studio drop overlay"),
            ));
            painter.rect_filled(screen, 0.0, egui::Color32::from_black_alpha(160));
            painter.text(
                screen.center(),
                egui::Align2::CENTER_CENTER,
                "Drop to open",
                egui::FontId::proportional(24.0),
                egui::Color32::WHITE,
            );
        }
        if self.studio.wants_repaint(now) {
            ctx.request_repaint();
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(screenshot) = &mut self.screenshot {
            screenshot.on_frame(&ctx);
        }
    }

    /// Opaque behind the editor; fully transparent in companion mode, so
    /// only the puppet shows.
    fn clear_color(&self, visuals: &egui::Visuals) -> [f32; 4] {
        if self.companion.active { [0.0; 4] } else { visuals.panel_fill.to_normalized_gamma_f32() }
    }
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
    fn harness(size: egui::Vec2) -> Harness<'static, StudioApp> {
        let mut studio = Studio::new(Some(1));
        studio.idle_on_load = false;
        studio.load(small_model(), "small.vts.json").unwrap();
        let startup = Startup { studio, companion: Companion::new(false), screenshot: None };
        let mut harness = Harness::builder()
            .with_size(size)
            .wgpu()
            .build_eframe(|cc| StudioApp::new(cc, startup).expect("the app starts"));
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

        let centre = window(&harness).center();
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
        let startup = Startup { studio, companion: Companion::new(false), screenshot: None };
        let mut harness = Harness::builder()
            .with_size(egui::vec2(1000.0, 1300.0))
            .wgpu()
            .build_eframe(|cc| StudioApp::new(cc, startup).expect("the app starts"));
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

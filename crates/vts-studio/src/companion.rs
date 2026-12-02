//! Desktop companion mode (docs/design/rig.md section 5): the window turns
//! into a transparent, borderless, always-on-top frame fitted to the puppet.
//! Dragging the puppet moves the window, right-click opens a menu (size,
//! back to the editor, quit) and Esc returns to the editor (or, with the
//! menu open, closes the menu).
//!
//! eframe 0.37 picks a transparent surface alpha mode for every window once,
//! from the root viewport's `transparent` flag, so the root window is always
//! created transparent: the editor paints it opaque, and companion mode
//! switches the same window rather than opening a second one.

use eframe::egui;
use vts_model::Rect;

use crate::state::fit_size;

/// The editor's window size (logical points) at start, and after leaving
/// companion mode when the editor's size is not known (after starting with
/// `--companion`). Window managers may shrink it to fit the screen.
pub const EDITOR_SIZE: [f32; 2] = [1024.0, 640.0];

/// Room left around a companion window on the monitor, logical points.
const MONITOR_MARGIN: f32 = 48.0;

/// The narrowest a companion window gets (logical points), unless the
/// monitor is narrower: room for the right-click menu and the hint card,
/// however tall and thin the puppet. The view letterboxes the puppet in it.
const MIN_WIDTH: f32 = 200.0;

/// The aspect of a companion window without a model (width : height).
const EMPTY_ASPECT: Rect = Rect { x: 0.0, y: 0.0, width: 3.0, height: 4.0 };

/// The conversation's bar under the puppet (talk mode), logical points:
/// the window grows by its height.
pub const CHAT_BAR: f32 = 62.0;

/// The narrowest a companion window with the conversation's bar gets:
/// room for the text box beside the buttons.
const CHAT_MIN_WIDTH: f32 = 320.0;

/// Companion window heights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Size {
    Small,
    Medium,
    Large,
}

impl Size {
    pub const ALL: [Size; 3] = [Size::Small, Size::Medium, Size::Large];

    /// Height in logical points.
    pub fn height(self) -> f32 {
        match self {
            Size::Small => 320.0,
            Size::Medium => 480.0,
            Size::Large => 720.0,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Size::Small => "Small",
            Size::Medium => "Medium",
            Size::Large => "Large",
        }
    }
}

/// What the user asked for in companion mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    Resize(Size),
    Leave,
    Quit,
}

/// Companion mode's state.
#[derive(Debug)]
pub struct Companion {
    pub active: bool,
    pub size: Size,
    /// Whether the window holds the conversation's bar under the puppet.
    pub chat: bool,
    /// The editor window to restore on leaving.
    editor: Option<EditorWindow>,
    /// Whether the last fit did not know the monitor's size: a window
    /// started with `--companion` is fitted before its first frame, and
    /// once more when the size is known ([`Companion::refit_when_settled`]).
    fitted_blind: bool,
    /// Whether a restore from maximized or fullscreen is under way: it
    /// lands after the fit sent with it (on Wayland bringing back the size
    /// the window had before), so the window is fitted again once it has.
    restoring: bool,
}

/// The editor window as companion mode found it.
#[derive(Debug, Clone, Copy, PartialEq)]
struct EditorWindow {
    size: egui::Vec2,
    maximized: bool,
    fullscreen: bool,
}

impl Companion {
    pub fn new(active: bool) -> Self {
        Self { active, size: Size::Medium, chat: false, editor: None, fitted_blind: false, restoring: false }
    }

    /// The root window's builder. The window is always transparent (see the
    /// module docs); with `active` it starts as a companion fitted to
    /// `framing` (a 3 : 4 window without a model), else at [`EDITOR_SIZE`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn root_viewport(&self, framing: Option<Rect>) -> egui::ViewportBuilder {
        let builder = egui::ViewportBuilder::default()
            .with_title("vts-studio")
            .with_app_id("vts-studio")
            .with_transparent(true)
            .with_drag_and_drop(true);
        // No minimum size and no resizable switch: either would also hold
        // back the size changes companion mode asks for.
        if self.active {
            builder.with_inner_size(self.window_size(framing, None)).with_decorations(false).with_always_on_top()
        } else {
            builder.with_inner_size(EDITOR_SIZE)
        }
    }

    /// A companion window's inner size: the framing (3 : 4 without a model)
    /// at the chosen height, at least [`MIN_WIDTH`] wide, kept inside the
    /// monitor.
    fn window_size(&self, framing: Option<Rect>, monitor: Option<egui::Vec2>) -> [f32; 2] {
        let bar = if self.chat { CHAT_BAR } else { 0.0 };
        let max = monitor.map(|m| [m.x - MONITOR_MARGIN, m.y - MONITOR_MARGIN - bar]);
        let [width, height] = fit_size(framing.unwrap_or(EMPTY_ASPECT), self.size.height(), max);
        let widest = max.map_or(f32::INFINITY, |[w, _]| w.max(1.0).round());
        let narrowest = if self.chat { CHAT_MIN_WIDTH } else { MIN_WIDTH };
        [width.max(narrowest.min(widest)), height + bar]
    }

    /// Switches the window into companion mode.
    pub fn enter(&mut self, ctx: &egui::Context, framing: Option<Rect>) {
        if self.active {
            return;
        }
        // Wayland reports no inner rect; the content rect is the same size.
        let content = ctx.content_rect().size();
        let editor = ctx.input(|i| {
            let viewport = i.viewport();
            EditorWindow {
                size: viewport.inner_rect.map_or(content, |r| r.size()),
                maximized: viewport.maximized == Some(true),
                fullscreen: viewport.fullscreen == Some(true),
            }
        });
        self.active = true;
        // A maximized or fullscreen window ignores `InnerSize`: it would stay
        // screen-sized, borderless, on top and see-through, taking every
        // click meant for the windows under it.
        if editor.fullscreen {
            ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(false));
        }
        if editor.maximized {
            ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(false));
        }
        self.editor = Some(editor);
        ctx.send_viewport_cmd(egui::ViewportCommand::Decorations(false));
        ctx.send_viewport_cmd(egui::ViewportCommand::WindowLevel(egui::WindowLevel::AlwaysOnTop));
        self.restoring = editor.maximized || editor.fullscreen;
        self.fit(ctx, framing);
    }

    /// Resizes the companion window to the puppet (after a resize request or
    /// a new model).
    pub fn fit(&mut self, ctx: &egui::Context, framing: Option<Rect>) {
        if !self.active {
            return;
        }
        let monitor = ctx.input(|i| i.viewport().monitor_size);
        self.fitted_blind = monitor.is_none();
        let size = self.window_size(framing, monitor);
        ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(size.into()));
    }

    /// Fits the window once more after a fit that did not know the monitor
    /// or a restore from maximized or fullscreen, as soon as the window has
    /// settled: the monitor's size is known and the window is neither
    /// maximized nor fullscreen. Call every frame; it acts once for each.
    pub fn refit_when_settled(&mut self, ctx: &egui::Context, framing: Option<Rect>) {
        if !self.active || !(self.fitted_blind || self.restoring) {
            return;
        }
        let settled = ctx.input(|i| {
            let v = i.viewport();
            v.monitor_size.is_some() && v.maximized != Some(true) && v.fullscreen != Some(true)
        });
        if settled {
            self.restoring = false;
            self.fit(ctx, framing);
        }
    }

    /// Switches the window back to the editor, maximized or fullscreen again
    /// if it was.
    pub fn leave(&mut self, ctx: &egui::Context) {
        if !self.active {
            return;
        }
        self.active = false;
        self.restoring = false;
        let editor = self.editor.take();
        ctx.send_viewport_cmd(egui::ViewportCommand::WindowLevel(egui::WindowLevel::Normal));
        ctx.send_viewport_cmd(egui::ViewportCommand::Decorations(true));
        // A maximized editor's own size is not known (only the screen's):
        // give it the starting size, which un-maximizing it later restores.
        let size = match editor {
            Some(e) if !e.maximized && !e.fullscreen => e.size,
            _ => EDITOR_SIZE.into(),
        };
        ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(size));
        if editor.is_some_and(|e| e.maximized) {
            ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(true));
        }
        if editor.is_some_and(|e| e.fullscreen) {
            ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(true));
        }
    }

    /// The input over the companion window's `response` (the whole window):
    /// a primary-button drag moves the window, a right-click opens the menu,
    /// Esc leaves (or only closes the menu, when it is open).
    pub fn interact(&self, ui: &egui::Ui, response: &egui::Response) -> Option<Action> {
        if response.drag_started_by(egui::PointerButton::Primary) {
            ui.ctx().send_viewport_cmd(egui::ViewportCommand::StartDrag);
        }
        // Read before the menu runs: Esc closes an open menu this frame.
        let menu_open = egui::Popup::is_any_open(ui.ctx());
        let mut action = None;
        response.context_menu(|ui| {
            ui.label("Size");
            for size in Size::ALL {
                if ui.radio(self.size == size, size.label()).clicked() {
                    action = Some(Action::Resize(size));
                    ui.close();
                }
            }
            ui.separator();
            if ui.button("Back to the editor").clicked() {
                action = Some(Action::Leave);
                ui.close();
            }
            if ui.button("Quit").clicked() {
                action = Some(Action::Quit);
                ui.close();
            }
        });
        if !menu_open && ui.input(|i| i.key_pressed(egui::Key::Escape)) {
            action = Some(Action::Leave);
        }
        action
    }
}

/// A hint drawn in a companion window with nothing to show (no model, or a
/// model whose parts are all invisible), which would otherwise be fully
/// transparent and impossible to find. `first_line` says which.
pub fn empty_hint(ui: &egui::Ui, rect: egui::Rect, first_line: &str) {
    let painter = ui.painter();
    let visuals = ui.visuals();
    painter.rect_filled(rect.shrink(8.0), 12.0, visuals.window_fill.gamma_multiply(0.9));
    for (line, dy) in [(first_line, -11.0), ("right-click for the menu", 11.0)] {
        let at = rect.center() + egui::vec2(0.0, dy);
        painter.text(at, egui::Align2::CENTER_CENTER, line, egui::FontId::proportional(16.0), visuals.text_color());
    }
}

/// The last load error over the top of the companion window (`rect`),
/// which has no side panel to show it in. Returns true when it is clicked,
/// which dismisses it.
pub fn error_banner(ctx: &egui::Context, rect: egui::Rect, error: &str) -> bool {
    let width = (rect.width() - 16.0).max(40.0);
    egui::Area::new(egui::Id::unique("vts-studio companion error"))
        .order(egui::Order::Foreground)
        .fixed_pos(rect.left_top() + egui::vec2(8.0, 8.0))
        .show(ctx, |ui| {
            ui.set_max_width(width);
            let frame = egui::Frame::popup(ui.style()).fill(ui.visuals().extreme_bg_color);
            let response = frame
                .show(ui, |ui| {
                    // Not selectable, so a click on the text reaches the frame.
                    let text = egui::RichText::new(error).color(ui.visuals().error_fg_color);
                    ui.add(egui::Label::new(text).selectable(false));
                    ui.add(egui::Label::new(egui::RichText::new("Click to dismiss").weak()).selectable(false));
                })
                .response;
            response.interact(egui::Sense::click()).on_hover_cursor(egui::CursorIcon::PointingHand).clicked()
        })
        .inner
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn companion_windows_take_the_puppets_aspect() {
        let mut companion = Companion::new(true);
        let framing = Rect { x: 10.0, y: 10.0, width: 300.0, height: 600.0 };
        assert_eq!(companion.window_size(Some(framing), None), [240.0, 480.0]);
        companion.size = Size::Large;
        let small_monitor = egui::vec2(1000.0, 548.0);
        assert_eq!(companion.window_size(Some(framing), Some(small_monitor)), [250.0, 500.0]);
        assert_eq!(companion.window_size(None, None), [540.0, 720.0]);
    }

    #[test]
    fn a_window_without_a_model_stays_inside_the_monitor_too() {
        let mut companion = Companion::new(true);
        companion.size = Size::Large;
        // 1080p at 150 %: 1280 × 720 points, less than the large height.
        let monitor = egui::vec2(1280.0, 720.0);
        assert_eq!(companion.window_size(None, Some(monitor)), [504.0, 672.0]);
    }

    #[test]
    fn the_conversation_bar_adds_its_height_and_a_wider_minimum() {
        let mut companion = Companion::new(true);
        companion.chat = true;
        let framing = Rect { x: 10.0, y: 10.0, width: 300.0, height: 600.0 };
        assert_eq!(companion.window_size(Some(framing), None), [320.0, 480.0 + CHAT_BAR]);
        // The bar comes out of the monitor's room, not the puppet's aspect.
        companion.size = Size::Large;
        let monitor = egui::vec2(1280.0, 720.0);
        let [_, height] = companion.window_size(Some(framing), Some(monitor));
        assert_eq!(height, 720.0 - MONITOR_MARGIN);
    }

    #[test]
    fn a_thin_puppet_still_gets_a_window_wide_enough_for_the_menu() {
        let companion = Companion::new(true);
        let thin = Rect { x: 0.0, y: 0.0, width: 10.0, height: 1000.0 };
        assert_eq!(companion.window_size(Some(thin), None), [MIN_WIDTH, 480.0]);
        // Unless the monitor itself is narrower.
        assert_eq!(companion.window_size(Some(thin), Some(egui::vec2(150.0, 2000.0))), [102.0, 480.0]);
    }

    /// The viewport commands `f` sends in one frame of a context whose root
    /// viewport is described by `info`.
    fn commands(
        ctx: &egui::Context,
        info: impl FnOnce(&mut egui::ViewportInfo),
        f: impl FnOnce(&egui::Context),
    ) -> Vec<egui::ViewportCommand> {
        let mut input = egui::RawInput::default();
        info(input.viewports.entry(egui::ViewportId::ROOT).or_default());
        let mut f = Some(f);
        let mut output = ctx.run_ui(input, |ui| {
            if let Some(f) = f.take() {
                f(ui.ctx());
            }
        });
        output.textures_delta.clear();
        output.viewport_output.get(&egui::ViewportId::ROOT).map(|v| v.commands.clone()).unwrap_or_default()
    }

    fn inner_sizes(commands: &[egui::ViewportCommand]) -> Vec<egui::Vec2> {
        commands
            .iter()
            .filter_map(|c| match c {
                egui::ViewportCommand::InnerSize(size) => Some(*size),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_maximized_editor_is_restored_before_resizing_and_maximized_again_after() {
        use egui::ViewportCommand as C;
        let ctx = egui::Context::default();
        let mut companion = Companion::new(false);
        let framing = Some(Rect { x: 0.0, y: 0.0, width: 300.0, height: 400.0 });
        let maximized = |v: &mut egui::ViewportInfo| {
            v.maximized = Some(true);
            v.inner_rect = Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1920.0, 996.0)));
        };
        let sent = commands(&ctx, maximized, |ctx| companion.enter(ctx, framing));
        let at = |c: &C| sent.iter().position(|s| s == c).unwrap_or_else(|| panic!("{c:?} not in {sent:?}"));
        let companion_size = egui::vec2(360.0, 480.0);
        assert!(at(&C::Maximized(false)) < at(&C::InnerSize(companion_size)), "{sent:?}");
        assert!(!sent.contains(&C::Fullscreen(false)), "it was not fullscreen");
        // Fitted again once the window reports it is no longer maximized
        // (the restore brings back its old size after the first fit).
        let monitor = |v: &mut egui::ViewportInfo| v.monitor_size = Some(egui::vec2(1536.0, 864.0));
        let still = |v: &mut egui::ViewportInfo| {
            maximized(v);
            monitor(v);
        };
        let sent = commands(&ctx, still, |ctx| companion.refit_when_settled(ctx, framing));
        assert!(inner_sizes(&sent).is_empty(), "still maximized: {sent:?}");
        // A fit in between (a size picked from the menu) keeps the refit due.
        commands(&ctx, still, |ctx| companion.fit(ctx, framing));
        let restored = |v: &mut egui::ViewportInfo| {
            monitor(v);
            v.maximized = Some(false);
        };
        let sent = commands(&ctx, restored, |ctx| companion.refit_when_settled(ctx, framing));
        assert_eq!(inner_sizes(&sent), [companion_size]);
        let sent = commands(&ctx, restored, |ctx| companion.refit_when_settled(ctx, framing));
        assert!(inner_sizes(&sent).is_empty(), "once");

        let sent = commands(&ctx, |_| {}, |ctx| companion.leave(ctx));
        let at = |c: &C| sent.iter().position(|s| s == c).unwrap_or_else(|| panic!("{c:?} not in {sent:?}"));
        // The screen-sized inner rect is not the editor's own size.
        assert!(at(&C::InnerSize(EDITOR_SIZE.into())) < at(&C::Maximized(true)), "{sent:?}");

        // Fullscreen likewise; a normal editor gets its own size back and
        // no maximize or fullscreen command.
        let full = |v: &mut egui::ViewportInfo| v.fullscreen = Some(true);
        let sent = commands(&ctx, full, |ctx| companion.enter(ctx, framing));
        assert!(sent.contains(&C::Fullscreen(false)) && !sent.contains(&C::Maximized(false)), "{sent:?}");
        let sent = commands(&ctx, |_| {}, |ctx| companion.leave(ctx));
        assert!(sent.contains(&C::Fullscreen(true)), "{sent:?}");
        let normal = |v: &mut egui::ViewportInfo| {
            v.maximized = Some(false);
            v.inner_rect = Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0)));
        };
        commands(&ctx, normal, |ctx| companion.enter(ctx, framing));
        let sent = commands(&ctx, |_| {}, |ctx| companion.leave(ctx));
        assert_eq!(inner_sizes(&sent), [egui::vec2(800.0, 600.0)]);
        assert!(!sent.iter().any(|c| matches!(c, C::Maximized(_) | C::Fullscreen(_))), "{sent:?}");
    }

    #[test]
    fn a_window_started_as_a_companion_is_refitted_once_the_monitor_is_known() {
        let ctx = egui::Context::default();
        let mut companion = Companion::new(true);
        companion.size = Size::Large;
        // Before the first frame (StudioApp::new): no monitor yet.
        let sent = commands(&ctx, |_| {}, |ctx| companion.fit(ctx, None));
        assert_eq!(inner_sizes(&sent), [egui::vec2(540.0, 720.0)]);
        let monitor = |v: &mut egui::ViewportInfo| v.monitor_size = Some(egui::vec2(1280.0, 720.0));
        let sent = commands(&ctx, monitor, |ctx| companion.refit_when_settled(ctx, None));
        assert_eq!(inner_sizes(&sent), [egui::vec2(504.0, 672.0)], "kept inside the monitor");
        let sent = commands(&ctx, monitor, |ctx| companion.refit_when_settled(ctx, None));
        assert!(inner_sizes(&sent).is_empty(), "only once");
    }
}

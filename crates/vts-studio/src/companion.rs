//! Desktop companion mode (docs/design/rig.md section 5): the window turns
//! into a transparent, borderless, always-on-top frame fitted to the puppet.
//! Dragging the puppet moves the window, right-click opens a menu (size,
//! back to the editor, quit) and Esc returns to the editor.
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
    /// The editor's inner size to restore on leaving.
    editor_size: Option<egui::Vec2>,
}

impl Companion {
    pub fn new(active: bool) -> Self {
        Self { active, size: Size::Medium, editor_size: None }
    }

    /// The root window's builder. The window is always transparent (see the
    /// module docs); with `active` it starts as a companion fitted to
    /// `framing` (the editor size without a model).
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

    /// A companion window's inner size: the framing at the chosen height,
    /// kept inside the monitor.
    fn window_size(&self, framing: Option<Rect>, monitor: Option<egui::Vec2>) -> [f32; 2] {
        let max = monitor.map(|m| [m.x - MONITOR_MARGIN, m.y - MONITOR_MARGIN]);
        match framing {
            Some(area) => fit_size(area, self.size.height(), max),
            None => [self.size.height() * 0.75, self.size.height()],
        }
    }

    /// Switches the window into companion mode.
    pub fn enter(&mut self, ctx: &egui::Context, framing: Option<Rect>) {
        if self.active {
            return;
        }
        // Wayland reports no inner rect; the content rect is the same size.
        self.editor_size = Some(ctx.input(|i| i.viewport().inner_rect).map_or(ctx.content_rect().size(), |r| r.size()));
        self.active = true;
        ctx.send_viewport_cmd(egui::ViewportCommand::Decorations(false));
        ctx.send_viewport_cmd(egui::ViewportCommand::WindowLevel(egui::WindowLevel::AlwaysOnTop));
        self.fit(ctx, framing);
    }

    /// Resizes the companion window to the puppet (after a resize request or
    /// a new model).
    pub fn fit(&self, ctx: &egui::Context, framing: Option<Rect>) {
        if !self.active {
            return;
        }
        let monitor = ctx.input(|i| i.viewport().monitor_size);
        let size = self.window_size(framing, monitor);
        ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(size.into()));
    }

    /// Switches the window back to the editor.
    pub fn leave(&mut self, ctx: &egui::Context) {
        if !self.active {
            return;
        }
        self.active = false;
        ctx.send_viewport_cmd(egui::ViewportCommand::WindowLevel(egui::WindowLevel::Normal));
        ctx.send_viewport_cmd(egui::ViewportCommand::Decorations(true));
        let size = self.editor_size.take().unwrap_or(EDITOR_SIZE.into());
        ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(size));
    }

    /// The input over the companion window's `response` (the whole window):
    /// a primary-button drag moves the window, a right-click opens the menu,
    /// Esc leaves.
    pub fn interact(&self, ui: &egui::Ui, response: &egui::Response) -> Option<Action> {
        if response.drag_started_by(egui::PointerButton::Primary) {
            ui.ctx().send_viewport_cmd(egui::ViewportCommand::StartDrag);
        }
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
        if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
            action = Some(Action::Leave);
        }
        action
    }
}

/// A hint drawn in an empty companion window, which would otherwise be
/// fully transparent and impossible to find.
pub fn empty_hint(ui: &egui::Ui, rect: egui::Rect) {
    let painter = ui.painter();
    let visuals = ui.visuals();
    painter.rect_filled(rect.shrink(8.0), 12.0, visuals.window_fill.gamma_multiply(0.9));
    for (line, dy) in [("Drop a .vts.json model here", -11.0), ("right-click for the menu", 11.0)] {
        let at = rect.center() + egui::vec2(0.0, dy);
        painter.text(at, egui::Align2::CENTER_CENTER, line, egui::FontId::proportional(16.0), visuals.text_color());
    }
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
}

//! The editor's side panel: open a model, parameter sliders by group,
//! physics outputs (read-only), idle motion, expressions, a lip-sync test
//! and mouse gaze (docs/design/rig.md section 5).

use eframe::egui;
use vts_engine::IdleChannels;

use crate::state::{LipSync, Loaded, Studio};

/// What the panel asked the app to do.
#[derive(Debug, Default)]
pub struct Actions {
    /// Show the file dialog (natively) or the browser's file picker.
    pub open: bool,
    /// Switch to desktop companion mode.
    pub companion: bool,
    /// Show the character creation wizard.
    pub wizard: bool,
}

/// Shows the panel's contents. `error` is the last load error, if any;
/// `loading` names a file the browser is still reading or fetching.
pub fn side_panel(ui: &mut egui::Ui, studio: &mut Studio, error: Option<&str>, loading: Option<&str>) -> Actions {
    let mut actions = Actions::default();
    ui.horizontal(|ui| {
        ui.heading("vts-studio");
        ui.weak(env!("CARGO_PKG_VERSION"));
    });
    ui.horizontal_wrapped(|ui| {
        let open_hint =
            if cfg!(target_arch = "wasm32") { "Open a .vts.json model" } else { "Open a .vts.json model (Ctrl+O)" };
        if ui.button("Open…").on_hover_text(open_hint).clicked() {
            actions.open = true;
        }
        if cfg!(not(target_arch = "wasm32"))
            && ui.button("Companion mode").on_hover_text("A transparent, always-on-top window (Esc returns)").clicked()
        {
            actions.companion = true;
        }
        if cfg!(not(target_arch = "wasm32"))
            && ui
                .button("Create a character…")
                .on_hover_text("The wizard: picture → layers → rig → persona → voice")
                .clicked()
        {
            actions.wizard = true;
        }
    });
    if let Some(name) = loading {
        ui.horizontal(|ui| {
            ui.spinner();
            ui.label(format!("Loading {name}…"));
        });
    }
    match &studio.loaded {
        Some(loaded) => {
            let model = loaded.puppet.rig().model();
            ui.label(egui::RichText::new(&model.name).strong()).on_hover_text(&loaded.source);
            ui.weak(format!(
                "{} parts · {} parameters · {} expressions",
                model.parts.len(),
                model.parameters.len(),
                model.expressions.len()
            ));
        }
        None => {
            ui.label("No model loaded.");
        }
    }
    ui.weak(if cfg!(target_arch = "wasm32") {
        "Drop a .vts.json file onto the page to open it."
    } else {
        "Drop a .vts.json file onto the window to open it."
    });
    if let Some(error) = error {
        ui.colored_label(ui.visuals().error_fg_color, error);
    }
    ui.separator();

    let Some(loaded) = &mut studio.loaded else {
        return actions;
    };
    egui::ScrollArea::vertical().auto_shrink([false; 2]).show(ui, |ui| {
        egui::CollapsingHeader::new("Parameters").default_open(true).show(ui, |ui| parameters(ui, loaded));
        if !loaded.physics_outputs.is_empty() {
            egui::CollapsingHeader::new("Physics outputs").default_open(true).show(ui, |ui| physics(ui, loaded));
        }
        egui::CollapsingHeader::new("Idle").default_open(true).show(ui, |ui| idle(ui, loaded));
        if !loaded.expressions.is_empty() {
            egui::CollapsingHeader::new("Expressions").default_open(true).show(ui, |ui| expressions(ui, loaded));
        }
        egui::CollapsingHeader::new("Lip-sync test").default_open(true).show(ui, |ui| {
            lip_sync(ui, &mut studio.lip_sync, &mut studio.mouth_open, &mut studio.talk_rate);
        });
        egui::CollapsingHeader::new("Gaze").default_open(true).show(ui, |ui| {
            let idle = loaded.puppet.idle_enabled() && loaded.puppet.idle_mut().channels().gaze;
            ui.checkbox(&mut studio.follow_mouse, "Follow mouse")
                .on_hover_text("The eyes and head look toward the pointer while it is over the window.");
            if studio.follow_mouse && !idle {
                ui.weak("Follow mouse drives the idle gaze: turn idle motion and its gaze channel on.");
            }
        });
    });
    actions
}

/// A slider per parameter, grouped; each drives the host's base value and
/// shows the live value (after idle, expressions, lip-sync and physics).
fn parameters(ui: &mut egui::Ui, loaded: &mut Loaded) {
    if ui.small_button("Reset to defaults").clicked() {
        loaded.puppet.base_mut().reset();
    }
    let groups = loaded.groups.clone();
    for (group, members) in groups {
        ui.label(egui::RichText::new(group.label()).strong());
        egui::Grid::new(("params", group.label())).num_columns(3).striped(true).show(ui, |ui| {
            for index in members {
                param_row(ui, loaded, index);
            }
        });
    }
}

fn param_row(ui: &mut egui::Ui, loaded: &mut Loaded, index: usize) {
    let info = loaded.puppet.base().info(index).clone();
    let label = ui.label(loaded.param_label(index)).on_hover_text(&info.id);
    let mut value = loaded.puppet.base().get(index);
    let slider = egui::Slider::new(&mut value, info.min..=info.max).show_value(true);
    if ui.add(slider).labelled_by(label.id).changed() {
        loaded.puppet.base_mut().set(index, value);
    }
    ui.weak(format!("{:+.2}", loaded.puppet.params().get(index))).on_hover_text("live value");
    ui.end_row();
}

fn physics(ui: &mut egui::Ui, loaded: &Loaded) {
    egui::Grid::new("physics").num_columns(2).striped(true).show(ui, |ui| {
        for &index in &loaded.physics_outputs {
            let info = loaded.puppet.base().info(index);
            let label = ui.label(loaded.param_label(index)).on_hover_text(&info.id);
            let mut value = loaded.puppet.params().get(index);
            let slider = egui::Slider::new(&mut value, info.min..=info.max).show_value(true);
            ui.add_enabled(false, slider).labelled_by(label.id);
            ui.end_row();
        }
    });
}

fn idle(ui: &mut egui::Ui, loaded: &mut Loaded) {
    let puppet = &mut loaded.puppet;
    let mut on = puppet.idle_enabled();
    if ui.checkbox(&mut on, "Idle motion").changed() {
        puppet.set_idle_enabled(on);
    }
    let mut channels = puppet.idle_mut().channels();
    let before = channels;
    ui.add_enabled_ui(on, |ui| {
        ui.horizontal_wrapped(|ui| {
            let IdleChannels { blink, breath, gaze, head, ambient } = &mut channels;
            ui.checkbox(blink, "blink");
            ui.checkbox(breath, "breath");
            ui.checkbox(gaze, "gaze");
            ui.checkbox(head, "head");
            ui.checkbox(ambient, "ambient");
        });
    });
    if channels != before {
        puppet.idle_mut().set_channels(channels);
    }
}

fn expressions(ui: &mut egui::Ui, loaded: &mut Loaded) {
    let current = loaded.puppet.expressions().current().map(str::to_owned);
    ui.horizontal_wrapped(|ui| {
        for (id, description) in &loaded.expressions {
            let button = ui.selectable_label(current.as_deref() == Some(id), id);
            let button = if description.is_empty() { button } else { button.on_hover_text(description) };
            if button.clicked() {
                loaded.puppet.play_expression(id);
            }
        }
        if ui.button("Stop").on_hover_text("Fade every expression out").clicked() {
            loaded.puppet.stop_expression();
        }
    });
}

fn lip_sync(ui: &mut egui::Ui, mode: &mut LipSync, open: &mut f32, rate: &mut f32) {
    if *mode == LipSync::Live {
        ui.weak("The conversation moves the mouth.");
        return;
    }
    ui.horizontal(|ui| {
        ui.radio_value(mode, LipSync::Off, "Off");
        ui.radio_value(mode, LipSync::Manual, "Slider");
        ui.radio_value(mode, LipSync::Talk, "Talk");
    });
    ui.add_enabled(*mode == LipSync::Manual, egui::Slider::new(open, 0.0..=1.0).text("mouth open"));
    ui.add_enabled(*mode == LipSync::Talk, egui::Slider::new(rate, 1.0..=10.0).text("syllables / s"));
}

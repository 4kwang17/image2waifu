//! What the wizard's jobs do off the UI thread: read and write a stage's
//! files through the project's [`Layout`] and prepare what its step shows.
//! The UI thread then records the result in the project and uploads the
//! textures ([`super::Open::apply`]).

use std::path::{Path, PathBuf};

use anyhow::Context as _;
use eframe::egui;
use serde_json::Value;
use vts_layers::LayerSet;
use vts_model::Model;
use vts_project::{Fingerprint, Fingerprints, Layout, RigSettings, Stage, import_layers, output};

use super::images::{self, THUMB_SIDE, VIEW_SIDE};
use super::jobs::Progress;

/// A job's result.
pub enum Done {
    /// The picture, and the new one to record if it was just chosen.
    Picture { record: Option<PictureRecord>, view: PictureData },
    /// The layers, and the new ones to record if they were just imported.
    Layers { record: Option<LayersRecord>, view: LayersData },
    /// The model, and the new one to record if it was just rigged.
    Model { record: Option<RigRecord>, model: Box<Model>, view: RigData },
}

pub struct PictureRecord {
    pub name: String,
    pub fingerprints: Fingerprints,
    pub note: String,
}

pub struct LayersRecord {
    pub fingerprints: Fingerprints,
    pub note: String,
    /// The folder imported from, for the next redo.
    pub source: String,
    pub width: u32,
}

pub struct RigRecord {
    pub fingerprints: Fingerprints,
    pub note: String,
    /// The settings it was rigged with.
    pub settings: RigSettings,
}

/// The picture, ready for a texture.
pub struct PictureData {
    pub image: egui::ColorImage,
    pub size: [u32; 2],
    pub bytes: u64,
    pub fingerprint: Fingerprint,
}

/// The layer set, ready for textures.
pub struct LayersData {
    pub canvas: [u32; 2],
    pub layers: Vec<LayerData>,
    pub notes: Notes,
    /// Required roles the set lacks.
    pub missing: Vec<String>,
    pub fingerprint: Fingerprint,
}

pub struct LayerData {
    pub role: String,
    pub image: egui::ColorImage,
    pub thumb: egui::ColorImage,
}

/// What the See-through mapping reported (`mapping.json`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Notes {
    /// Whether the layers came from a mapping at all.
    pub mapped: bool,
    pub merged: Vec<String>,
    pub skipped: Vec<String>,
    pub dropped: Vec<String>,
    pub cleaned: Vec<String>,
}

/// The rig report (`model.rig.json`), as the rig step shows it.
#[derive(Debug, Clone, PartialEq)]
pub struct RigData {
    pub warnings: Vec<String>,
    pub folds: Vec<String>,
    pub fold_poses: u64,
    pub dropped: Vec<String>,
    pub measurements: Vec<(String, f64)>,
    pub parts: usize,
    pub pages: Vec<String>,
    pub fingerprint: Fingerprint,
}

impl Default for RigData {
    fn default() -> Self {
        Self {
            warnings: Vec::new(),
            folds: Vec::new(),
            fold_poses: 0,
            dropped: Vec::new(),
            measurements: Vec::new(),
            parts: 0,
            pages: Vec::new(),
            fingerprint: Fingerprint::of(&[]),
        }
    }
}

/// The fingerprint of `stage`'s files now, which a view is tagged with.
fn fingerprint(layout: &Layout, stage: Stage, picture: Option<&str>) -> anyhow::Result<Fingerprint> {
    let fingerprints = layout.fingerprints(stage, picture)?.with_context(|| format!("the project has no {stage}"))?;
    fingerprints.get(output::FILES).copied().context("no file fingerprint")
}

fn decode(path: &Path) -> anyhow::Result<image::RgbaImage> {
    let reader = image::ImageReader::open(path)
        .and_then(|r| r.with_guessed_format())
        .with_context(|| format!("cannot open {}", path.display()))?;
    Ok(reader.decode().with_context(|| format!("cannot decode {}", path.display()))?.to_rgba8())
}

fn picture_data(path: &Path, fingerprint: Fingerprint) -> anyhow::Result<PictureData> {
    let image = decode(path)?;
    let bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    Ok(PictureData {
        size: [image.width(), image.height()],
        image: images::color_image(&image, 1600),
        bytes,
        fingerprint,
    })
}

/// Checks that `source` decodes as a picture, copies it into the project
/// and prepares it for display.
pub fn choose_picture(layout: &Layout, source: &Path, progress: &Progress) -> anyhow::Result<Done> {
    progress.line(format!("reading {}", source.display()));
    decode(source)?;
    let (name, fingerprints) = layout.write_picture(source)?;
    let fingerprint = fingerprints[output::FILES];
    let view = picture_data(&layout.picture(&name), fingerprint)?;
    let note = format!("from {}", source.display());
    Ok(Done::Picture { record: Some(PictureRecord { name, fingerprints, note }), view })
}

/// The project's picture, for display.
pub fn load_picture(layout: &Layout, name: &str) -> anyhow::Result<Done> {
    let fingerprint = fingerprint(layout, Stage::Picture, Some(name))?;
    Ok(Done::Picture { record: None, view: picture_data(&layout.picture(name), fingerprint)? })
}

/// Imports layers from `source` (See-through output or a layer set), maps
/// them at canvas `width` and writes them into the project.
pub fn import(layout: &Layout, source: &Path, width: u32, progress: &Progress) -> anyhow::Result<Done> {
    progress.line(format!("reading {}", source.display()));
    let imported = import_layers(source, width)?;
    progress.line(match imported.mapping {
        Some(_) => format!("mapped the See-through output in {}", imported.from.display()),
        None => format!("read the layer set in {}", imported.from.display()),
    });
    progress.line(format!("writing {} layers", imported.set.len()));
    let fingerprints = layout.write_layers(&imported.set, imported.mapping.as_deref())?;
    let notes = imported.mapping.as_deref().map(notes_from_json).unwrap_or_default();
    let view = layers_data(&imported.set, notes, fingerprints[output::FILES], progress);
    let note = format!("imported from {}", imported.from.display());
    let record = LayersRecord { fingerprints, note, source: source.display().to_string(), width };
    Ok(Done::Layers { record: Some(record), view })
}

/// Runs the layer split command on the picture, then imports what it wrote.
pub fn split(layout: &Layout, command: &str, picture: &Path, width: u32, progress: &Progress) -> anyhow::Result<Done> {
    let out = seethrough_dir(layout);
    super::command::run(command, picture, &out, layout.root(), progress)?;
    let found = vts_project::find_seethrough_output(&out)?.with_context(|| {
        format!("the command wrote no See-through output (face.png, eyewhite.png) in {}", out.display())
    })?;
    import(layout, &found, width, progress)
}

/// Where the layer split command writes: `<project>/seethrough`.
pub fn seethrough_dir(layout: &Layout) -> PathBuf {
    layout.root().join("seethrough")
}

/// The project's layers, for display.
pub fn load_layers(layout: &Layout, progress: &Progress) -> anyhow::Result<Done> {
    let fingerprint = fingerprint(layout, Stage::Layers, None)?;
    let set = LayerSet::load_dir(&layout.layers_dir())?;
    let notes = std::fs::read_to_string(layout.mapping()).map(|t| notes_from_json(&t)).unwrap_or_default();
    Ok(Done::Layers { record: None, view: layers_data(&set, notes, fingerprint, progress) })
}

fn layers_data(set: &LayerSet, notes: Notes, fingerprint: Fingerprint, progress: &Progress) -> LayersData {
    progress.line("preparing the layer previews");
    let layers = set
        .iter()
        .map(|(role, image)| LayerData {
            role: role.to_string(),
            image: images::color_image(image, VIEW_SIDE),
            thumb: images::color_image(&images::crop_to_content(image), THUMB_SIDE),
        })
        .collect();
    let missing = set.missing_required().iter().map(ToString::to_string).collect();
    LayersData { canvas: [set.width(), set.height()], layers, notes, missing, fingerprint }
}

/// Rigs the project's layers with `settings` (the model named `name`)
/// and writes the model and its report.
pub fn rig(layout: &Layout, name: String, settings: RigSettings, progress: &Progress) -> anyhow::Result<Done> {
    progress.line("reading the layers");
    let set = LayerSet::load_dir(&layout.layers_dir())?;
    #[allow(clippy::needless_update, reason = "options the rigger adds later keep their defaults")]
    let options = vts_rig::Options {
        name,
        texture_scale: settings.texture_scale,
        check_folds: settings.check_folds,
        ..vts_rig::Options::default()
    };
    progress.line(if options.check_folds { "rigging, with the fold check" } else { "rigging" });
    let rigged = vts_rig::rig(&set, &options)?;
    progress.line("writing the model");
    let report = serde_json::to_string_pretty(&rigged.report).context("cannot write the rig report")?;
    let fingerprints = layout.write_model(&rigged.model, &report)?;
    let view = RigData { fingerprint: fingerprints[output::FILES], ..report_from_json(&report) };
    let note = format!(
        "texture scale {}{}",
        settings.texture_scale,
        if settings.check_folds { "" } else { ", no fold check" }
    );
    let record = RigRecord { fingerprints, note, settings };
    Ok(Done::Model { record: Some(record), model: Box::new(rigged.model), view })
}

/// The project's model and its report, for display.
pub fn load_model(layout: &Layout) -> anyhow::Result<Done> {
    let fingerprint = fingerprint(layout, Stage::Rig, None)?;
    let model = Model::load(&layout.model())?;
    let report = std::fs::read_to_string(layout.rig_report()).map(|t| report_from_json(&t)).unwrap_or_default();
    Ok(Done::Model { record: None, model: Box::new(model), view: RigData { fingerprint, ..report } })
}

fn strings(value: &Value, key: &str) -> Vec<String> {
    value[key].as_array().map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_owned)).collect()).unwrap_or_default()
}

/// The notes in a See-through mapping report (`mapping.json`).
pub fn notes_from_json(text: &str) -> Notes {
    let Ok(value) = serde_json::from_str::<Value>(text) else {
        return Notes::default();
    };
    let merged = value["merged"]
        .as_object()
        .map(|roles| {
            roles
                .iter()
                .map(|(role, tags)| {
                    let tags: Vec<&str> = tags.as_array().into_iter().flatten().filter_map(Value::as_str).collect();
                    format!("{role}: {}", tags.join(", "))
                })
                .collect()
        })
        .unwrap_or_default();
    Notes {
        mapped: true,
        merged,
        skipped: strings(&value, "skipped"),
        dropped: strings(&value, "dropped"),
        cleaned: strings(&value, "cleaned"),
    }
}

/// The parts of a rig report (`model.rig.json`) the rig step shows.
pub fn report_from_json(text: &str) -> RigData {
    let Ok(value) = serde_json::from_str::<Value>(text) else {
        return RigData::default();
    };
    let measurements = value["measurements"]
        .as_object()
        .map(|m| m.iter().filter_map(|(k, v)| Some((k.clone(), v.as_f64()?))).collect())
        .unwrap_or_default();
    let pages = value["pages"]
        .as_array()
        .map(|pages| {
            pages.iter().filter_map(|p| Some(format!("{}×{}", p.get(0)?.as_u64()?, p.get(1)?.as_u64()?))).collect()
        })
        .unwrap_or_default();
    RigData {
        warnings: strings(&value, "warnings"),
        folds: strings(&value, "folds"),
        fold_poses: value["fold_poses"].as_u64().unwrap_or(0),
        dropped: strings(&value, "dropped"),
        measurements,
        parts: value["parts"].as_array().map_or(0, Vec::len),
        pages,
        ..RigData::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapping_notes_are_read_from_the_report() {
        let notes = notes_from_json(
            r#"{"merged": {"body": ["neck", "topwear"]}, "skipped": ["tail"], "dropped": ["headwear: an island"],
                "cleaned": ["nose: re-derived"], "crop": [0, 0, 1, 1]}"#,
        );
        assert!(notes.mapped);
        assert_eq!(notes.merged, ["body: neck, topwear"]);
        assert_eq!((notes.skipped.len(), notes.dropped.len(), notes.cleaned.len()), (1, 1, 1));
        assert_eq!(notes_from_json("not json"), Notes::default());
    }

    #[test]
    fn the_rig_report_is_read_for_the_step() {
        let report = report_from_json(
            r#"{"measurements": {"hh": 190.5}, "parts": [{"id": "face"}, {"id": "mouth"}], "pages": [[2048, 1024]],
                "warps": [], "dropped": ["arm_L: absent"], "warnings": ["nose: big"], "fold_poses": 600, "folds": []}"#,
        );
        assert_eq!(report.measurements, [("hh".to_owned(), 190.5)]);
        assert_eq!((report.parts, report.pages.clone(), report.fold_poses), (2, vec!["2048×1024".to_owned()], 600));
        assert_eq!((report.warnings.len(), report.dropped.len(), report.folds.len()), (1, 1, 0));
    }
}

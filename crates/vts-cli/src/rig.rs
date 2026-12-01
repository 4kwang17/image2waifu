use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::Args;
use vts_layers::LayerSet;

#[derive(Args)]
pub struct RigArgs {
    /// Directory holding `<role>.png` layers.
    layers: PathBuf,
    /// Model file to write (`.vts.json`); the rig report goes beside it as
    /// `<name>.rig.json`.
    #[arg(short, long, value_name = "MODEL")]
    out: PathBuf,
    /// The model's display name. Default: the model file's name without
    /// `.vts.json`.
    #[arg(long)]
    name: Option<String>,
    /// Texture resolution relative to the layers, in (0, 1], e.g. 0.5 for a
    /// lighter web build; positions are unchanged.
    #[arg(long, default_value_t = 1.0, value_name = "SCALE")]
    texture_scale: f32,
}

pub fn run(args: &RigArgs) -> Result<()> {
    let set = LayerSet::load_dir(&args.layers)?;
    let options = vts_rig::Options {
        name: args.name.clone().unwrap_or_else(|| model_stem(&args.out).to_owned()),
        texture_scale: args.texture_scale,
        ..vts_rig::Options::default()
    };
    let rigged = vts_rig::rig(&set, &options).with_context(|| format!("cannot rig {}", args.layers.display()))?;
    let model = &rigged.model;
    model.save(&args.out)?;
    let report = report_path(&args.out);
    let json = serde_json::to_string_pretty(&rigged.report).context("cannot serialize the rig report")?;
    fs::write(&report, json).with_context(|| format!("cannot write {}", report.display()))?;
    print!("{}", rigged.report);
    println!(
        "{} parts, {} parameters, {} deformers → {} (report: {})",
        model.parts.len(),
        model.parameters.len(),
        model.deformers.len(),
        args.out.display(),
        report.display()
    );
    Ok(())
}

/// A model file's name without `.vts.json` (or `.json`): `out/mika.vts.json` → `mika`.
fn model_stem(model: &Path) -> &str {
    let name = model.file_name().and_then(|n| n.to_str()).unwrap_or("character");
    name.strip_suffix(".vts.json").or_else(|| name.strip_suffix(".json")).unwrap_or(name)
}

/// The report file beside a model: `out/mika.vts.json` → `out/mika.rig.json`,
/// so models written to one directory keep their own reports.
fn report_path(model: &Path) -> PathBuf {
    model.with_file_name(format!("{}.rig.json", model_stem(model)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_report_sits_beside_the_model() {
        assert_eq!(report_path(Path::new("out/mika.vts.json")), PathBuf::from("out/mika.rig.json"));
        assert_eq!(report_path(Path::new("mika-web.vts.json")), PathBuf::from("mika-web.rig.json"));
        assert_eq!(report_path(Path::new("out/mika.json")), PathBuf::from("out/mika.rig.json"));
        assert_eq!(report_path(Path::new("mika")), PathBuf::from("mika.rig.json"));
    }

    #[test]
    fn the_model_is_named_after_its_file() {
        assert_eq!(model_stem(Path::new("out/silver.vts.json")), "silver");
        assert_eq!(model_stem(Path::new("mika-web.json")), "mika-web");
        assert_eq!(model_stem(Path::new("..")), "character");
    }
}

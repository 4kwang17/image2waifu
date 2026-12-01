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
}

pub fn run(args: &RigArgs) -> Result<()> {
    let set = LayerSet::load_dir(&args.layers)?;
    let rigged = vts_rig::rig(&set, &vts_rig::Options::default())
        .with_context(|| format!("cannot rig {}", args.layers.display()))?;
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

/// The report file beside a model: `out/mika.vts.json` → `out/mika.rig.json`,
/// so models written to one directory keep their own reports.
fn report_path(model: &Path) -> PathBuf {
    let name = model.file_name().unwrap_or_default().to_string_lossy();
    let stem = name.strip_suffix(".vts.json").or_else(|| name.strip_suffix(".json")).unwrap_or(&name);
    model.with_file_name(format!("{stem}.rig.json"))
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
}

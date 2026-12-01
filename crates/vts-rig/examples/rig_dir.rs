//! Rigs a layer directory and writes the model and its report, like
//! `vts rig`, without the CLI: `cargo run -p vts-rig --release --example
//! rig_dir -- <layers-dir> <out.vts.json> [texture-scale]`.

use std::error::Error;
use std::path::{Path, PathBuf};

use vts_layers::LayerSet;
use vts_rig::Options;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [layers, out, rest @ ..] = args.as_slice() else {
        return Err("usage: rig_dir <layers-dir> <out.vts.json> [texture-scale]".into());
    };
    let texture_scale = rest.first().map(|s| s.parse()).transpose()?.unwrap_or(1.0);
    let set = LayerSet::load_dir(Path::new(layers))?;
    let out = PathBuf::from(out);
    let name = out.file_name().and_then(|n| n.to_str()).and_then(|n| n.split('.').next()).unwrap_or("character");
    let options = Options { name: name.to_owned(), texture_scale, ..Options::default() };
    let rigged = vts_rig::rig(&set, &options)?;
    rigged.model.save(&out)?;
    let stem = out.file_name().and_then(|n| n.to_str()).unwrap_or("model");
    let stem = stem.strip_suffix(".vts.json").unwrap_or(stem);
    let report = out.with_file_name(format!("{stem}.rig.json"));
    std::fs::write(&report, serde_json::to_string_pretty(&rigged.report)?)?;
    print!("{}", rigged.report);
    let model = &rigged.model;
    println!(
        "{} parts, {} parameters, {} deformers -> {} (report: {})",
        model.parts.len(),
        model.parameters.len(),
        model.deformers.len(),
        out.display(),
        report.display()
    );
    Ok(())
}

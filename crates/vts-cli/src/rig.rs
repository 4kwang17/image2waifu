use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Args;
use vts_layers::LayerSet;

#[derive(Args)]
pub struct RigArgs {
    /// Directory holding `<role>.png` layers.
    layers: PathBuf,
    /// Model file to write (`.vts.json`).
    #[arg(short, long, value_name = "MODEL")]
    out: PathBuf,
}

pub fn run(args: &RigArgs) -> Result<()> {
    let set = LayerSet::load_dir(&args.layers)?;
    let model = vts_rig::rig(&set, &vts_rig::Options::default())
        .with_context(|| format!("cannot rig {}", args.layers.display()))?;
    model.save(&args.out)?;
    println!(
        "{} parts, {} parameters, {} deformers → {}",
        model.parts.len(),
        model.parameters.len(),
        model.deformers.len(),
        args.out.display()
    );
    Ok(())
}

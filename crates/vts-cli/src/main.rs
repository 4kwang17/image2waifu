use std::fs;
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use vts_layers::{LayerSet, seethrough};

/// vtuber-studio: turn one character picture into a VTuber.
#[derive(Parser)]
#[command(name = "vts", version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Work with layer sets: role-named PNG layers on one canvas.
    #[command(subcommand)]
    Layers(LayersCommand),
}

#[derive(Subcommand)]
enum LayersCommand {
    /// Map a See-through output directory onto a bust-cropped layer set.
    ///
    /// Writes `<role>.png` layers, `preview.png` and `mapping.json` into OUT.
    FromSeethrough {
        /// See-through per-image output directory (holds face.png, irides.png, ...).
        src: PathBuf,
        /// Directory for the layer set.
        out: PathBuf,
        /// Output canvas width in pixels.
        #[arg(long, default_value_t = seethrough::DEFAULT_WIDTH)]
        width: u32,
    },
    /// Check a layer set directory and write its flattened `preview.png`.
    Check {
        /// Directory holding `<role>.png` layers.
        dir: PathBuf,
    },
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Layers(LayersCommand::FromSeethrough { src, out, width }) => {
            let (set, report) = seethrough::map_dir(&src, seethrough::Options { width })?;
            set.save_dir(&out)?;
            save_preview(&set, &out)?;
            let json = serde_json::to_string_pretty(&report)?;
            let report_path = out.join("mapping.json");
            fs::write(&report_path, json).with_context(|| format!("cannot write {}", report_path.display()))?;
            println!("{} layers, {}x{} px → {}", set.len(), set.width(), set.height(), out.display());
            println!("roles:   {}", report.roles.join(" "));
            if !report.skipped.is_empty() {
                println!("skipped: {}", report.skipped.join(", "));
            }
        }
        Command::Layers(LayersCommand::Check { dir }) => {
            let set = LayerSet::load_dir(&dir)?;
            save_preview(&set, &dir)?;
            let roles: Vec<String> = set.iter().map(|(r, _)| r.to_string()).collect();
            println!("{} layers, {}x{} px: {}", set.len(), set.width(), set.height(), roles.join(" "));
            let missing = set.missing_required();
            if missing.is_empty() {
                println!("ready to rig");
            } else {
                let names: Vec<String> = missing.iter().map(ToString::to_string).collect();
                anyhow::bail!("missing required roles: {}", names.join(", "));
            }
        }
    }
    Ok(())
}

fn save_preview(set: &LayerSet, dir: &std::path::Path) -> Result<()> {
    let path = dir.join("preview.png");
    set.flatten().save(&path).with_context(|| format!("cannot write {}", path.display()))
}

mod layers;
mod render;
mod rig;

use anyhow::Result;
use clap::{Parser, Subcommand};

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
    Layers(layers::LayersCommand),
    /// Auto-rig a layer set into a model file.
    Rig(rig::RigArgs),
    /// Render a model to a PNG, optionally posed with parameter values.
    Render(render::RenderArgs),
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Layers(cmd) => layers::run(cmd),
        Command::Rig(args) => rig::run(&args),
        Command::Render(args) => render::run(&args),
    }
}

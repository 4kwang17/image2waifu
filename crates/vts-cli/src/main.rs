mod layers;
mod persona;
mod project;
mod render;
mod rig;
mod voice;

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
    /// Character cards: draft one from a picture with a vision LLM, refine
    /// it, chat with it.
    Persona(persona::PersonaArgs),
    /// Voices: design one from a description, then say anything in it.
    Voice(voice::VoiceArgs),
    /// Character projects: every stage of one character in a folder.
    Project(project::ProjectArgs),
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Layers(cmd) => layers::run(cmd),
        Command::Rig(args) => rig::run(&args),
        Command::Render(args) => render::run(&args),
        Command::Persona(args) => persona::run(args),
        Command::Voice(args) => voice::run(args),
        Command::Project(args) => project::run(args),
    }
}

mod layers;
mod listen;
mod persona;
mod project;
mod render;
mod rig;
mod serve;
mod talk;
mod voice;

use anyhow::Result;
use clap::{Parser, Subcommand};

/// image2waifu: turn one character picture into a VTuber.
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
    /// Speech recognition: transcribe a WAV file or listen to the
    /// microphone (Korean and Japanese, Whisper).
    Listen(listen::ListenArgs),
    /// Talk to a character project: typed or spoken turns, her replies
    /// spoken to the speakers or into a WAV file.
    Talk(Box<talk::TalkArgs>),
    /// The app in your browser: make a character from one picture, step
    /// by step, and talk to it.
    Serve(serve::ServeArgs),
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Layers(cmd) => layers::run(cmd),
        Command::Rig(args) => rig::run(&args),
        Command::Render(args) => render::run(&args),
        Command::Persona(args) => persona::run(args),
        Command::Voice(args) => voice::run(args),
        Command::Project(args) => project::run(args),
        Command::Listen(args) => listen::run(args),
        Command::Talk(args) => talk::run(*args),
        Command::Serve(args) => serve::run(&args),
    }
}

#[cfg(test)]
mod tests {
    use clap::CommandFactory as _;

    use super::*;

    #[test]
    fn the_command_line_is_consistent() {
        Cli::command().debug_assert();
    }

    #[test]
    fn talk_and_listen_parse() {
        let cli = Cli::try_parse_from([
            "vts",
            "talk",
            "--project",
            "p",
            "--listen",
            "ptt",
            "--hear",
            "q.wav",
            "--say",
            "hi",
            "--out",
            "o.wav",
            "--stt-device",
            "cpu",
            "--voice-device",
            "cpu",
            "--base",
            "0.6b",
            "--lang",
            "ja",
            "--timeline",
            "t.tsv",
        ])
        .unwrap();
        assert!(matches!(cli.command, Command::Talk(_)));
        assert!(Cli::try_parse_from(["vts", "talk", "--project", "p", "--listen", "loud"]).is_err());
        assert!(Cli::try_parse_from(["vts", "talk", "--project", "p", "--out", "o.wav", "--volume", "0.2"]).is_err());
        let cli = Cli::try_parse_from(["vts", "listen", "q.wav", "--lang", "ko", "--reference", "안녕"]).unwrap();
        assert!(matches!(cli.command, Command::Listen(_)));
        assert!(
            Cli::try_parse_from(["vts", "listen", "q.wav", "--ptt"]).is_err(),
            "push-to-talk is for the microphone"
        );
        assert!(Cli::try_parse_from(["vts", "listen", "--reference", "x"]).is_err(), "a reference needs a file");
    }
}

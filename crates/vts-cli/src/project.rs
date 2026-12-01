//! `vts project`: drive a character project folder (`docs/design/app.md`
//! section 2) from the command line, the same stages the wizard runs:
//! picture → layers → rig, picture → persona → voice. Each command records
//! its result in `project.json`; `approve` marks a result checked, which
//! the next stage needs before it runs.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::{Args, Subcommand};
use vts_persona::{Card, DraftHints};
use vts_project::{PersonaOutput, ProjectDir, Stage, VOICE_CLIP, VoiceOutput, format_time, import_layers};

use crate::persona::{self, EndpointArgs};
use crate::voice::{self, Base, ModelArgs};

#[derive(Args)]
pub struct ProjectArgs {
    #[command(subcommand)]
    command: ProjectCommand,
}

#[derive(Subcommand)]
enum ProjectCommand {
    /// Create a project in DIR (a new or empty folder).
    New { dir: PathBuf, name: String },
    /// Show where every stage stands.
    Status { dir: PathBuf },
    /// Use a picture (PNG, JPEG or WebP) as the character's picture.
    Picture { dir: PathBuf, picture: PathBuf },
    /// Import See-through output or a layer folder as the layers.
    Layers {
        dir: PathBuf,
        source: PathBuf,
        /// Canvas width for See-through output (default: the project's).
        #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
        width: Option<u32>,
    },
    /// Rig the layers with the project's rig settings.
    Rig { dir: PathBuf },
    /// Draft the character card from the picture with a vision LLM, with the
    /// feedback left since the last draft; or take a card you have.
    Persona {
        dir: PathBuf,
        /// Use this card (`.persona.json`) instead of drafting one.
        #[arg(long, value_name = "CARD")]
        card: Option<PathBuf>,
        /// ko or ja: the character's usual language.
        #[arg(long, default_value = "ko", value_name = "LANG")]
        lang: String,
        #[command(flatten)]
        endpoint: EndpointArgs,
    },
    /// Design the voice from the persona's voice description, with the
    /// card's first example line as the sample, and prepare it for a Base
    /// model.
    Voice {
        dir: PathBuf,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// The sample sentence (default: the card's first example line).
        #[arg(long)]
        text: Option<String>,
        /// ko or ja (default: the card's language).
        #[arg(long, value_name = "LANG")]
        lang: Option<String>,
        #[arg(long, value_enum, default_value = "0.6b")]
        base: Base,
        #[command(flatten)]
        models: ModelArgs,
    },
    /// Approve a stage's result (or keep a stale one as it is).
    Approve { dir: PathBuf, stage: Stage },
    /// Leave feedback on a stage for its next run.
    Feedback { dir: PathBuf, stage: Stage, text: String },
}

pub fn run(args: ProjectArgs) -> Result<()> {
    let project = match args.command {
        ProjectCommand::New { dir, name } => {
            let project = ProjectDir::create(&dir, &name)?;
            println!("created {name} in {}", dir.display());
            project
        }
        ProjectCommand::Status { dir } => open(&dir)?,
        ProjectCommand::Picture { dir, picture } => {
            // A file that is not a picture is refused before it is copied in.
            image::ImageReader::open(&picture)
                .and_then(|reader| reader.with_guessed_format())
                .with_context(|| format!("cannot read {}", picture.display()))?
                .decode()
                .with_context(|| format!("{} is not a picture this app can read", picture.display()))?;
            let mut project = open(&dir)?;
            project.set_picture(&picture)?;
            project
        }
        ProjectCommand::Layers { dir, source, width } => {
            let mut project = open(&dir)?;
            project.project().can_run(Stage::Layers)?;
            let width = width.unwrap_or(project.project().settings.layers.width);
            let imported = import_layers(&source, width)?;
            let note = format!("imported from {}", project.layout().note_name(&imported.from));
            project.set_layers(&imported.set, imported.mapping.as_deref(), &note)?;
            // Inside the project: relative to it, so it can move; else absolute,
            // not relative to wherever this command ran.
            let source = project.layout().source_text(&source);
            project.update_settings(|s| {
                s.layers.width = width;
                s.layers.source = Some(source);
            })?;
            project
        }
        ProjectCommand::Rig { dir } => {
            let mut project = open(&dir)?;
            project.project().can_run(Stage::Rig)?;
            let settings = project.project().settings.rig.clone();
            let options = vts_rig::Options {
                name: project.project().model_name().to_owned(),
                texture_scale: settings.texture_scale,
                check_folds: settings.check_folds,
            };
            let rigged = vts_rig::rig(&project.load_layers()?, &options)?;
            print!("{}", rigged.report);
            let report = serde_json::to_string_pretty(&rigged.report)?;
            project.set_model(&rigged.model, &report, &format!("texture scale {}", settings.texture_scale))?;
            project
        }
        ProjectCommand::Persona { dir, card, lang, endpoint } => {
            let mut project = open(&dir)?;
            let input = project.persona_input()?;
            let (card, note) = match card {
                Some(path) => (Card::load(&path)?, format!("from {}", path.display())),
                None => {
                    let client = persona::client(&endpoint, true)?;
                    let hints = DraftHints {
                        name: Some(input.name.clone()),
                        vibe: (!input.feedback.is_empty()).then(|| input.feedback.join("; ")),
                        language: Some(persona::language(&lang)?),
                    };
                    let scratch = dir.join("persona.draft.json");
                    let card =
                        persona::draft_card(&client, &input.picture, &hints, vts_persona::DEFAULT_MAX_SIDE, &scratch)?;
                    std::fs::remove_file(&scratch).with_context(|| format!("cannot remove {}", scratch.display()))?;
                    (card, format!("drafted by {}", client.endpoint().model))
                }
            };
            project.set_persona(&persona_output(&card)?, &note)?;
            project
        }
        ProjectCommand::Voice { dir, seed, text, lang, base, models } => {
            let mut project = open(&dir)?;
            let input = project.voice_input()?;
            let card = persona::load_for_use(&input.card)?;
            let language = match lang {
                Some(code) => persona::language(&code)?,
                None => card.default_language,
            };
            let mut request = voice::from_card(&card, language, text)?;
            // The project's description is what the persona step approved,
            // with the feedback on the last voice added, as the wizard does.
            request.description = design_description(&input.voice_description, &input.feedback);
            let name = card.name.romanized.clone();
            // Designed aside, so a failure on the way (a missing checkpoint,
            // memory) leaves the project's voice as it was; it is written
            // in only once both files are made.
            let staging = Staging::new(&dir)?;
            let profile_path = staging.dir.join("voice.json");
            voice::design(&models, &request, &name, seed, Some(base), &profile_path)?;
            let profile = std::fs::read(&profile_path)?;
            let clip_path = staging.dir.join(VOICE_CLIP);
            let clip = std::fs::read(&clip_path).with_context(|| format!("cannot read {}", clip_path.display()))?;
            let note = format!("designed with seed {seed} from \"{}\"", request.text);
            project.set_voice(&VoiceOutput { profile, clip: Some(clip) }, &note)?;
            project
        }
        ProjectCommand::Approve { dir, stage } => {
            let mut project = open(&dir)?;
            project.approve(stage)?;
            project
        }
        ProjectCommand::Feedback { dir, stage, text } => {
            let mut project = open(&dir)?;
            project.feedback(stage, &text)?;
            project
        }
    };
    print_status(&project);
    Ok(())
}

/// The voice description a design starts from: the persona's, with the
/// feedback left on the last voice added (in English, for the model).
fn design_description(description: &str, feedback: &[String]) -> String {
    if feedback.is_empty() {
        description.trim().to_owned()
    } else {
        format!("{} {}", description.trim_end(), feedback.join(" "))
    }
}

/// A folder inside the project that a design writes into first, removed
/// with what is left in it when done.
struct Staging {
    dir: PathBuf,
}

impl Staging {
    fn new(project: &Path) -> Result<Self> {
        let dir = project.join(format!(".voice-design-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).with_context(|| format!("cannot create {}", dir.display()))?;
        Ok(Self { dir })
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// What the persona step writes for `card`: the card and its voice
/// description.
pub fn persona_output(card: &Card) -> Result<PersonaOutput> {
    let mut json = card.to_json()?;
    json.push('\n');
    Ok(PersonaOutput { card: json.into_bytes(), voice_description: card.voice.instruction() })
}

/// Opens the project and records files changed since it was saved; a card
/// edited by hand brings its voice description along.
fn open(root: &Path) -> Result<ProjectDir> {
    let mut project =
        ProjectDir::open(root).with_context(|| format!("cannot open the project in {}", root.display()))?;
    let mut changed = project.sync()?;
    let description = std::fs::read(project.layout().persona())
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .and_then(|value| Card::from_value_unchecked(value).ok())
        .map(|card| card.voice.instruction());
    if let Some(description) = description
        && project.fix_voice_description(&description)?
        && !changed.contains(&Stage::Persona)
    {
        changed.push(Stage::Persona);
    }
    for stage in changed {
        println!("{stage}: files changed outside the app");
    }
    Ok(project)
}

fn print_status(dir: &ProjectDir) {
    let project = dir.project();
    println!("{} ({})", project.name, dir.root().display());
    for stage in Stage::ALL {
        let record = project.record(stage);
        let when = record.output.as_ref().map(|o| format_time(o.at)).unwrap_or_default();
        println!("  {:<8} {:<9} {when}", stage.name(), project.status(stage).label());
        for reason in project.stale_reasons(stage) {
            println!("           stale: {reason}");
        }
    }
    match project.next_stage() {
        Some(next) => println!("next: {next}"),
        None => println!("every stage is approved"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_design_takes_the_feedback_on_the_last_voice() {
        assert_eq!(design_description(" a bright voice ", &[]), "a bright voice");
        let feedback = ["lower".to_owned(), "calmer, please".to_owned()];
        assert_eq!(design_description("a bright voice\n", &feedback), "a bright voice lower calmer, please");
    }

    /// A design writes into a folder of its own in the project, gone
    /// afterwards whether the design succeeded or not.
    #[test]
    fn a_design_is_staged_beside_the_voice() {
        let project = std::env::temp_dir().join(format!("vts-cli-staging-{}", std::process::id()));
        std::fs::create_dir_all(&project).unwrap();
        std::fs::write(project.join("voice.wav"), b"approved").unwrap();
        {
            let staging = Staging::new(&project).unwrap();
            assert!(staging.dir.starts_with(&project) && staging.dir != project);
            std::fs::write(staging.dir.join("voice.wav"), b"half a design").unwrap();
        }
        let left: Vec<_> = std::fs::read_dir(&project).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(left, ["voice.wav"]);
        assert_eq!(std::fs::read(project.join("voice.wav")).unwrap(), b"approved");
        std::fs::remove_dir_all(&project).unwrap();
    }

    #[test]
    fn a_card_becomes_the_persona_output() {
        let card = Card::from_json(include_str!("../../vts-persona/tests/data/card_ko.json")).unwrap();
        let output = persona_output(&card).unwrap();
        assert_eq!(output.voice_description, card.voice.instruction());
        assert_eq!(Card::from_slice(&output.card).unwrap(), card);
        assert!(output.card.ends_with(b"}\n"));
    }
}

//! Drives a character project from the command line, for manual runs and
//! for preparing the projects the wizard's screenshots open:
//!
//! ```text
//! cargo run -p vts-project --example project -- new      <DIR> <NAME>
//! cargo run -p vts-project --example project -- status   <DIR>
//! cargo run -p vts-project --example project -- picture  <DIR> <IMAGE>
//! cargo run -p vts-project --example project -- layers   <DIR> <SEE-THROUGH OR LAYER FOLDER> [WIDTH]
//! cargo run -p vts-project --example project -- rig      <DIR>
//! cargo run -p vts-project --example project -- approve  <DIR> <STAGE>
//! cargo run -p vts-project --example project -- feedback <DIR> <STAGE> <TEXT>
//! ```
//!
//! `vts project` (crates/vts-cli) does all of this and the persona and
//! voice stages too; this example needs no LLM or voice models.

use std::path::{Path, PathBuf};

use anyhow::{Context as _, bail};
use vts_project::{ProjectDir, Stage, format_time, import_layers};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [command, dir, rest @ ..] = args.as_slice() else {
        bail!("usage: project <new|status|picture|layers|rig|approve|feedback> <DIR> [ARGS]");
    };
    let root = PathBuf::from(dir);
    let mut project = match (command.as_str(), rest) {
        ("new", [name]) => {
            let project = ProjectDir::create(&root, name)?;
            println!("created {name} in {}", root.display());
            print_status(&project);
            return Ok(());
        }
        _ => open(&root)?,
    };
    match (command.as_str(), rest) {
        ("status", []) => {}
        ("picture", [image]) => project.set_picture(Path::new(image))?,
        ("layers", [source]) | ("layers", [source, _]) => {
            let width = match rest {
                [_, w] => w.parse().ok().filter(|w| *w > 0).context("WIDTH is a number of pixels, at least 1")?,
                _ => project.project().settings.layers.width,
            };
            let imported = import_layers(Path::new(source), width)?;
            let note = format!("imported from {}", project.layout().note_name(&imported.from));
            project.set_layers(&imported.set, imported.mapping.as_deref(), &note)?;
            let source = project.layout().source_text(Path::new(source));
            project.update_settings(|s| {
                s.layers.width = width;
                s.layers.source = Some(source);
            })?;
        }
        ("rig", []) => {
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
        }
        ("approve", [stage]) => project.approve(stage.parse().map_err(anyhow::Error::msg)?)?,
        ("feedback", [stage, text]) => project.feedback(stage.parse().map_err(anyhow::Error::msg)?, text)?,
        _ => bail!("unknown command or wrong arguments: {}", args.join(" ")),
    }
    print_status(&project);
    Ok(())
}

/// Opens the project and records files changed since it was saved.
fn open(root: &Path) -> anyhow::Result<ProjectDir> {
    let mut project = ProjectDir::open(root)?;
    for stage in project.sync()? {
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
    if let Some(next) = project.next_stage() {
        println!("next: {next}");
    }
}

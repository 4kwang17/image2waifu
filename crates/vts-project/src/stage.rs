//! The pipeline's stages, what each one reads from the others, and the
//! review status of a stage's result.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// Names of the outputs a stage records fingerprints for.
pub mod output {
    /// The stage's files (every stage has this one).
    pub const FILES: &str = "files";
    /// The persona's voice description, which the voice step designs from.
    pub const VOICE_DESCRIPTION: &str = "voice_description";
}

/// A stage of the pipeline, each with one result the user checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    /// The source picture.
    Picture,
    /// The picture split into role-named layers.
    Layers,
    /// The rigged model.
    Rig,
    /// The character card.
    Persona,
    /// The voice profile.
    Voice,
}

/// One stage's dependency: an output of another stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Input {
    pub stage: Stage,
    /// The output's name ([`output`]).
    pub output: &'static str,
}

impl Input {
    /// The key a stage's record stores this input's fingerprint under:
    /// `"picture.files"`, `"persona.voice_description"`.
    pub fn key(self) -> String {
        format!("{}.{}", self.stage.name(), self.output)
    }
}

impl Stage {
    /// Every stage, each after the stages it reads from.
    pub const ALL: [Stage; 5] = [Stage::Picture, Stage::Layers, Stage::Rig, Stage::Persona, Stage::Voice];

    /// The name in `project.json` and on the command line.
    pub fn name(self) -> &'static str {
        match self {
            Stage::Picture => "picture",
            Stage::Layers => "layers",
            Stage::Rig => "rig",
            Stage::Persona => "persona",
            Stage::Voice => "voice",
        }
    }

    /// The name shown to the user.
    pub fn label(self) -> &'static str {
        match self {
            Stage::Picture => "Picture",
            Stage::Layers => "Layers",
            Stage::Rig => "Rig",
            Stage::Persona => "Persona",
            Stage::Voice => "Voice",
        }
    }

    /// What this stage is built from: picture → layers → rig, picture →
    /// persona, and the persona's voice description → voice. The voice
    /// reads only the description, so a persona redrafted with the same
    /// description keeps its voice.
    pub fn inputs(self) -> &'static [Input] {
        use output::{FILES, VOICE_DESCRIPTION};
        match self {
            Stage::Picture => &[],
            Stage::Layers => &[Input { stage: Stage::Picture, output: FILES }],
            Stage::Rig => &[Input { stage: Stage::Layers, output: FILES }],
            Stage::Persona => &[Input { stage: Stage::Picture, output: FILES }],
            Stage::Voice => &[Input { stage: Stage::Persona, output: VOICE_DESCRIPTION }],
        }
    }

    /// The outputs this stage records fingerprints for.
    pub fn outputs(self) -> &'static [&'static str] {
        match self {
            Stage::Persona => &[output::FILES, output::VOICE_DESCRIPTION],
            _ => &[output::FILES],
        }
    }

    /// Every stage built, directly or not, from this one, in [`Stage::ALL`]
    /// order.
    pub fn downstream(self) -> Vec<Stage> {
        let mut found = vec![self];
        for stage in Stage::ALL {
            if stage.inputs().iter().any(|input| found.contains(&input.stage)) && !found.contains(&stage) {
                found.push(stage);
            }
        }
        found.retain(|&s| s != self);
        found
    }
}

impl fmt::Display for Stage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for Stage {
    type Err = String;

    /// A [`Stage::name`], ignoring case.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Stage::ALL.into_iter().find(|stage| stage.name().eq_ignore_ascii_case(s.trim())).ok_or_else(|| {
            let names: Vec<&str> = Stage::ALL.iter().map(|s| s.name()).collect();
            format!("unknown stage {s:?}; the stages are {}", names.join(", "))
        })
    }
}

/// Where a stage's result stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// No result yet.
    Pending,
    /// A result waits for the user's check.
    Ready,
    /// The user approved this result, and what it was built from is
    /// unchanged.
    Approved,
    /// A result exists, but something it was built from has changed, has
    /// gone, or is itself out of date: redo it, or keep it as it is.
    Stale,
}

impl Status {
    pub fn label(self) -> &'static str {
        match self {
            Status::Pending => "pending",
            Status::Ready => "ready",
            Status::Approved => "approved",
            Status::Stale => "stale",
        }
    }
}

impl fmt::Display for Status {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_stage_comes_after_what_it_reads() {
        for (i, stage) in Stage::ALL.iter().enumerate() {
            for input in stage.inputs() {
                let at = Stage::ALL.iter().position(|s| *s == input.stage).unwrap();
                assert!(at < i, "{stage} reads {} which comes later", input.stage);
                assert!(input.stage.outputs().contains(&input.output), "{stage} reads an output {input:?} lacks");
            }
        }
    }

    #[test]
    fn downstream_is_transitive() {
        use Stage::*;
        assert_eq!(Picture.downstream(), [Layers, Rig, Persona, Voice]);
        assert_eq!(Layers.downstream(), [Rig]);
        assert_eq!(Rig.downstream(), []);
        assert_eq!(Persona.downstream(), [Voice]);
        assert_eq!(Voice.downstream(), []);
    }

    #[test]
    fn names_round_trip() {
        for stage in Stage::ALL {
            assert_eq!(stage.name().parse::<Stage>(), Ok(stage));
            assert_eq!(serde_json::to_string(&stage).unwrap(), format!("\"{stage}\""));
        }
        assert_eq!(" Rig ".parse::<Stage>(), Ok(Stage::Rig));
        assert!("finish".parse::<Stage>().unwrap_err().contains("picture, layers, rig, persona, voice"));
        assert_eq!(
            Input { stage: Stage::Persona, output: output::VOICE_DESCRIPTION }.key(),
            "persona.voice_description"
        );
    }
}

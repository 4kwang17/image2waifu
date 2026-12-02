//! A character project opened for talking: its card, its voice and its
//! model, read from a vts-project folder without changing it.

use std::path::{Path, PathBuf};

use vts_persona::Card;
use vts_project::{ProjectDir, Stage, Status};
use vts_voice::VoiceProfile;

use crate::LiveError;
use crate::backend::{TtsFactory, VoiceSettings, VoiceTts};

/// What a conversation needs from a character project.
#[derive(Debug, Clone)]
pub struct Character {
    pub root: PathBuf,
    /// The project's name.
    pub name: String,
    pub card: Card,
    /// The rigged model (`model.vts.json`), if the project has one.
    pub model: Option<PathBuf>,
    /// The voice profile (its clip beside it in the project).
    pub voice: Option<VoiceProfile>,
    /// What is missing or waits for the user's check, to show.
    pub notes: Vec<String>,
}

impl Character {
    /// Reads the project at `dir`. The card is required; a missing model
    /// or voice is a note (the conversation then runs without a puppet, or
    /// as text). Stages not approved are noted too.
    pub fn open(dir: &Path) -> Result<Self, LiveError> {
        let project = ProjectDir::open(dir).map_err(|e| LiveError::Project(e.to_string()))?;
        let layout = project.layout();
        let mut notes = Vec::new();
        for stage in [Stage::Rig, Stage::Persona, Stage::Voice] {
            match project.project().status(stage) {
                Status::Approved => {}
                Status::Pending => notes.push(format!("the {} stage has no result yet", stage.label().to_lowercase())),
                status => notes.push(format!(
                    "the {} is {} (not approved)",
                    stage.label().to_lowercase(),
                    format!("{status:?}").to_lowercase()
                )),
            }
        }
        // Read to use, not to judge: an approved card keeps working when a
        // later version adds a rule it breaks (docs/design/persona.md 1.2).
        let card = Card::load_unchecked(&layout.persona())
            .map_err(|e| LiveError::Project(format!("the character card: {e}")))?;
        let issues = card.issues();
        if !issues.is_empty() {
            notes.push(format!("the card breaks {} of its rules (first: {})", issues.len(), issues[0]));
        }
        let model = Some(layout.model()).filter(|p| p.is_file());
        let voice = match VoiceProfile::load(layout.voice()) {
            Ok(voice) => Some(voice),
            Err(e) => {
                if layout.voice().exists() {
                    notes.push(format!("the voice cannot be read: {e}"));
                }
                None
            }
        };
        Ok(Self { root: dir.to_owned(), name: project.project().name.clone(), card, model, voice, notes })
    }

    /// A factory for the TTS worker that loads this character's voice.
    pub fn voice_factory(&self, settings: VoiceSettings) -> Option<TtsFactory> {
        let voice = self.voice.clone()?;
        Some(VoiceTts::factory(voice, &self.root, settings))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sample_project_opens_with_card_model_and_voice() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../workspace/out/integrate/projects/silver");
        if !dir.join("project.json").is_file() {
            return eprintln!("skipped: no sample project at {}", dir.display());
        }
        let character = Character::open(&dir).unwrap();
        assert!(character.model.is_some());
        assert!(character.voice.is_some());
        assert!(!character.card.name.ko.is_empty());
        assert!(character.notes.iter().all(|n| n.starts_with("the card breaks")), "{:?}", character.notes);
        assert!(Character::open(&dir.join("layers")).is_err(), "not a project");
    }
}

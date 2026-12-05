//! What the server keeps between requests: the user's settings, the one
//! running job, the loaded voice model, what the machine was found to
//! have, and the things a page waits on that are not a character's files
//! yet (a draft still breaking rules, lines said to try a voice).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::detect::{self, Readiness};
use crate::guard::Guard;
use crate::jobs::Jobs;
use crate::library::Library;
use crate::local::{self, LocalLlm};
use crate::settings::Settings;
use crate::stages::{Llm, Take, VoiceCache};
use crate::talk::Talks;

/// How long a look at the machine is good for.
const READINESS_AGE: Duration = Duration::from_secs(20);

/// The lines said to try a voice that are kept, per character.
const TAKES_KEPT: usize = 4;

/// A drafted card that still breaks rules: not the character's persona
/// until the user finishes it.
#[derive(Debug, Clone, PartialEq)]
pub struct Unfinished {
    pub value: Value,
    pub issues: Vec<String>,
}

pub struct App {
    pub guard: Guard,
    settings: Mutex<Settings>,
    pub jobs: Jobs,
    pub voice: VoiceCache,
    /// Where the player's files are, when they were found.
    pub player: Option<PathBuf>,
    readiness: Mutex<Option<(Instant, Arc<Readiness>)>>,
    drafts: Mutex<HashMap<String, Unfinished>>,
    takes: Mutex<HashMap<String, Vec<Arc<Take>>>>,
    pub talks: Talks,
    /// The language model the app runs itself, when the settings ask.
    pub local: LocalLlm,
    /// What a first look at the machine set up without being asked, to
    /// tell the user once.
    pub adopted: Mutex<Vec<String>>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

impl App {
    pub fn new(port: u16, settings: Settings, player: Option<&Path>) -> Self {
        Self {
            guard: Guard::new(port),
            settings: Mutex::new(settings),
            jobs: Jobs::default(),
            voice: VoiceCache::default(),
            player: detect::player_dir(player),
            readiness: Mutex::new(None),
            drafts: Mutex::default(),
            takes: Mutex::default(),
            talks: Talks::default(),
            local: LocalLlm::default(),
            adopted: Mutex::default(),
        }
    }

    /// The settings as they are now.
    pub fn settings(&self) -> Settings {
        lock(&self.settings).clone()
    }

    /// Changes the settings and saves them; what the machine has is
    /// looked at again afterwards.
    pub fn update_settings(&self, change: impl FnOnce(&mut Settings)) -> anyhow::Result<()> {
        let mut settings = lock(&self.settings);
        change(&mut settings);
        let saved = settings.save();
        drop(settings);
        *lock(&self.readiness) = None;
        saved
    }

    pub fn library(&self) -> Library {
        let settings = lock(&self.settings);
        Library { dir: settings.characters_dir(), others: settings.other_characters.clone() }
    }

    /// The LLM server the settings choose, with its key: for a model the
    /// app runs itself, where it answers (nowhere until it is ready).
    pub fn llm(&self) -> Llm {
        let settings = self.settings();
        if settings.llm.is_local() {
            return match self.local.status() {
                local::Status::Ready { model, base_url } => Llm { base_url, model, key: None },
                _ => Llm { base_url: String::new(), model: String::new(), key: None },
            };
        }
        Llm {
            base_url: settings.llm.base_url.clone(),
            model: settings.llm.model.clone(),
            key: detect::api_key(&settings),
        }
    }

    /// Starts the model the settings choose to run on this computer,
    /// unless it runs already.
    pub fn start_local(&self) -> Result<(), String> {
        let settings = self.settings();
        let model = local::Model::parse(&settings.llm.local_model)?;
        let program = detect::llama_server(&settings)?;
        // The model needs the room the app's own voice model takes on the
        // graphics card; the voice is loaded again when it next speaks.
        if !matches!(self.local.status(), local::Status::Starting { .. } | local::Status::Ready { .. })
            && !self.talks.active()
        {
            crate::stages::unload_voice(&self.voice);
        }
        self.local.start(&program, &model).map_err(|error| format!("{error:#}"))
    }

    /// The LLM server for a job: a model the app runs is started if it
    /// is not running and waited for, with `progress` saying how far.
    pub fn llm_when_ready(&self, progress: &crate::jobs::Progress) -> anyhow::Result<Llm> {
        if self.settings().llm.is_local() {
            self.start_local().map_err(anyhow::Error::msg)?;
            self.local.wait_ready(progress)?;
        }
        Ok(self.llm())
    }

    /// What the machine has; looked at again when the last look is old or
    /// `fresh` is asked. A first look takes over an LLM server it finds
    /// when none is chosen, and a model when the chosen server has one
    /// that reads pictures.
    pub fn readiness(&self, fresh: bool) -> Arc<Readiness> {
        if !fresh
            && let Some((at, readiness)) = &*lock(&self.readiness)
            && at.elapsed() < READINESS_AGE
        {
            return self.with_local(readiness.clone());
        }
        let mut readiness = detect::readiness(&self.settings());
        if self.adopt(&readiness) {
            readiness = detect::readiness(&self.settings());
        }
        let readiness = Arc::new(readiness);
        *lock(&self.readiness) = Some((Instant::now(), readiness.clone()));
        self.with_local(readiness)
    }

    /// `readiness` with how the model the app runs is now: it changes
    /// faster than a look at the machine is kept.
    fn with_local(&self, readiness: Arc<Readiness>) -> Arc<Readiness> {
        let settings = self.settings();
        if !settings.llm.is_local() {
            return readiness;
        }
        let llm = match self.local.status() {
            local::Status::Ready { model, .. } => Ok(vec![model]),
            local::Status::Starting { model, .. } => Err(format!("{model} is starting")),
            local::Status::Failed { why, .. } => Err(why),
            local::Status::Stopped => Err("the model is not started".to_owned()),
        };
        Arc::new(Readiness { llm: Some(llm), ..(*readiness).clone() })
    }

    /// Takes over what a look found for settings the user has not made;
    /// whether anything changed.
    fn adopt(&self, readiness: &Readiness) -> bool {
        let settings = self.settings();
        if settings.llm.is_local() {
            return false;
        }
        let mut notes = Vec::new();
        let mut llm = settings.llm.clone();
        if llm.base_url.trim().is_empty()
            && let Some(server) = readiness.servers.iter().find(|s| !s.models.is_empty())
        {
            llm.base_url = server.base_url.clone();
            llm.model = detect::suggested_model(&server.models).cloned().unwrap_or_default();
            notes.push(format!("Found {} at {} and chose its model {}.", server.name, server.base_url, llm.model));
        } else if llm.model.trim().is_empty()
            && let Some(Ok(models)) = &readiness.llm
            && let Some(model) = detect::suggested_model(models)
        {
            llm.model = model.clone();
            notes.push(format!("Chose the model {model} on your LLM server."));
        }
        if notes.is_empty() {
            return false;
        }
        let _ = self.update_settings(|s| s.llm = llm);
        lock(&self.adopted).extend(notes);
        true
    }

    /// The draft of `character`'s card that waits to be finished.
    pub fn draft(&self, character: &str) -> Option<Unfinished> {
        lock(&self.drafts).get(character).cloned()
    }

    pub fn set_draft(&self, character: &str, draft: Option<Unfinished>) {
        let mut drafts = lock(&self.drafts);
        match draft {
            Some(draft) => drafts.insert(character.to_owned(), draft),
            None => drafts.remove(character),
        };
    }

    /// The lines said to try `character`'s voice, the newest first.
    pub fn takes(&self, character: &str) -> Vec<Arc<Take>> {
        lock(&self.takes).get(character).cloned().unwrap_or_default()
    }

    pub fn add_take(&self, character: &str, take: Take) {
        let mut takes = lock(&self.takes);
        let list = takes.entry(character.to_owned()).or_default();
        list.insert(0, Arc::new(take));
        list.truncate(TAKES_KEPT);
    }

    /// Forgets the lines said with a voice that is being replaced.
    pub fn clear_takes(&self, character: &str) {
        lock(&self.takes).remove(character);
    }
}

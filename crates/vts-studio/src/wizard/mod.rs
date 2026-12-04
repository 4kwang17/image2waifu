//! The character creation wizard (native only; `docs/design/app.md`
//! section 3): picture → layers → rig → persona → voice → finish, over a
//! `vts-project` folder. Each step shows its result and lets the user
//! approve it, adjust and redo it, or leave feedback; a redo runs only that
//! step, and the project marks what was built from it stale.
//!
//! - `work`: what jobs do off the UI thread; `jobs`: the threads.
//! - `start`, `picture`, `layers`, `rig`, `persona`, `voice` and `finish`:
//!   one panel each, drawn from an [`Open`] project; panels ask for work
//!   through [`Intent`]s, which [`Wizard::execute`] carries out.
//! - `common`: the step bar, status chips, feedback and history.
//! - `card`: the character card editor; `audio`: playing clips.
//! - `command`: the layer split command; `config`: per-user settings;
//!   `images`: textures.

mod audio;
mod card;
mod command;
mod common;
pub(crate) mod config;
mod finish;
mod images;
mod jobs;
mod layers;
mod persona;
mod picture;
mod rig;
mod start;
mod voice;
mod work;

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Duration;

use anyhow::Context as _;
use eframe::egui;
use vts_project::{DirError, Fingerprint, Fingerprints, ProjectDir, RigSettings, Stage, Staged, output};

use crate::poses::Preview;
use crate::state::Studio;
use config::{Config, LlmSettings};
use jobs::Job;
use vts_persona::llm::ApiKey;
use vts_voice::Checkpoint;
use work::{Done, LayersData, LlmEndpoint, Notes, RigData, Take, VoiceCache, VoiceData};

/// A wizard step: one per stage, then the finish.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Step {
    Picture,
    Layers,
    Rig,
    Persona,
    Voice,
    Finish,
}

impl Step {
    pub const ALL: [Step; 6] = [Step::Picture, Step::Layers, Step::Rig, Step::Persona, Step::Voice, Step::Finish];

    /// The stage this step shows; `None` for the finish.
    pub fn stage(self) -> Option<Stage> {
        match self {
            Step::Picture => Some(Stage::Picture),
            Step::Layers => Some(Stage::Layers),
            Step::Rig => Some(Stage::Rig),
            Step::Persona => Some(Stage::Persona),
            Step::Voice => Some(Stage::Voice),
            Step::Finish => None,
        }
    }

    fn of(stage: Stage) -> Step {
        match stage {
            Stage::Picture => Step::Picture,
            Stage::Layers => Step::Layers,
            Stage::Rig => Step::Rig,
            Stage::Persona => Step::Persona,
            Stage::Voice => Step::Voice,
        }
    }

    pub fn label(self) -> &'static str {
        self.stage().map_or("Finish", Stage::label)
    }
}

impl FromStr for Step {
    type Err = String;

    /// A stage name or `finish`, ignoring case.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        if text.trim().eq_ignore_ascii_case("finish") {
            return Ok(Step::Finish);
        }
        text.parse::<Stage>().map(Step::of).map_err(|e| format!("{e}, or finish"))
    }
}

/// What the app should do after a wizard frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    Stay,
    /// Show the viewer with the project's model.
    Viewer,
    /// Show the project's model in companion mode.
    Companion,
}

/// Something a panel asked for, carried out after the frame's panels are
/// drawn.
#[derive(Debug, Clone, PartialEq)]
enum Intent {
    Go(Step),
    /// Start screen: create the project named in the form.
    NewProject,
    OpenProjectDialog,
    OpenProject(PathBuf),
    CloseProject,
    ChoosePicture,
    UsePicture(PathBuf),
    ChooseLayerFolder,
    ImportLayers(PathBuf),
    /// Import the layers again from the folder they last came from.
    ImportAgain,
    RunLayerCommand,
    /// Save the edited layer command to the user's settings.
    SaveCommand,
    Rig,
    /// Save the LLM server settings to the user's settings.
    SaveLlmSettings,
    ListModels,
    DraftCard,
    /// Have the LLM rewrite one part of the card from feedback.
    RewriteCard,
    /// Save the edited card as the persona's result.
    SaveCard,
    DiscardCard,
    DesignVoice,
    /// Say the drafted line in the voice.
    Say,
    /// Play (or stop) a clip: the voice's, or a take.
    Play(u64),
    /// Run the voice models there from now on (saved in the user's
    /// settings).
    SetVoiceDevice(vts_voice::DeviceChoice),
    /// Stop the running job.
    Stop,
    Approve(Stage),
    /// Save `project.json`.
    Save,
    /// Record the feedback draft of a stage; and redo the stage with it.
    Feedback {
        stage: Stage,
        redo: bool,
    },
    Viewer,
    Companion,
    /// Back to the viewer, whatever it shows.
    Leave,
}

/// A message in the wizard's status bar.
#[derive(Debug, Clone, PartialEq)]
struct Message {
    text: String,
    error: bool,
}

/// The wizard: the start screen, or an open project.
pub struct Wizard {
    config: Config,
    project: Option<Open>,
    start: start::Form,
    checker: Option<egui::TextureHandle>,
    message: Option<Message>,
    /// Jobs told to stop whose results are no longer wanted: the running
    /// job of a project that was closed, or an LLM request given up on.
    /// Nothing they make is written; another project opens only once the
    /// ones holding a model or a command have ended.
    draining: Vec<Job<Done>>,
}

/// An open project and what its steps show.
struct Open {
    dir: ProjectDir,
    step: Step,
    /// The running job, if any: one at a time.
    job: Option<Job<Done>>,
    /// The view the running job loads (its step and the fingerprint of the
    /// files), when it is a load rather than a redo.
    loading: Option<(Step, Option<Fingerprint>)>,
    picture: Option<PictureView>,
    layers: Option<LayersView>,
    rig: Option<RigData>,
    /// The project model the studio runs, as (its fingerprint, the studio's
    /// generation): the rig and finish steps show it.
    shown_model: Option<(Fingerprint, u64)>,
    preview: Preview,
    /// The persona's voice description, read once per result.
    voice_text: Option<(Fingerprint, String)>,
    persona: PersonaView,
    voice: VoiceView,
    player: audio::Player,
    drafts: Drafts,
    /// Views that failed to load, not retried until their files change.
    failed: HashSet<(Step, Option<Fingerprint>)>,
    /// The inputs of the stage the running job makes a result of, as they
    /// were when it started: a result made from other inputs is refused.
    made_from: Option<Fingerprints>,
    /// Whether the running job rewrites a part of the card (whose request
    /// is cleared once it is done).
    rewriting: bool,
}

/// Text and settings being edited, applied on the next run.
struct Drafts {
    feedback: [String; 5],
    rig: RigSettings,
    layer_width: u32,
    command: String,
    /// The layer split command as the user's settings have it.
    saved_command: String,
    llm: LlmSettings,
    /// A key typed in this session (never saved).
    api_key: String,
    /// The server (host and port) the typed key is for: it was first used
    /// with it or saved with it. It is never sent anywhere else.
    api_key_host: Option<String>,
    persona: PersonaDrafts,
    voice: VoiceDrafts,
}

/// What the persona step drafts and rewrites with.
struct PersonaDrafts {
    name: String,
    vibe: String,
    language: vts_persona::Language,
    rewrite_path: String,
    rewrite_feedback: String,
}

/// What the voice step designs and says.
struct VoiceDrafts {
    /// Whether the sentences were filled in from the card.
    filled: bool,
    sample: String,
    language: vts_persona::Language,
    seed: u64,
    base: Checkpoint,
    /// Where the voice models run.
    device: vts_voice::DeviceChoice,
    say: String,
    say_language: voice::SayLanguage,
}

/// The card the persona step shows.
#[derive(Default)]
struct PersonaView {
    editor: Option<card::Editor>,
    /// The models the server listed.
    models: Vec<String>,
}

/// The voice the voice step plays, and what it said since.
struct VoiceView {
    data: Option<Box<VoiceData>>,
    takes: Vec<Take>,
    /// The Base model, kept loaded between takes.
    cache: VoiceCache,
    /// Which checkpoints are in the Hugging Face cache.
    checkpoints: Vec<(Checkpoint, bool)>,
    /// The GPU "auto" runs on (`None`: the CPU), found when the voice step
    /// is first shown.
    gpu: Option<Option<String>>,
}

struct PictureView {
    texture: egui::TextureHandle,
    size: [u32; 2],
    bytes: u64,
    fingerprint: Fingerprint,
}

struct LayersView {
    canvas: [u32; 2],
    layers: Vec<LayerView>,
    notes: Notes,
    missing: Vec<String>,
    fingerprint: Fingerprint,
}

struct LayerView {
    role: String,
    texture: egui::TextureHandle,
    thumb: egui::TextureHandle,
    visible: bool,
}

impl Default for Wizard {
    fn default() -> Self {
        Self::new()
    }
}

impl Wizard {
    /// The wizard on its start screen, with the user's settings.
    pub fn new() -> Self {
        Self::with_config(Config::load())
    }

    fn with_config(config: Config) -> Self {
        let message = config.problem.clone().map(|text| Message { text, error: true });
        Self { config, project: None, start: start::Form::default(), checker: None, message, draining: Vec::new() }
    }

    /// Opens the project in `dir` at its first step not approved yet,
    /// noticing files changed since it was saved.
    pub fn open(&mut self, dir: &Path) -> anyhow::Result<()> {
        if let Some(running) = self.project.as_ref().and_then(Open::busy_with) {
            anyhow::bail!("wait for {running} to finish before opening another project");
        }
        self.poll_draining();
        if let Some(job) = self.draining.iter().find(|job| !job.is_abandonable()) {
            anyhow::bail!("wait for {} to stop (it was running when the project closed)", job.label());
        }
        let mut project = ProjectDir::open(dir)?;
        let changed = sync_disk(&mut project)?;
        let step = project.project().next_stage().map_or(Step::Finish, Step::of);
        let drafts = Drafts {
            feedback: Default::default(),
            rig: project.project().settings.rig.clone(),
            layer_width: project.project().settings.layers.width,
            command: self.config.layer_command.clone(),
            saved_command: self.config.layer_command.clone(),
            llm: self.config.llm.clone(),
            api_key: self.config.session_key.0.clone(),
            api_key_host: (!self.config.session_key.0.is_empty()).then(|| server(&self.config.llm.base_url)),
            persona: PersonaDrafts {
                name: project.project().name.clone(),
                vibe: String::new(),
                language: vts_persona::Language::Korean,
                rewrite_path: String::new(),
                rewrite_feedback: String::new(),
            },
            voice: VoiceDrafts {
                filled: false,
                sample: String::new(),
                language: vts_persona::Language::Korean,
                seed: 0,
                base: Checkpoint::Base0_6B,
                device: self.config.voice_device(),
                say: String::new(),
                say_language: voice::SayLanguage::Japanese,
            },
        };
        let checkpoints = [Checkpoint::VoiceDesign1_7B, Checkpoint::Base0_6B, Checkpoint::Base1_7B]
            .map(|c| (c, c.locate().is_ok()))
            .to_vec();
        self.project = Some(Open {
            dir: project,
            step,
            job: None,
            loading: None,
            picture: None,
            layers: None,
            rig: None,
            shown_model: None,
            preview: Preview::default(),
            voice_text: None,
            persona: PersonaView::default(),
            voice: VoiceView { data: None, takes: Vec::new(), cache: VoiceCache::default(), checkpoints, gpu: None },
            player: audio::Player::default(),
            drafts,
            failed: HashSet::new(),
            made_from: None,
            rewriting: false,
        });
        self.message = (!changed.is_empty()).then(|| {
            let names: Vec<&str> = changed.iter().map(|s| s.label()).collect();
            Message { text: format!("Changed outside the app since last time: {}", names.join(", ")), error: false }
        });
        self.config.remember(dir);
        if let Err(error) = self.config.save() {
            log::warn!("cannot save the wizard settings: {error:#}");
        }
        Ok(())
    }

    /// Shows `step` of the open project.
    pub fn go(&mut self, step: Step) {
        if let Some(open) = &mut self.project {
            open.step = step;
        }
    }

    /// Whether the studio runs the model the wizard posed (the rig and
    /// finish steps), which the viewer then takes over.
    pub fn posed(&self, studio: &Studio) -> bool {
        self.project.as_ref().is_some_and(|open| open.model_shown(studio))
    }

    /// Whether background work is running (or about to: a step whose view
    /// still has to load counts once its job starts), or stopping.
    pub fn busy(&self) -> bool {
        self.project.as_ref().is_some_and(|open| open.job.is_some()) || !self.draining.is_empty()
    }

    /// Forgets the stopped jobs that have ended.
    fn poll_draining(&mut self) {
        self.draining.retain(|job| job.poll().is_none());
    }

    /// Before the app exits: the running job is told to stop (a layer split
    /// command with its whole process group), and the jobs stopping are
    /// waited for a few seconds, so nothing the wizard started outlives
    /// the app.
    pub fn shutdown(&mut self) {
        let mut stopping = std::mem::take(&mut self.draining);
        if let Some(job) = self.project.as_mut().and_then(|open| open.job.take()) {
            stopping.push(job);
        }
        for job in &stopping {
            job.cancel();
        }
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        for job in stopping.iter().filter(|job| !job.is_abandonable()) {
            if job.wait(deadline.saturating_duration_since(std::time::Instant::now())).is_none() {
                log::warn!("{} did not stop before the app closed", job.label());
            }
        }
    }

    /// One frame of the wizard over the whole of `ui`.
    pub fn ui(&mut self, ui: &mut egui::Ui, frame: &eframe::Frame, studio: &mut Studio) -> Action {
        let ctx = ui.ctx().clone();
        let checker = self.checker.get_or_insert_with(|| images::checker_texture(&ctx)).clone();
        self.poll_draining();
        if let Some(open) = &mut self.project {
            if let Some(message) = open.poll(&ctx, frame, studio) {
                self.message = Some(message);
            }
            open.load_views(&ctx, studio.loaded.as_ref().map(|l| l.generation));
        }
        let mut intents = self.dropped_files(&ctx);

        egui::Panel::top("wizard-steps").show(ui, |ui| {
            ui.add_space(4.0);
            common::top_bar(ui, self.project.as_ref(), &mut intents);
            ui.add_space(2.0);
        });
        egui::Panel::bottom("wizard-status").show(ui, |ui| {
            common::status_bar(ui, self.project.as_ref(), &self.draining, self.message.as_ref(), &mut intents);
        });
        match &mut self.project {
            Some(open) => {
                // The controls keep the panel's width: a row wider than it
                // scrolls sideways instead of widening the panel over the
                // middle's room (the card editor, the puppet).
                let side = egui::Panel::right("wizard-side").default_size(380.0).min_size(320.0).max_size(640.0);
                side.show(ui, |ui| {
                    egui::ScrollArea::both().auto_shrink([false; 2]).show(ui, |ui| {
                        open.side(ui, &mut intents);
                    });
                });
                egui::CentralPanel::default().show(ui, |ui| open.central(ui, &checker, studio, &mut intents));
            }
            None => {
                egui::CentralPanel::default().show(ui, |ui| {
                    start::show(ui, &mut self.start, &self.config, &mut intents);
                });
            }
        }

        let mut action = Action::Stay;
        for intent in intents {
            if let Some(next) = self.execute(intent, &ctx, studio) {
                action = next;
            }
        }
        if self.busy() {
            // The elapsed time and the spinner move on their own.
            ctx.request_repaint_after(Duration::from_millis(250));
        }
        if let Some(open) = &self.project
            && open.animates()
        {
            ctx.request_repaint();
        }
        action
    }

    /// Files dropped on the window, as intents for the current step: a
    /// picture on the picture step, a folder on the layers step, a project
    /// folder anywhere else.
    fn dropped_files(&mut self, ctx: &egui::Context) -> Vec<Intent> {
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        let Some(path) = dropped.last().map(|f| f.path().to_owned()) else {
            return Vec::new();
        };
        let step = self.project.as_ref().map(|o| o.step);
        let intent = if ProjectDir::is_project(&path) {
            Intent::OpenProject(path)
        } else if step == Some(Step::Picture) {
            Intent::UsePicture(path)
        } else if step == Some(Step::Layers) && path.is_dir() {
            Intent::ImportLayers(path)
        } else {
            self.message = Some(Message {
                text: format!(
                    "{} cannot be used here: drop a picture on the Picture step, a layer folder on the Layers step, \
                     or a project folder anywhere",
                    path.display()
                ),
                error: true,
            });
            return Vec::new();
        };
        vec![intent]
    }

    /// Carries out `intent`; returns what the app should do, if anything.
    /// The last message goes (it was about what came before), unless the
    /// intent only plays a clip.
    fn execute(&mut self, intent: Intent, ctx: &egui::Context, studio: &mut Studio) -> Option<Action> {
        if !matches!(intent, Intent::Play(_)) {
            self.message = None;
        }
        let result = self.try_execute(intent, ctx, studio);
        match result {
            Ok(action) => action,
            Err(error) => {
                log::warn!("{error:#}");
                let mut text = format!("{error:#}");
                if let Some(open) = &mut self.project
                    && error.downcast_ref::<DirError>().is_some_and(|e| matches!(e, DirError::Changed { .. }))
                {
                    // Another program saved the project: take its version.
                    text = match open.reload() {
                        Ok(()) => "project.json was changed by another program: the project is read again with \
                                   those changes, so do that once more"
                            .to_owned(),
                        Err(error) => format!("{text}; reading it again failed: {error:#}"),
                    };
                }
                self.message = Some(Message { text, error: true });
                None
            }
        }
    }

    fn try_execute(
        &mut self,
        intent: Intent,
        ctx: &egui::Context,
        studio: &mut Studio,
    ) -> anyhow::Result<Option<Action>> {
        match intent {
            Intent::NewProject => {
                let (name, root) = self.start.target().context("choose a folder and a name for the project")?;
                ProjectDir::create(&root, &name)?;
                self.open(&root)?;
                self.message = Some(Message { text: format!("Created {}", root.display()), error: false });
            }
            Intent::OpenProjectDialog => {
                if let Some(dir) = rfd::FileDialog::new().set_title("Open a character project folder").pick_folder() {
                    self.open(&dir).with_context(|| format!("cannot open the project {}", dir.display()))?;
                }
            }
            Intent::OpenProject(dir) => {
                self.open(&dir).with_context(|| format!("cannot open the project {}", dir.display()))?;
            }
            Intent::Leave => return Ok(Some(Action::Viewer)),
            Intent::SaveCommand => {
                if let Some(open) = &mut self.project {
                    self.config.layer_command = open.drafts.command.trim().to_owned();
                    self.config.save()?;
                    open.drafts.saved_command = self.config.layer_command.clone();
                    let text = if self.config.layer_command.is_empty() {
                        "Removed the layer split command from your settings"
                    } else {
                        "Saved the layer split command"
                    };
                    self.message = Some(Message { text: text.into(), error: false });
                }
            }
            Intent::SaveLlmSettings => {
                if let Some(open) = &mut self.project {
                    let llm = &open.drafts.llm;
                    let api_key_env = llm.api_key_env.trim().to_owned();
                    anyhow::ensure!(
                        is_variable_name(&api_key_env),
                        "\"Key variable\" names the environment variable that holds the key (letters, digits and _), \
                         and is saved in your settings: put the key itself in the field below it, which is never saved"
                    );
                    self.config.llm = LlmSettings {
                        base_url: llm.base_url.trim().to_owned(),
                        model: llm.model.trim().to_owned(),
                        api_key_env,
                    };
                    let key = open.drafts.api_key.trim().to_owned();
                    // Saved with this server: the typed key is for it.
                    open.drafts.api_key_host = (!key.is_empty()).then(|| server(&self.config.llm.base_url));
                    self.config.session_key = config::SessionKey(key);
                    self.config.save()?;
                    self.message = Some(Message {
                        text: "Saved the LLM server in your settings (a typed key only for this session)".into(),
                        error: false,
                    });
                }
            }
            Intent::Stop => {
                let Some(open) = &mut self.project else { return Ok(None) };
                let Some(job) = &open.job else { return Ok(None) };
                job.cancel();
                if job.is_abandonable()
                    && let Some(job) = open.job.take()
                {
                    // A request to a server: its answer is ignored, and the
                    // wizard is free at once.
                    open.loading = None;
                    open.made_from = None;
                    open.rewriting = false;
                    let text = format!("Stopped {}: its answer will be ignored", job.label());
                    self.message = Some(Message { text, error: false });
                    self.draining.push(job);
                }
            }
            Intent::SetVoiceDevice(device) => {
                self.config.voice_device = device.to_string();
                self.config.save()?;
                if let Some(open) = &mut self.project {
                    open.drafts.voice.device = device;
                }
            }
            intent => {
                let Some(open) = &mut self.project else {
                    return Ok(None);
                };
                if intent == Intent::CloseProject {
                    if let Some(job) = open.job.take() {
                        // Nothing it makes is written now; it ends on its own.
                        job.cancel();
                        self.message = Some(Message { text: format!("Stopping {}…", job.label()), error: false });
                        self.draining.push(job);
                    }
                    self.project = None;
                    return Ok(None);
                }
                if let Intent::RunLayerCommand = intent {
                    anyhow::ensure!(
                        !self.config.layer_command.trim().is_empty(),
                        "set up the layer split command first"
                    );
                    return open.run_command(ctx, self.config.layer_command.clone()).map(|()| None);
                }
                return open.execute(intent, ctx, studio, &mut self.message);
            }
        }
        Ok(None)
    }
}

impl Open {
    fn project(&self) -> &vts_project::Project {
        self.dir.project()
    }

    /// The current fingerprint of `stage`'s files, as the project recorded
    /// it.
    fn current(&self, stage: Stage) -> Option<Fingerprint> {
        self.project().record(stage).output.as_ref()?.fingerprints.get(output::FILES).copied()
    }

    /// Whether the open step moves on its own (the rig preview, a playing
    /// clip's playhead).
    fn animates(&self) -> bool {
        (matches!(self.step, Step::Rig | Step::Finish) && self.shown_model.is_some()) || self.player.busy()
    }

    /// The LLM server to draft with: the settings, and the key typed in this
    /// session or else the one in the named environment variable. A typed
    /// key goes only to the server it was typed for, and no key goes in the
    /// clear (plain http) beyond this machine and the local network.
    fn llm(&mut self) -> anyhow::Result<LlmEndpoint> {
        let llm = &self.drafts.llm;
        let typed = self.drafts.api_key.trim();
        let here = server(&llm.base_url);
        let key = if typed.is_empty() {
            Some(llm.api_key_env.trim()).filter(|v| !v.is_empty()).and_then(ApiKey::from_env)
        } else {
            match &self.drafts.api_key_host {
                Some(bound) if *bound != here => anyhow::bail!(
                    "the key typed for this session is for {bound}, not {here}: press \"Save settings\" to use it \
                     with {here}, or clear it to use the key variable"
                ),
                _ => self.drafts.api_key_host = Some(here.clone()),
            }
            Some(ApiKey::new(typed))
        };
        anyhow::ensure!(
            key.is_none() || !sends_in_the_clear(&llm.base_url),
            "{} is plain http to another machine: an API key would cross the network unencrypted. Use https, or \
             no key",
            llm.base_url.trim()
        );
        Ok(LlmEndpoint { base_url: llm.base_url.clone(), model: llm.model.clone(), key })
    }

    fn busy_with(&self) -> Option<&str> {
        self.job.as_ref().map(|j| j.label())
    }

    /// Refuses to change the project while a job runs: what the job makes
    /// is recorded from the project as it was when it started.
    fn idle(&self) -> anyhow::Result<()> {
        match self.busy_with() {
            Some(running) => anyhow::bail!("wait for {running} to finish"),
            None => Ok(()),
        }
    }

    /// Starts `work` as the job, unless one is running.
    fn spawn(
        &mut self,
        ctx: &egui::Context,
        label: &str,
        work: impl FnOnce(&jobs::Progress) -> anyhow::Result<Done> + Send + 'static,
    ) -> anyhow::Result<()> {
        self.idle()?;
        self.job = Some(Job::spawn(ctx, label, work));
        self.made_from = None;
        self.rewriting = false;
        Ok(())
    }

    /// Starts `work`, which makes a new result of `stage`, noting the
    /// inputs it starts from.
    fn spawn_stage(
        &mut self,
        ctx: &egui::Context,
        stage: Stage,
        label: &str,
        work: impl FnOnce(&jobs::Progress) -> anyhow::Result<Done> + Send + 'static,
    ) -> anyhow::Result<()> {
        self.dir.project().can_run(stage)?;
        self.spawn(ctx, label, work)?;
        self.made_from = Some(self.project().current_inputs(stage));
        Ok(())
    }

    /// Starts a job that only asks the LLM server: Stop gives up on it at
    /// once.
    fn spawn_request(
        &mut self,
        ctx: &egui::Context,
        stage: Option<Stage>,
        label: &str,
        work: impl FnOnce(&jobs::Progress) -> anyhow::Result<Done> + Send + 'static,
    ) -> anyhow::Result<()> {
        match stage {
            Some(stage) => self.spawn_stage(ctx, stage, label, work)?,
            None => self.spawn(ctx, label, work)?,
        }
        self.job = self.job.take().map(Job::abandonable);
        Ok(())
    }

    /// Writes and records a result a job made, if the project still takes
    /// it (the stage may run, from the inputs the job started from).
    fn commit(&mut self, staged: Staged, note: &str, made_from: Option<Fingerprints>) -> anyhow::Result<()> {
        let staged = match made_from {
            Some(inputs) => staged.made_from(inputs),
            None => staged,
        };
        self.dir.commit(staged, note)?;
        Ok(())
    }

    /// Reads the project folder again after another program saved
    /// `project.json`; the views reload as their files' fingerprints say.
    fn reload(&mut self) -> anyhow::Result<()> {
        let mut dir = ProjectDir::open(self.dir.root())?;
        sync_disk(&mut dir)?;
        self.dir = dir;
        self.failed.clear();
        Ok(())
    }

    /// Starts loading what the current step shows, when it is missing or
    /// out of date and nothing else runs. `generation` is the studio's
    /// running model's.
    fn load_views(&mut self, ctx: &egui::Context, generation: Option<u64>) {
        if self.job.is_some() {
            return;
        }
        let layout = self.dir.layout().clone();
        let picture = {
            let current = self.current(Stage::Picture);
            let shown = self.picture.as_ref().map(|p| p.fingerprint);
            let name = self.project().picture.clone();
            match (current, name) {
                (Some(fp), Some(name)) if shown != Some(fp) => {
                    Some((Step::Picture, Some(fp), "loading the picture", Loader::Picture(name)))
                }
                _ => None,
            }
        };
        let wanted = match self.step {
            Step::Picture => picture,
            Step::Persona => {
                let current = self.current(Stage::Persona);
                let saved = self.persona.editor.as_ref().is_some_and(|e| e.fingerprint.is_some() && !e.dirty());
                if current.is_none() && saved {
                    // The card was deleted.
                    self.persona.editor = None;
                }
                let editor = self.persona.editor.as_ref();
                let shown = editor.and_then(|e| e.fingerprint);
                let keep = editor.is_some_and(card::Editor::dirty);
                let card = (current.is_some() && current != shown && !keep).then_some((
                    Step::Persona,
                    current,
                    "loading the card",
                    Loader::Card,
                ));
                // A picture that cannot load does not keep the card from it.
                picture.filter(|(step, fp, ..)| !self.failed.contains(&(*step, *fp))).or(card)
            }
            Step::Layers => {
                let current = self.current(Stage::Layers);
                let shown = self.layers.as_ref().map(|l| l.fingerprint);
                (current.is_some() && current != shown).then_some((
                    Step::Layers,
                    current,
                    "loading the layers",
                    Loader::Layers,
                ))
            }
            Step::Rig | Step::Finish => {
                let current = self.current(Stage::Rig);
                let shown = self.shown_model.filter(|(_, g)| Some(*g) == generation).map(|(fp, _)| fp);
                let report = self.rig.as_ref().map(|r| r.fingerprint);
                (current.is_some() && (current != shown || current != report)).then_some((
                    Step::Rig,
                    current,
                    "loading the model",
                    Loader::Model,
                ))
            }
            Step::Voice => {
                let current = self.current(Stage::Voice);
                if current.is_none() {
                    self.voice.data = None;
                }
                let shown = self.voice.data.as_ref().map(|d| d.fingerprint);
                (current.is_some() && current != shown).then_some((
                    Step::Voice,
                    current,
                    "loading the voice",
                    Loader::Voice,
                ))
            }
        };
        let wanted = wanted.filter(|(step, fingerprint, ..)| !self.failed.contains(&(*step, *fingerprint)));
        let Some((step, fingerprint, label, loader)) = wanted else {
            return;
        };
        let started = self.spawn(ctx, label, move |progress| match loader {
            Loader::Picture(name) => work::load_picture(&layout, &name),
            Loader::Layers => work::load_layers(&layout, progress),
            Loader::Model => work::load_model(&layout),
            Loader::Card => work::load_card(&layout),
            Loader::Voice => work::load_voice(&layout),
        });
        match started {
            Ok(()) => self.loading = Some((step, fingerprint)),
            Err(error) => log::warn!("{error:#}"),
        }
    }

    /// Applies the job's result once it has ended; returns a message for
    /// the status bar.
    fn poll(&mut self, ctx: &egui::Context, frame: &eframe::Frame, studio: &mut Studio) -> Option<Message> {
        let result = self.job.as_ref()?.poll()?;
        let label = self.job.take().map(|j| j.label().to_owned()).unwrap_or_default();
        let loading = self.loading.take();
        let made_from = self.made_from.take();
        let rewriting = std::mem::take(&mut self.rewriting);
        let applying = Applying { loading, made_from, rewriting };
        match result.and_then(|done| self.apply(done, applying, ctx, frame, studio)) {
            Ok(message) => message,
            Err(error) => {
                // A view that cannot load is not retried every frame.
                if let Some(loading) = loading {
                    self.failed.insert(loading);
                }
                log::warn!("{label} failed: {error:#}");
                Some(Message { text: format!("{label} failed: {error:#}"), error: true })
            }
        }
    }

    /// The files of the view a load job read differ from what the project
    /// records (changed while the wizard was open): the project takes them
    /// in as changed outside the app, so the view and the project agree
    /// again. Returns a message saying which stages changed.
    fn take_in_changes(&mut self, shown: Fingerprint, loading: Option<(Step, Option<Fingerprint>)>) -> Option<Message> {
        let (_, Some(expected)) = loading? else { return None };
        if shown == expected {
            return None;
        }
        match sync_disk(&mut self.dir) {
            Ok(changed) if changed.is_empty() => None,
            Ok(changed) => {
                let names: Vec<&str> = changed.iter().map(|s| s.label()).collect();
                Some(Message { text: format!("Changed outside the app: {}", names.join(", ")), error: false })
            }
            Err(error) => Some(Message { text: format!("{error:#}"), error: true }),
        }
    }

    /// Records a new result in the project and shows it.
    fn apply(
        &mut self,
        done: Done,
        applying: Applying,
        ctx: &egui::Context,
        frame: &eframe::Frame,
        studio: &mut Studio,
    ) -> anyhow::Result<Option<Message>> {
        let Applying { loading, made_from, rewriting } = applying;
        let mut message = None;
        let note = |text: String| Some(Message { text, error: false });
        let loaded_step = loading.map(|(step, _)| step);
        match done {
            Done::Picture { record, view } => {
                if let Some(record) = record {
                    self.commit(record.staged, &record.note, made_from)?;
                    message = note("The picture is in the project: check it and approve it".to_owned());
                } else {
                    message = self.take_in_changes(view.fingerprint, loading);
                }
                let texture = ctx.load_texture("wizard picture", view.image, egui::TextureOptions::LINEAR);
                self.picture =
                    Some(PictureView { texture, size: view.size, bytes: view.bytes, fingerprint: view.fingerprint });
            }
            Done::Layers { record, view } => {
                if let Some(record) = record {
                    self.commit(record.staged, &record.note, made_from)?;
                    self.dir.update_settings(|s| {
                        s.layers.width = record.width;
                        s.layers.source = Some(record.source.clone());
                    })?;
                    message = note(format!("{} layers imported: check them and approve them", view.layers.len()));
                } else {
                    message = self.take_in_changes(view.fingerprint, loading);
                }
                self.layers = Some(layers_view(ctx, view, self.layers.take()));
            }
            Done::Model { record, model, view } => {
                if let Some(record) = record {
                    self.commit(record.staged, &record.note, made_from)?;
                    self.dir.update_settings(|s| s.rig = record.settings.clone())?;
                    message = note("Rigged: check the motion and approve it".to_owned());
                } else {
                    message = self.take_in_changes(view.fingerprint, loading);
                }
                let render_state = frame.wgpu_render_state().context("no wgpu renderer")?;
                let source = format!("{} (project)", self.project().model_name());
                crate::app::load_model(studio, render_state, *model, source)?;
                let generation = studio.loaded.as_ref().map_or(0, |l| l.generation);
                self.shown_model = Some((view.fingerprint, generation));
                self.preview.restart();
                self.rig = Some(view);
            }
            Done::Persona { record, view } => {
                // Edits to the saved card made while the job ran are kept:
                // the new card is saved, and shows once they are saved or
                // discarded.
                let editing = self.persona.editor.as_ref().is_some_and(|e| e.fingerprint.is_some() && e.dirty());
                if let Some(record) = record {
                    self.commit(record.staged, &record.note, made_from)?;
                    self.drafts.voice.filled = false;
                    if rewriting {
                        self.drafts.persona.rewrite_feedback.clear();
                    }
                    message = note(if editing {
                        format!(
                            "{}: saved, but your unsaved edits are still in the editor: save them to keep them \
                             instead, or discard them to see the new card",
                            record.note
                        )
                    } else {
                        format!("{}: check the card, edit it, and approve it", record.note)
                    });
                } else {
                    message = self.take_in_changes(view.fingerprint, loading);
                }
                if !editing {
                    self.persona.editor = Some(card::Editor::new(&view));
                }
            }
            Done::UnfinishedCard { value, issues } => {
                let editing = self.persona.editor.as_ref().is_some_and(|e| e.fingerprint.is_some() && e.dirty());
                if editing {
                    message = note(format!(
                        "The draft still breaks {} rule(s) and was set aside, since you have unsaved edits: save or \
                         discard them, then draft again",
                        issues.len()
                    ));
                } else {
                    message = note(format!(
                        "The draft still breaks {} rule(s): fix them in the editor and save it, or draft again",
                        issues.len()
                    ));
                    self.persona.editor = Some(card::Editor::unfinished(value, issues));
                }
            }
            Done::Models(models) => {
                message = note(match models.len() {
                    0 => "The server lists no models".to_owned(),
                    n => format!("The server has {n} model(s): pick one under Model"),
                });
                if self.drafts.llm.model.trim().is_empty()
                    && let Some(first) = models.first()
                {
                    self.drafts.llm.model = first.clone();
                }
                self.persona.models = models;
            }
            Done::Voice { record, view } => {
                if let Some(record) = record {
                    self.commit(record.staged, &record.note, made_from)?;
                    message = note("The voice is designed: listen to it, try it, and approve it".to_owned());
                    self.voice.takes.clear();
                } else {
                    message = self.take_in_changes(view.fingerprint, loading);
                    if let Some(seed) = view.seed {
                        // Designing again starts from the voice's own seed.
                        self.drafts.voice.seed = seed;
                    }
                }
                self.player.stop();
                self.voice.data = Some(view);
            }
            Done::Take(take) => {
                let id = voice::REFERENCE + 1 + self.voice.takes.len() as u64;
                // Heard at once, as it was asked for (the test suite stays quiet).
                if !cfg!(test)
                    && let Err(error) = self.player.play(id, &take.clip)
                {
                    message = Some(Message { text: format!("{error:#}"), error: true });
                }
                self.voice.takes.push(take);
            }
        }
        // The step loaded: its earlier failures are past.
        if let Some(step) = loaded_step {
            self.failed.retain(|(failed, _)| *failed != step);
        }
        Ok(message)
    }

    /// Whether the studio still runs this project's current model.
    fn model_shown(&self, studio: &Studio) -> bool {
        let generation = studio.loaded.as_ref().map(|l| l.generation);
        self.shown_model.is_some_and(|(fp, g)| Some(g) == generation && Some(fp) == self.current(Stage::Rig))
    }

    fn execute(
        &mut self,
        intent: Intent,
        ctx: &egui::Context,
        studio: &mut Studio,
        message: &mut Option<Message>,
    ) -> anyhow::Result<Option<Action>> {
        match intent {
            Intent::Go(step) => self.step = step,
            Intent::ChoosePicture => {
                let picked = rfd::FileDialog::new()
                    .set_title("Choose the character's picture")
                    .add_filter("Picture (PNG, JPEG, WebP)", &vts_project::PICTURE_EXTENSIONS)
                    .pick_file();
                if let Some(path) = picked {
                    return self.execute(Intent::UsePicture(path), ctx, studio, message);
                }
            }
            Intent::UsePicture(path) => {
                self.spawn_stage(ctx, Stage::Picture, "reading the picture", move |progress| {
                    work::choose_picture(&path, progress)
                })?;
            }
            Intent::ChooseLayerFolder => {
                let mut dialog = rfd::FileDialog::new().set_title("Choose See-through output or a layer folder");
                if let Some(Ok(source)) = self.dir.layer_source() {
                    dialog = dialog.set_directory(source);
                }
                if let Some(dir) = dialog.pick_folder() {
                    return self.execute(Intent::ImportLayers(dir), ctx, studio, message);
                }
            }
            Intent::ImportLayers(dir) => {
                let width = self.drafts.layer_width;
                let layout = self.dir.layout().clone();
                self.spawn_stage(ctx, Stage::Layers, "importing the layers", move |progress| {
                    work::import(&layout, &dir, width, progress)
                })?;
            }
            Intent::ImportAgain => {
                let source = self.dir.layer_source().context("import the layers once first")??;
                return self.execute(Intent::ImportLayers(source), ctx, studio, message);
            }
            Intent::Rig => self.start_rig(ctx)?,
            Intent::ListModels => {
                let llm = self.llm()?;
                self.spawn_request(ctx, None, "listing the models", move |progress| work::list_models(&llm, progress))?;
            }
            Intent::DraftCard => self.start_draft(ctx)?,
            Intent::RewriteCard => {
                let path = self.drafts.persona.rewrite_path.trim().to_owned();
                let feedback = self.drafts.persona.rewrite_feedback.trim().to_owned();
                anyhow::ensure!(!path.is_empty() && !feedback.is_empty(), "choose a part and say what should change");
                let picture = if path.starts_with("appearance") { self.dir.picture_path() } else { None };
                let llm = self.llm()?;
                let layout = self.dir.layout().clone();
                self.spawn_request(ctx, Some(Stage::Persona), &format!("rewriting {path}"), move |progress| {
                    work::refine_card(&layout, &path, feedback, picture, llm, progress)
                })?;
                // Its request is cleared once the rewrite is saved.
                self.rewriting = true;
            }
            Intent::SaveCard => {
                self.idle()?;
                let editor = self.persona.editor.as_ref().context("no card to save")?;
                let card = vts_persona::Card::from_value_unchecked(editor.value.clone())?;
                card.validate()?;
                let output = work::persona_output(&card)?;
                let note =
                    if editor.fingerprint.is_some() { "edited in the wizard" } else { "a draft finished by hand" };
                self.dir.set_persona(&output, note)?;
                let fingerprint = self.current(Stage::Persona).context("the card was not recorded")?;
                let value = serde_json::from_slice(&output.card)?;
                let data = work::CardData { value, issues: Vec::new(), fingerprint };
                self.persona.editor = Some(card::Editor::new(&data));
                self.drafts.voice.filled = false;
                *message = Some(Message { text: "Saved the card: check it and approve it".into(), error: false });
            }
            Intent::DiscardCard => self.persona.editor = None,
            Intent::DesignVoice => self.start_design(ctx)?,
            Intent::Say => {
                anyhow::ensure!(self.current(Stage::Voice).is_some(), "design the voice first");
                let text = self.drafts.voice.say.trim().to_owned();
                let language = self.drafts.voice.say_language.voice();
                let base = self.drafts.voice.base;
                let device = self.drafts.voice.device;
                let cache = self.voice.cache.clone();
                let layout = self.dir.layout().clone();
                self.player.stop();
                self.spawn(ctx, "saying it in the voice", move |progress| {
                    work::say(&layout, text, language, base, device, &cache, progress)
                })?;
            }
            Intent::Play(id) => {
                if self.player.position(id).is_some() {
                    self.player.stop();
                } else {
                    let clip = if id == voice::REFERENCE {
                        self.voice.data.as_ref().and_then(|d| d.clip.as_ref())
                    } else {
                        self.voice.takes.get((id - voice::REFERENCE - 1) as usize).map(|t| &t.clip)
                    };
                    self.player.play(id, clip.context("no such clip")?)?;
                }
            }
            Intent::Approve(stage) => {
                self.idle()?;
                self.dir.approve(stage)?;
                *message = Some(Message { text: format!("{} approved", stage.label()), error: false });
                if let Some(next) = self.project().next_stage() {
                    self.step = Step::of(next);
                } else {
                    self.step = Step::Finish;
                }
            }
            Intent::Feedback { stage, redo } => {
                // Feedback given while a job runs would be taken as answered
                // by the run that ends next, which never saw it.
                self.idle()?;
                let index = Stage::ALL.iter().position(|s| *s == stage).unwrap_or(0);
                let text = std::mem::take(&mut self.drafts.feedback[index]);
                if !text.trim().is_empty()
                    && let Err(error) = self.dir.feedback(stage, &text)
                {
                    self.drafts.feedback[index] = text;
                    return Err(error.into());
                }
                if redo {
                    match stage {
                        Stage::Layers => return self.execute(Intent::ImportAgain, ctx, studio, message),
                        Stage::Rig => self.start_rig(ctx)?,
                        Stage::Persona => self.start_draft(ctx)?,
                        Stage::Voice => self.start_design(ctx)?,
                        Stage::Picture => {}
                    }
                } else {
                    *message = Some(Message { text: "Feedback saved in the project".into(), error: false });
                }
            }
            Intent::Save => {
                self.dir.save()?;
                *message = Some(Message {
                    text: format!("Saved {}", self.dir.layout().project_file().display()),
                    error: false,
                });
            }
            Intent::Viewer => {
                self.ensure_model_shown(studio)?;
                return Ok(Some(Action::Viewer));
            }
            Intent::Companion => {
                self.ensure_model_shown(studio)?;
                return Ok(Some(Action::Companion));
            }
            Intent::NewProject
            | Intent::OpenProjectDialog
            | Intent::OpenProject(_)
            | Intent::CloseProject
            | Intent::RunLayerCommand
            | Intent::SaveCommand
            | Intent::SaveLlmSettings
            | Intent::SetVoiceDevice(_)
            | Intent::Stop
            | Intent::Leave => {}
        }
        Ok(None)
    }

    fn start_rig(&mut self, ctx: &egui::Context) -> anyhow::Result<()> {
        let mut settings = self.drafts.rig.clone();
        settings.name = settings.name.filter(|n| !n.trim().is_empty());
        let name = settings.name.clone().unwrap_or_else(|| self.project().name.clone());
        let layout = self.dir.layout().clone();
        self.spawn_stage(ctx, Stage::Rig, "rigging", move |progress| work::rig(&layout, name, settings, progress))
    }

    /// Drafts the card from the picture, with the hints and the feedback.
    fn start_draft(&mut self, ctx: &egui::Context) -> anyhow::Result<()> {
        // An unfinished draft may be replaced; edits to the saved card not.
        anyhow::ensure!(
            !self.persona.editor.as_ref().is_some_and(|e| e.fingerprint.is_some() && e.dirty()),
            "save or discard your edits to the card first"
        );
        let input = self.dir.persona_input()?;
        let drafts = &self.drafts.persona;
        let text = |s: &str| Some(s.trim().to_owned()).filter(|s| !s.is_empty());
        let hints = vts_persona::DraftHints {
            name: text(&drafts.name),
            vibe: text(&drafts.vibe),
            language: Some(drafts.language),
        };
        let llm = self.llm()?;
        self.spawn_request(ctx, Some(Stage::Persona), "drafting the card", move |progress| {
            work::draft_card(input, hints, llm, progress)
        })
    }

    /// Designs the voice from the persona's description (with the feedback
    /// on the last voice added) and the sample sentence.
    fn start_design(&mut self, ctx: &egui::Context) -> anyhow::Result<()> {
        let input = self.dir.voice_input()?;
        let mut description = input.voice_description;
        if !input.feedback.is_empty() {
            description = format!("{} {}", description.trim_end(), input.feedback.join(" "));
        }
        let drafts = &self.drafts.voice;
        let name = vts_persona::Card::load(&input.card)
            .map(|c| c.name.romanized)
            .unwrap_or_else(|_| self.project().name.clone());
        let request = work::VoiceRequest {
            name,
            description,
            text: drafts.sample.trim().to_owned(),
            language: match drafts.language {
                vts_persona::Language::Korean => vts_voice::Language::Korean,
                vts_persona::Language::Japanese => vts_voice::Language::Japanese,
            },
            seed: drafts.seed,
            base: drafts.base,
            device: drafts.device,
        };
        let cache = self.voice.cache.clone();
        self.player.stop();
        self.spawn_stage(ctx, Stage::Voice, "designing the voice", move |progress| {
            work::design_voice(request, &cache, progress)
        })
    }

    fn run_command(&mut self, ctx: &egui::Context, command: String) -> anyhow::Result<()> {
        let picture = self.dir.picture_path().context("the project has no picture")?;
        let layout = self.dir.layout().clone();
        let width = self.drafts.layer_width;
        self.spawn_stage(ctx, Stage::Layers, "splitting the layers", move |progress| {
            work::split(&layout, &command, &picture, width, progress)
        })
    }

    /// The viewer and companion mode show the project's model: it must be
    /// the one the studio runs.
    fn ensure_model_shown(&self, studio: &mut Studio) -> anyhow::Result<()> {
        anyhow::ensure!(self.model_shown(studio), "the project has no model to show yet: rig it first");
        Ok(())
    }

    /// The side panel of the current step.
    fn side(&mut self, ui: &mut egui::Ui, intents: &mut Vec<Intent>) {
        match self.step {
            Step::Picture => self.picture_side(ui, intents),
            Step::Layers => self.layers_side(ui, intents),
            Step::Rig => self.rig_side(ui, intents),
            Step::Persona => self.persona_side(ui, intents),
            Step::Voice => self.voice_side(ui, intents),
            Step::Finish => self.finish_side(ui, intents),
        }
    }

    /// The step's result.
    fn central(
        &mut self,
        ui: &mut egui::Ui,
        checker: &egui::TextureHandle,
        studio: &mut Studio,
        intents: &mut Vec<Intent>,
    ) {
        match self.step {
            Step::Picture => self.picture_central(ui, checker),
            Step::Layers => self.layers_central(ui, checker),
            Step::Rig | Step::Finish => self.rig_central(ui, studio),
            Step::Persona => self.persona_central(ui, checker, intents),
            Step::Voice => self.voice_central(ui, intents),
        }
    }
}

/// What a finished job's result is applied with.
struct Applying {
    /// The view the job loaded, when it was a load.
    loading: Option<(Step, Option<Fingerprint>)>,
    /// The inputs of the stage the job made a result of, as they were when
    /// it started.
    made_from: Option<Fingerprints>,
    /// Whether it rewrote a part of the card.
    rewriting: bool,
}

/// [`ProjectDir::sync`], then the persona's voice description brought in
/// line with its card: a card edited by hand (its voice) changes the
/// description the voice is designed from, so the voice becomes stale as
/// it should. Returns the stages whose files changed.
fn sync_disk(dir: &mut ProjectDir) -> anyhow::Result<Vec<Stage>> {
    let mut changed = dir.sync()?;
    if let Some(description) = work::card_voice_description(dir.layout())
        && dir.fix_voice_description(&description)?
        && !changed.contains(&Stage::Persona)
    {
        changed.push(Stage::Persona);
        changed.sort();
    }
    Ok(changed)
}

/// The server an address names, as `host:port` (the scheme's port when
/// none is given), for binding a typed key to it.
pub(crate) fn server(base_url: &str) -> String {
    let url = base_url.trim();
    let (scheme, rest) = url.split_once("://").unwrap_or(("http", url));
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    let authority = authority.rsplit_once('@').map_or(authority, |(_, host)| host).to_ascii_lowercase();
    let has_port = match authority.rfind(']') {
        Some(end) => authority[end..].contains(':'),
        None => authority.contains(':'),
    };
    if has_port {
        authority
    } else {
        let port = if scheme.eq_ignore_ascii_case("https") { 443 } else { 80 };
        format!("{authority}:{port}")
    }
}

/// Whether `base_url` is plain http to a machine beyond this one and the
/// local network (loopback, private and link-local addresses, `.local`
/// names), where an API key would cross the internet unencrypted.
pub(crate) fn sends_in_the_clear(base_url: &str) -> bool {
    let url = base_url.trim();
    let Some((scheme, _)) = url.split_once("://") else { return true };
    if !scheme.eq_ignore_ascii_case("http") {
        return false;
    }
    let server = server(url);
    let host = match server.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or_default().to_owned(),
        None => server.rsplit_once(':').map_or(server.as_str(), |(host, _)| host).to_owned(),
    };
    if host == "localhost" || host.ends_with(".localhost") || host.ends_with(".local") {
        return false;
    }
    match host.parse::<std::net::IpAddr>() {
        Ok(std::net::IpAddr::V4(ip)) => !(ip.is_loopback() || ip.is_private() || ip.is_link_local()),
        Ok(std::net::IpAddr::V6(ip)) => !(ip.is_loopback() || ip.is_unique_local() || ip.is_unicast_link_local()),
        Err(_) => true,
    }
}

/// Whether `name` can name an environment variable (or is empty): letters,
/// digits and `_`, not starting with a digit, at most 64 long. A key pasted
/// there (with its `-`, or its length) is not.
pub(crate) fn is_variable_name(name: &str) -> bool {
    let mut chars = name.chars();
    name.len() <= 64
        && chars.next().is_none_or(|first| {
            (first.is_ascii_alphabetic() || first == '_') && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
        })
}

/// How a view loads.
enum Loader {
    Picture(String),
    Layers,
    Model,
    Card,
    Voice,
}

/// Uploads `data`'s layers, keeping the visibility the user set on roles the
/// `previous` view also had.
fn layers_view(ctx: &egui::Context, data: LayersData, previous: Option<LayersView>) -> LayersView {
    let hidden: Vec<String> =
        previous.map(|p| p.layers.into_iter().filter(|l| !l.visible).map(|l| l.role).collect()).unwrap_or_default();
    let layers = data
        .layers
        .into_iter()
        .map(|layer| LayerView {
            visible: !hidden.contains(&layer.role),
            texture: ctx.load_texture(
                format!("wizard layer {}", layer.role),
                layer.image,
                egui::TextureOptions::LINEAR,
            ),
            thumb: ctx.load_texture(format!("wizard thumb {}", layer.role), layer.thumb, egui::TextureOptions::LINEAR),
            role: layer.role,
        })
        .collect();
    LayersView { canvas: data.canvas, layers, notes: data.notes, missing: data.missing, fingerprint: data.fingerprint }
}

#[cfg(test)]
mod tests;

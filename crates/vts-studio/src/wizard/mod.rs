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
mod config;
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

use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::Context as _;
use eframe::egui;
use vts_project::{Fingerprint, ProjectDir, RigSettings, Stage, output};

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
    preview: rig::Preview,
    /// The persona's voice description, read once per result.
    voice_text: Option<(Fingerprint, String)>,
    persona: PersonaView,
    voice: VoiceView,
    player: audio::Player,
    drafts: Drafts,
    /// A view that failed to load, not retried until its files change.
    failed: Option<(Step, Option<Fingerprint>)>,
}

/// Text and settings being edited, applied on the next run.
struct Drafts {
    feedback: [String; 5],
    rig: RigSettings,
    layer_width: u32,
    command: String,
    llm: LlmSettings,
    /// A key typed in this session (never saved).
    api_key: String,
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
        Self { config, project: None, start: start::Form::default(), checker: None, message: None }
    }

    /// Opens the project in `dir` at its first step not approved yet,
    /// noticing files changed since it was saved.
    pub fn open(&mut self, dir: &Path) -> anyhow::Result<()> {
        if let Some(running) = self.project.as_ref().and_then(Open::busy_with) {
            anyhow::bail!("wait for {running} to finish before opening another project");
        }
        let mut project = ProjectDir::open(dir)?;
        let changed = project.sync()?;
        let step = project.project().next_stage().map_or(Step::Finish, Step::of);
        let drafts = Drafts {
            feedback: Default::default(),
            rig: project.project().settings.rig.clone(),
            layer_width: project.project().settings.layers.width,
            command: self.config.layer_command.clone(),
            llm: self.config.llm.clone(),
            api_key: self.config.session_key.0.clone(),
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
            preview: rig::Preview::default(),
            voice_text: None,
            persona: PersonaView::default(),
            voice: VoiceView { data: None, takes: Vec::new(), cache: VoiceCache::default(), checkpoints, gpu: None },
            player: audio::Player::default(),
            drafts,
            failed: None,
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
    /// still has to load counts once its job starts).
    pub fn busy(&self) -> bool {
        self.project.as_ref().is_some_and(|open| open.job.is_some())
    }

    /// One frame of the wizard over the whole of `ui`.
    pub fn ui(&mut self, ui: &mut egui::Ui, frame: &eframe::Frame, studio: &mut Studio) -> Action {
        let ctx = ui.ctx().clone();
        let checker = self.checker.get_or_insert_with(|| images::checker_texture(&ctx)).clone();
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
            common::status_bar(ui, self.project.as_ref(), self.message.as_ref(), &mut intents);
        });
        match &mut self.project {
            Some(open) => {
                egui::Panel::right("wizard-side").default_size(380.0).min_size(320.0).show(ui, |ui| {
                    egui::ScrollArea::vertical().auto_shrink([false; 2]).show(ui, |ui| {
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
        if let Some(open) = &self.project {
            if open.job.is_some() {
                // The elapsed time and the spinner move on their own.
                ctx.request_repaint_after(std::time::Duration::from_millis(250));
            }
            if open.animates() {
                ctx.request_repaint();
            }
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
    fn execute(&mut self, intent: Intent, ctx: &egui::Context, studio: &mut Studio) -> Option<Action> {
        let result = self.try_execute(intent, ctx, studio);
        match result {
            Ok(action) => action,
            Err(error) => {
                log::warn!("{error:#}");
                self.message = Some(Message { text: format!("{error:#}"), error: true });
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
                if let Some(open) = &self.project {
                    self.config.layer_command = open.drafts.command.trim().to_owned();
                    self.config.save()?;
                    self.message = Some(Message { text: "Saved the layer split command".into(), error: false });
                }
            }
            Intent::SaveLlmSettings => {
                if let Some(open) = &self.project {
                    let llm = &open.drafts.llm;
                    self.config.llm = LlmSettings {
                        base_url: llm.base_url.trim().to_owned(),
                        model: llm.model.trim().to_owned(),
                        api_key_env: llm.api_key_env.trim().to_owned(),
                    };
                    self.config.session_key = config::SessionKey(open.drafts.api_key.trim().to_owned());
                    self.config.save()?;
                    self.message = Some(Message {
                        text: "Saved the LLM server in your settings (a typed key only for this session)".into(),
                        error: false,
                    });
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
                    if let Some(job) = &open.job {
                        job.cancel();
                    }
                    self.project = None;
                    self.message = None;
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
    /// session or else the one in the named environment variable.
    fn llm(&self) -> LlmEndpoint {
        let llm = &self.drafts.llm;
        let typed = self.drafts.api_key.trim();
        let key = if typed.is_empty() {
            Some(llm.api_key_env.trim()).filter(|v| !v.is_empty()).and_then(ApiKey::from_env)
        } else {
            Some(ApiKey::new(typed))
        };
        LlmEndpoint { base_url: llm.base_url.clone(), model: llm.model.clone(), key }
    }

    fn busy_with(&self) -> Option<&str> {
        self.job.as_ref().map(|j| j.label())
    }

    /// Starts `work` as the job, unless one is running.
    fn spawn(
        &mut self,
        ctx: &egui::Context,
        label: &str,
        work: impl FnOnce(&jobs::Progress) -> anyhow::Result<Done> + Send + 'static,
    ) -> anyhow::Result<()> {
        if let Some(running) = self.busy_with() {
            anyhow::bail!("wait for {running} to finish");
        }
        self.job = Some(Job::spawn(ctx, label, work));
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
                picture.or(card)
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
        let Some((step, fingerprint, label, loader)) = wanted else {
            return;
        };
        if self.failed == Some((step, fingerprint)) {
            return;
        }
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
        match result.and_then(|done| self.apply(done, ctx, frame, studio)) {
            Ok(message) => message.map(|text| Message { text, error: false }),
            Err(error) => {
                // A view that cannot load is not retried every frame.
                if loading.is_some() {
                    self.failed = loading;
                }
                log::warn!("{label} failed: {error:#}");
                Some(Message { text: format!("{label} failed: {error:#}"), error: true })
            }
        }
    }

    /// Records a new result in the project and shows it.
    fn apply(
        &mut self,
        done: Done,
        ctx: &egui::Context,
        frame: &eframe::Frame,
        studio: &mut Studio,
    ) -> anyhow::Result<Option<String>> {
        let mut message = None;
        match done {
            Done::Picture { record, view } => {
                if let Some(record) = record {
                    self.dir.record_picture(record.name, record.fingerprints, &record.note)?;
                    message = Some("The picture is in the project: check it and approve it".to_owned());
                }
                let texture = ctx.load_texture("wizard picture", view.image, egui::TextureOptions::LINEAR);
                self.picture =
                    Some(PictureView { texture, size: view.size, bytes: view.bytes, fingerprint: view.fingerprint });
            }
            Done::Layers { record, view } => {
                if let Some(record) = record {
                    self.dir.update_settings(|s| {
                        s.layers.width = record.width;
                        s.layers.source = Some(record.source.clone());
                    })?;
                    self.dir.record(Stage::Layers, record.fingerprints, &record.note)?;
                    message = Some(format!("{} layers imported: check them and approve them", view.layers.len()));
                }
                self.layers = Some(layers_view(ctx, view, self.layers.take()));
            }
            Done::Model { record, model, view } => {
                if let Some(record) = record {
                    self.dir.update_settings(|s| s.rig = record.settings.clone())?;
                    self.dir.record(Stage::Rig, record.fingerprints, &record.note)?;
                    message = Some("Rigged: check the motion and approve it".to_owned());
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
                if let Some(record) = record {
                    self.dir.record(Stage::Persona, record.fingerprints, &record.note)?;
                    message = Some(format!("{}: check the card, edit it, and approve it", record.note));
                    self.drafts.voice.filled = false;
                }
                self.persona.editor = Some(card::Editor::new(&view));
            }
            Done::UnfinishedCard { value, issues } => {
                message = Some(format!(
                    "The draft still breaks {} rule(s): fix them in the editor and save it, or draft again",
                    issues.len()
                ));
                self.persona.editor = Some(card::Editor::unfinished(value, issues));
            }
            Done::Models(models) => {
                message = Some(match models.len() {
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
                    self.dir.record(Stage::Voice, record.fingerprints, &record.note)?;
                    message = Some("The voice is designed: listen to it, try it, and approve it".to_owned());
                    self.voice.takes.clear();
                } else if let Some(seed) = view.seed {
                    // Designing again starts from the voice's own seed.
                    self.drafts.voice.seed = seed;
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
                    message = Some(format!("{error:#}"));
                }
                self.voice.takes.push(take);
            }
        }
        self.failed = None;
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
        let layout = self.dir.layout().clone();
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
                self.dir.project().can_run(Stage::Picture)?;
                self.spawn(ctx, "reading the picture", move |progress| work::choose_picture(&layout, &path, progress))?;
            }
            Intent::ChooseLayerFolder => {
                let mut dialog = rfd::FileDialog::new().set_title("Choose See-through output or a layer folder");
                if let Some(source) = &self.project().settings.layers.source {
                    dialog = dialog.set_directory(source);
                }
                if let Some(dir) = dialog.pick_folder() {
                    return self.execute(Intent::ImportLayers(dir), ctx, studio, message);
                }
            }
            Intent::ImportLayers(dir) => {
                self.dir.project().can_run(Stage::Layers)?;
                let width = self.drafts.layer_width;
                self.spawn(ctx, "importing the layers", move |progress| work::import(&layout, &dir, width, progress))?;
            }
            Intent::Rig => self.start_rig(ctx)?,
            Intent::ListModels => {
                let llm = self.llm();
                self.spawn(ctx, "listing the models", move |progress| work::list_models(&llm, progress))?;
            }
            Intent::DraftCard => self.start_draft(ctx)?,
            Intent::RewriteCard => {
                self.dir.project().can_run(Stage::Persona)?;
                let path = self.drafts.persona.rewrite_path.trim().to_owned();
                let feedback = self.drafts.persona.rewrite_feedback.trim().to_owned();
                anyhow::ensure!(!path.is_empty() && !feedback.is_empty(), "choose a part and say what should change");
                let picture = if path.starts_with("appearance") { self.dir.picture_path() } else { None };
                let llm = self.llm();
                self.spawn(ctx, &format!("rewriting {path}"), move |progress| {
                    work::refine_card(&layout, &path, feedback, picture, llm, progress)
                })?;
                self.drafts.persona.rewrite_feedback.clear();
            }
            Intent::SaveCard => {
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
            Intent::Stop => {
                if let Some(job) = &self.job {
                    job.cancel();
                }
            }
            Intent::Approve(stage) => {
                self.dir.approve(stage)?;
                *message = Some(Message { text: format!("{} approved", stage.label()), error: false });
                if let Some(next) = self.project().next_stage() {
                    self.step = Step::of(next);
                } else {
                    self.step = Step::Finish;
                }
            }
            Intent::Feedback { stage, redo } => {
                let index = Stage::ALL.iter().position(|s| *s == stage).unwrap_or(0);
                let text = std::mem::take(&mut self.drafts.feedback[index]);
                if !text.trim().is_empty() {
                    self.dir.feedback(stage, &text)?;
                }
                if redo {
                    match stage {
                        Stage::Layers => {
                            let source = self.project().settings.layers.source.clone();
                            let source = source.context("import the layers once first")?;
                            return self.execute(Intent::ImportLayers(source.into()), ctx, studio, message);
                        }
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
            | Intent::Leave => {}
        }
        Ok(None)
    }

    fn start_rig(&mut self, ctx: &egui::Context) -> anyhow::Result<()> {
        self.dir.project().can_run(Stage::Rig)?;
        let mut settings = self.drafts.rig.clone();
        settings.name = settings.name.filter(|n| !n.trim().is_empty());
        let name = settings.name.clone().unwrap_or_else(|| self.project().name.clone());
        let layout = self.dir.layout().clone();
        self.spawn(ctx, "rigging", move |progress| work::rig(&layout, name, settings, progress))
    }

    /// Drafts the card from the picture, with the hints and the feedback.
    fn start_draft(&mut self, ctx: &egui::Context) -> anyhow::Result<()> {
        let input = self.dir.persona_input()?;
        let drafts = &self.drafts.persona;
        let text = |s: &str| Some(s.trim().to_owned()).filter(|s| !s.is_empty());
        let hints = vts_persona::DraftHints {
            name: text(&drafts.name),
            vibe: text(&drafts.vibe),
            language: Some(drafts.language),
        };
        let layout = self.dir.layout().clone();
        let llm = self.llm();
        self.spawn(ctx, "drafting the card", move |progress| work::draft_card(&layout, input, hints, llm, progress))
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
        let layout = self.dir.layout().clone();
        let cache = self.voice.cache.clone();
        self.player.stop();
        self.spawn(ctx, "designing the voice", move |progress| work::design_voice(&layout, request, &cache, progress))
    }

    fn run_command(&mut self, ctx: &egui::Context, command: String) -> anyhow::Result<()> {
        self.dir.project().can_run(Stage::Layers)?;
        let picture = self.dir.picture_path().context("the project has no picture")?;
        let layout = self.dir.layout().clone();
        let width = self.drafts.layer_width;
        self.spawn(ctx, "splitting the layers", move |progress| {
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

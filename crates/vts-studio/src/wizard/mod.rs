//! The character creation wizard (native only; `docs/design/app.md`
//! section 3): picture → layers → rig → persona → voice → finish, over a
//! `vts-project` folder. Each step shows its result and lets the user
//! approve it, adjust and redo it, or leave feedback; a redo runs only that
//! step, and the project marks what was built from it stale.
//!
//! - `work`: what jobs do off the UI thread; `jobs`: the threads.
//! - `start`, `picture`, `layers`, `rig`, `later` (persona, voice) and
//!   `finish`: one panel each, drawn from an [`Open`] project; panels ask
//!   for work through [`Intent`]s, which [`Wizard::execute`] carries out.
//! - `common`: the step bar, status chips, feedback and history.
//! - `command`: the layer split command; `config`: per-user settings;
//!   `images`: textures.

mod command;
mod common;
mod config;
mod finish;
mod images;
mod jobs;
mod later;
mod layers;
mod picture;
mod rig;
mod start;
mod work;

use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::Context as _;
use eframe::egui;
use vts_project::{Fingerprint, ProjectDir, RigSettings, Stage, output};

use crate::state::Studio;
use config::Config;
use jobs::Job;
use work::{Done, LayersData, Notes, RigData};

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
        };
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
                egui::CentralPanel::default().show(ui, |ui| open.central(ui, &checker, studio));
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

    /// Whether the open step moves on its own (the rig preview).
    fn animates(&self) -> bool {
        matches!(self.step, Step::Rig | Step::Finish) && self.shown_model.is_some()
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
        let wanted = match self.step {
            Step::Picture | Step::Persona => {
                let current = self.current(Stage::Picture);
                let shown = self.picture.as_ref().map(|p| p.fingerprint);
                let name = self.project().picture.clone();
                match (current, name) {
                    (Some(fp), Some(name)) if shown != Some(fp) => {
                        Some((Step::Picture, Some(fp), "loading the picture", Loader::Picture(name)))
                    }
                    _ => None,
                }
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
            Step::Voice => None,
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
                        _ => {}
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
            Step::Persona | Step::Voice => self.later_side(ui, intents),
            Step::Finish => self.finish_side(ui, intents),
        }
    }

    /// The step's result.
    fn central(&mut self, ui: &mut egui::Ui, checker: &egui::TextureHandle, studio: &mut Studio) {
        match self.step {
            Step::Picture => self.picture_central(ui, checker),
            Step::Layers => self.layers_central(ui, checker),
            Step::Rig | Step::Finish => self.rig_central(ui, studio),
            Step::Persona | Step::Voice => self.later_central(ui, checker),
        }
    }
}

/// How a view loads.
enum Loader {
    Picture(String),
    Layers,
    Model,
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

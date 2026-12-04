//! The stages' work, as the pages start it: the same steps the desktop
//! wizard and `vts project` run (`docs/design/app.md` 2 and 3), on a
//! character's project folder.
//!
//! A stage's work never writes into the project while it runs: it makes a
//! result in memory (`vts_project::Staged`) and commits it at the end,
//! against the inputs it started from, so files on disk are always what
//! `project.json` records and a result made from a picture that changed
//! meanwhile is refused rather than kept.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use anyhow::Context as _;
use serde_json::Value;
use vts_layers::LayerSet;
use vts_persona::llm::{ApiKey, Client, Endpoint, Timeouts, UreqTransport};
use vts_persona::{Card, DraftHints, DraftOptions, PersonaError, Refine};
use vts_project::{
    Fingerprints, PersonaOutput, ProjectDir, Stage, Staged, VOICE_CLIP, VoiceOutput, find_seethrough_output,
    import_layers,
};
use vts_voice::codec::{SampleFormat, Wav};
use vts_voice::{Checkpoint, DeviceChoice, LoadOptions, SpeakOptions, Speaker, VoiceDesigner, VoiceProfile};

use crate::jobs::Progress;

/// Opens the character in `root` and takes in what changed on disk since
/// it was saved; a card edited by hand brings its voice description along.
pub fn open(root: &Path) -> anyhow::Result<ProjectDir> {
    let mut project =
        ProjectDir::open(root).with_context(|| format!("cannot open the character in {}", root.display()))?;
    project.sync()?;
    let description = std::fs::read(project.layout().persona())
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .and_then(|value| Card::from_value_unchecked(value).ok())
        .map(|card| card.voice.instruction());
    if let Some(description) = description {
        project.fix_voice_description(&description)?;
    }
    Ok(project)
}

/// Commits `staged` to the character in `root` as made from `inputs`.
fn commit(root: &Path, staged: Staged, inputs: Fingerprints, note: &str) -> anyhow::Result<()> {
    let mut project = open(root)?;
    project.commit(staged.made_from(inputs), note)?;
    Ok(())
}

/// The inputs `stage` would be made from now, once it may run.
fn inputs_for(root: &Path, stage: Stage) -> anyhow::Result<(ProjectDir, Fingerprints)> {
    let project = open(root)?;
    project.project().can_run(stage)?;
    let inputs = project.project().current_inputs(stage);
    Ok((project, inputs))
}

/// The extension a picture's bytes are stored under, when they are a
/// picture the app reads.
fn picture_extension(bytes: &[u8]) -> Option<&'static str> {
    match image::guess_format(bytes).ok()? {
        image::ImageFormat::Png => Some("png"),
        image::ImageFormat::Jpeg => Some("jpg"),
        image::ImageFormat::WebP => Some("webp"),
        _ => None,
    }
}

/// A file name's stem as a safe file name: its letters, digits, `-` and
/// `_`, 60 at most.
fn safe_stem(file_name: &str) -> String {
    let stem = Path::new(file_name).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let stem: String = stem.chars().filter(|c| c.is_alphanumeric() || matches!(c, '-' | '_')).take(60).collect();
    if stem.is_empty() { "picture".to_owned() } else { stem }
}

/// A folder of this process's own in the temporary folder, removed when
/// dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> anyhow::Result<Self> {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("vts-web-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).with_context(|| format!("cannot create {}", dir.display()))?;
        Ok(Self(dir))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Takes an uploaded picture (`bytes`, named `file_name` on the user's
/// machine) as the character's picture. It is decoded first, so a file
/// that is not a picture is refused before anything is written.
pub fn set_picture(root: &Path, file_name: &str, bytes: &[u8]) -> anyhow::Result<[u32; 2]> {
    let extension = picture_extension(bytes).context("this file is not a PNG, JPEG or WebP picture")?;
    let image = image::load_from_memory(bytes).context("this picture cannot be read")?;
    let scratch = Scratch::new()?;
    let path = scratch.0.join(format!("{}.{extension}", safe_stem(file_name)));
    std::fs::write(&path, bytes).with_context(|| format!("cannot write {}", path.display()))?;
    open(root)?.set_picture(&path)?;
    Ok([image.width(), image.height()])
}

/// A See-through checkout the layer split can run from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeeThrough {
    pub dir: PathBuf,
    /// Its own Python (`.venv`), or the system's when it has none.
    pub python: PathBuf,
    /// Whether `python` is the checkout's own environment.
    pub own_python: bool,
}

/// The script that splits one picture, inside a See-through checkout.
pub const SEETHROUGH_SCRIPT: &str = "inference/scripts/inference_psd_quantized.py";

impl SeeThrough {
    /// The checkout in `dir`, if it is one.
    pub fn at(dir: &Path) -> Result<Self, String> {
        if !dir.join(SEETHROUGH_SCRIPT).is_file() {
            return Err(format!("{} is not a See-through checkout (no {SEETHROUGH_SCRIPT} in it)", dir.display()));
        }
        let own = if cfg!(windows) { ".venv/Scripts/python.exe" } else { ".venv/bin/python" };
        let own = dir.join(own);
        Ok(if own.is_file() {
            Self { dir: dir.to_owned(), python: own, own_python: true }
        } else {
            let system = if cfg!(windows) { "python" } else { "python3" };
            Self { dir: dir.to_owned(), python: PathBuf::from(system), own_python: false }
        })
    }

    /// The command that splits `picture` into `out`.
    fn command(&self, picture: &Path, out: &Path) -> Command {
        let mut command = Command::new(&self.python);
        command.arg(SEETHROUGH_SCRIPT).arg("--srcp").arg(picture).arg("--save_dir").arg(out).current_dir(&self.dir);
        command
    }
}

/// Whether See-through's tag layers in `dir` were written at `since` or
/// later (allowing for file systems that keep times to the second or two).
fn written_since(dir: &Path, since: std::time::SystemTime) -> bool {
    let since = since.checked_sub(Duration::from_secs(2)).unwrap_or(since);
    ["face.png", "eyewhite.png"].iter().all(|name| {
        std::fs::metadata(dir.join(name)).and_then(|m| m.modified()).is_ok_and(|modified| modified >= since)
    })
}

/// Splits the character's picture into layers with See-through, then
/// imports what it wrote: only output written by this run.
pub fn split(root: &Path, seethrough: &SeeThrough, progress: &Progress) -> anyhow::Result<String> {
    let (project, inputs) = inputs_for(root, Stage::Layers)?;
    let picture = project.picture_path().context("the character has no picture")?;
    let picture = std::path::absolute(&picture).with_context(|| format!("cannot find {}", picture.display()))?;
    let out = project.layout().seethrough_dir();
    let out = std::path::absolute(&out).with_context(|| format!("cannot find {}", out.display()))?;
    std::fs::create_dir_all(&out).with_context(|| format!("cannot create {}", out.display()))?;
    drop(project);
    progress.line("starting See-through (the first lines take a minute: it loads its models)");
    let started = std::time::SystemTime::now();
    crate::process::run(seethrough.command(&picture, &out), "the layer split (See-through)", progress)?;
    anyhow::ensure!(!progress.cancelled(), "stopped");
    let found = find_seethrough_output(&out)?
        .with_context(|| format!("See-through wrote no layers (face.png, eyewhite.png) in {}", out.display()))?;
    anyhow::ensure!(
        written_since(&found, started),
        "See-through wrote no new layers: the newest in {} are from an earlier run",
        out.display()
    );
    import_from(root, &found, inputs, progress)
}

/// Imports layers from `source`: See-through output or a layer set.
pub fn import(root: &Path, source: &Path, progress: &Progress) -> anyhow::Result<String> {
    let (_, inputs) = inputs_for(root, Stage::Layers)?;
    import_from(root, source, inputs, progress)
}

fn import_from(root: &Path, source: &Path, inputs: Fingerprints, progress: &Progress) -> anyhow::Result<String> {
    let project = open(root)?;
    let width = project.project().settings.layers.width;
    progress.line(format!("reading {}", source.display()));
    let imported = import_layers(source, width)?;
    anyhow::ensure!(!progress.cancelled(), "stopped");
    progress.line(format!("encoding {} layers", imported.set.len()));
    let staged = Staged::layers(&imported.set, imported.mapping.as_deref())?;
    let note = format!("imported from {}", project.layout().note_name(&imported.from));
    let kept = project.layout().source_text(source);
    drop(project);
    commit(root, staged, inputs, &note)?;
    open(root)?.update_settings(|s| s.layers.source = Some(kept))?;
    let missing = imported.set.missing_required();
    Ok(if missing.is_empty() {
        format!("{} layers are ready to check", imported.set.len())
    } else {
        let names: Vec<String> = missing.iter().map(ToString::to_string).collect();
        format!("{} layers are ready to check, but these are missing: {}", imported.set.len(), names.join(", "))
    })
}

/// Rigs the character's layers with its rig settings.
pub fn rig(root: &Path, progress: &Progress) -> anyhow::Result<String> {
    let (project, inputs) = inputs_for(root, Stage::Rig)?;
    let settings = project.project().settings.rig.clone();
    progress.line("reading the layers");
    let set = LayerSet::load_dir(&project.layout().layers_dir())?;
    #[allow(clippy::needless_update, reason = "options the rigger adds later keep their defaults")]
    let options = vts_rig::Options {
        name: project.project().model_name().to_owned(),
        texture_scale: settings.texture_scale,
        check_folds: settings.check_folds,
        ..vts_rig::Options::default()
    };
    drop(project);
    progress.line(if options.check_folds { "rigging, and checking that nothing folds" } else { "rigging" });
    let rigged = vts_rig::rig(&set, &options)?;
    anyhow::ensure!(!progress.cancelled(), "stopped");
    let report = serde_json::to_string_pretty(&rigged.report).context("cannot write the rig report")?;
    let staged = Staged::model(&rigged.model, &report)?;
    commit(root, staged, inputs, &format!("texture scale {}", settings.texture_scale))?;
    let warnings = rigged.report.warnings.len() + rigged.report.folds.len();
    Ok(match warnings {
        0 => "The rig is ready to check".to_owned(),
        1 => "The rig is ready to check, with 1 warning".to_owned(),
        n => format!("The rig is ready to check, with {n} warnings"),
    })
}

/// The LLM server to ask, with the key to use (if any).
#[derive(Clone)]
pub struct Llm {
    pub base_url: String,
    pub model: String,
    pub key: Option<ApiKey>,
}

impl Llm {
    /// A client for the server. `patient`: a local model reading a
    /// picture on a CPU takes minutes; a probe does not wait.
    pub fn client(&self, patient: bool) -> anyhow::Result<Client<UreqTransport>> {
        anyhow::ensure!(!self.base_url.trim().is_empty(), "no language model server is set: choose one in Setup");
        anyhow::ensure!(
            !self.model.trim().is_empty(),
            "no model is chosen on the language model server: choose one in Setup"
        );
        let endpoint = Endpoint::new(self.base_url.trim(), self.model.trim()).with_api_key(self.key.clone());
        let timeouts = if patient {
            Timeouts {
                request: Duration::from_secs(1200),
                stream_idle: Duration::from_secs(300),
                ..Timeouts::default()
            }
        } else {
            Timeouts {
                connect: Duration::from_millis(700),
                request: Duration::from_secs(3),
                stream_idle: Duration::from_secs(3),
            }
        };
        Ok(Client::with_transport(endpoint, UreqTransport::new(timeouts)))
    }

    /// The models the server at `base_url` offers, asked without patience
    /// (a server that is not there answers at once).
    pub fn models_at(base_url: &str, key: Option<ApiKey>) -> anyhow::Result<Vec<String>> {
        let probe = Llm { base_url: base_url.to_owned(), model: "-".to_owned(), key };
        Ok(probe.client(false)?.list_models()?)
    }
}

/// What the persona stage writes for `card`.
fn persona_output(card: &Card) -> anyhow::Result<PersonaOutput> {
    let mut json = card.to_json()?;
    json.push('\n');
    Ok(PersonaOutput { card: json.into_bytes(), voice_description: card.voice.instruction() })
}

/// The rules the card `value` breaks, as `path: message` lines.
pub fn card_issues(value: &Value) -> Vec<String> {
    match Card::from_value_unchecked(value.clone()) {
        Ok(card) => card.issues().iter().map(ToString::to_string).collect(),
        Err(error) => vec![error.to_string()],
    }
}

/// How a draft ended.
#[derive(Debug, Clone, PartialEq)]
pub enum Drafted {
    /// The card is the character's persona, waiting for a check.
    Saved(String),
    /// The model's card still breaks rules after its repairs: it is not
    /// written, and waits to be finished by hand.
    Unfinished { value: Value, issues: Vec<String> },
}

/// Drafts the card from the picture with the vision model, the user's
/// hints and the feedback left since the last draft.
pub fn draft(root: &Path, mut hints: DraftHints, llm: &Llm, progress: &Progress) -> anyhow::Result<Drafted> {
    let client = llm.client(true)?;
    let (project, inputs) = inputs_for(root, Stage::Persona)?;
    let input = project.persona_input()?;
    drop(project);
    if hints.name.as_deref().is_none_or(|n| n.trim().is_empty()) {
        hints.name = Some(input.name.clone());
    }
    let bytes = std::fs::read(&input.picture).with_context(|| format!("cannot read {}", input.picture.display()))?;
    let image = vts_persona::prepare_image(&bytes, vts_persona::DEFAULT_MAX_SIDE)?;
    if !input.feedback.is_empty() {
        let feedback = input.feedback.join("; ");
        hints.vibe = Some(match hints.vibe.take().filter(|v| !v.trim().is_empty()) {
            Some(vibe) => format!("{vibe}. Feedback on the last draft: {feedback}"),
            None => format!("Feedback on the last draft: {feedback}"),
        });
    }
    progress.line(format!("{} is reading the picture and writing the card (a local model takes a minute)", llm.model));
    match vts_persona::draft(&client, &image, &hints, &DraftOptions::default()) {
        Ok(draft) => {
            anyhow::ensure!(!progress.cancelled(), "stopped");
            let staged = Staged::persona(&persona_output(&draft.card)?);
            commit(root, staged, inputs, &format!("drafted by {}", llm.model))?;
            Ok(Drafted::Saved("The persona is drafted: read it, change what you like, then approve it".to_owned()))
        }
        Err(PersonaError::Invalid { value, issues, .. }) => {
            anyhow::ensure!(!progress.cancelled(), "stopped");
            Ok(Drafted::Unfinished { value, issues: issues.iter().map(ToString::to_string).collect() })
        }
        Err(error) => Err(error.into()),
    }
}

/// Saves an edited card as the persona, if it follows the card's rules;
/// otherwise the rules it breaks.
pub fn save_card(root: &Path, value: &Value) -> anyhow::Result<Result<(), Vec<String>>> {
    let issues = card_issues(value);
    if !issues.is_empty() {
        return Ok(Err(issues));
    }
    let card = Card::from_value_unchecked(value.clone())?;
    let mut project = open(root)?;
    project.project().can_run(Stage::Persona)?;
    project.set_persona(&persona_output(&card)?, "edited in the browser")?;
    Ok(Ok(()))
}

/// Rewrites the part of the saved card at `path` from `feedback`; the rest
/// stays as it is.
pub fn refine(root: &Path, path: &str, feedback: &str, llm: &Llm, progress: &Progress) -> anyhow::Result<String> {
    let client = llm.client(true)?;
    let (project, inputs) = inputs_for(root, Stage::Persona)?;
    // Rewriting is how a card that breaks a rule gets fixed, so the card
    // is read as it is.
    let card = Card::load_unchecked(&project.layout().persona())?;
    let image = match project.picture_path() {
        Some(picture) => Some(vts_persona::prepare_image(&std::fs::read(&picture)?, vts_persona::DEFAULT_MAX_SIDE)?),
        None => None,
    };
    drop(project);
    progress.line(format!("{} is rewriting {path}", llm.model));
    let request = Refine { path: path.parse()?, feedback: feedback.to_owned(), image };
    let refined = vts_persona::refine(&client, &card, &request, &DraftOptions::default())?;
    anyhow::ensure!(!progress.cancelled(), "stopped");
    let staged = Staged::persona(&persona_output(&refined.card)?);
    commit(root, staged, inputs, &format!("{path} rewritten: {}", feedback.trim()))?;
    Ok(format!("Rewrote {path}: read it, then approve the persona"))
}

/// The voice models stay loaded between jobs (a Base model takes seconds
/// to load and 2.4 GB or more), one at a time, with the device choice it
/// was loaded for.
pub type VoiceCache = Arc<Mutex<Option<(DeviceChoice, Speaker)>>>;

fn lock(cache: &VoiceCache) -> MutexGuard<'_, Option<(DeviceChoice, Speaker)>> {
    cache.lock().unwrap_or_else(|e| e.into_inner())
}

/// Drops the loaded voice model (before something else needs its memory).
pub fn unload_voice(cache: &VoiceCache) {
    *lock(cache) = None;
}

/// What a voice is designed from, beyond the persona's description.
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceRequest {
    /// The sample sentence; empty: the card's first example line.
    pub text: String,
    /// The sample's language; `None`: the card's usual one.
    pub language: Option<vts_persona::Language>,
    pub seed: u64,
    /// The Base model the voice is prepared for, to speak it afterwards.
    pub base: Checkpoint,
    pub device: DeviceChoice,
}

fn load_options(choice: DeviceChoice) -> anyhow::Result<(LoadOptions, String)> {
    let options = LoadOptions::choose(choice)?;
    let place = format!("the {} ({:?})", vts_voice::describe_device(&options.device), options.dtype);
    Ok((options, place))
}

/// Where a checkpoint is, or how to get it.
fn locate(checkpoint: Checkpoint) -> anyhow::Result<PathBuf> {
    checkpoint.locate().with_context(|| {
        format!(
            "{} is not downloaded yet: run `hf download {}` (Setup lists what is missing)",
            checkpoint.repo_id(),
            checkpoint.repo_id()
        )
    })
}

/// The cached Base model if it is `checkpoint` on `device`, else that one
/// loaded (the other dropped first, so two never share memory).
fn speaker(
    cache: &VoiceCache,
    checkpoint: Checkpoint,
    device: DeviceChoice,
    progress: &Progress,
) -> anyhow::Result<()> {
    let mut slot = lock(cache);
    if slot.as_ref().is_some_and(|(d, s)| s.checkpoint() == checkpoint && *d == device) {
        return Ok(());
    }
    *slot = None;
    let (options, place) = load_options(device)?;
    progress.line(format!("loading {} on {place}", checkpoint.repo_id()));
    *slot = Some((device, Speaker::load(checkpoint, Some(&locate(checkpoint)?), &options)?));
    Ok(())
}

fn voice_language(language: vts_persona::Language) -> vts_voice::Language {
    match language {
        vts_persona::Language::Korean => vts_voice::Language::Korean,
        vts_persona::Language::Japanese => vts_voice::Language::Japanese,
    }
}

/// The card's example lines in `language`.
pub fn examples(card: &Card, language: vts_persona::Language) -> &[String] {
    match language {
        vts_persona::Language::Korean => &card.speech_ko.examples,
        vts_persona::Language::Japanese => &card.speech_ja.examples,
    }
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

/// Designs the voice: the VoiceDesign model speaks the sample sentence in
/// the described voice, the clip becomes the voice, and the Base model's
/// embedding and the clip's frames make it ready to speak anything.
pub fn design_voice(
    root: &Path,
    request: &VoiceRequest,
    cache: &VoiceCache,
    progress: &Progress,
) -> anyhow::Result<String> {
    let (project, inputs) = inputs_for(root, Stage::Voice)?;
    let input = project.voice_input()?;
    drop(project);
    let card = Card::load_unchecked(&input.card)?;
    let language = request.language.unwrap_or(card.default_language);
    let text = match request.text.trim() {
        "" => examples(&card, language).first().cloned().context("write a sample sentence first")?,
        text => text.to_owned(),
    };
    let description = design_description(&input.voice_description, &input.feedback);
    let name = Some(card.name.romanized.trim()).filter(|n| !n.is_empty()).unwrap_or("voice").to_owned();
    let dir = locate(Checkpoint::VoiceDesign1_7B)?;
    // The 1.7B designer and a Base model need not share memory.
    unload_voice(cache);
    let (options, place) = load_options(request.device)?;
    progress.line(format!("loading the voice designer (Qwen3-TTS 1.7B VoiceDesign) on {place}"));
    let designer = VoiceDesigner::load(Some(&dir), &options)?;
    let options = SpeakOptions { seed: request.seed, ..SpeakOptions::default() };
    let most = designer.max_frames(&text, &options) as f64 / vts_voice::FRAME_RATE;
    let (mut profile, sample) = designer.design_with_progress(
        &name,
        &description,
        &text,
        voice_language(language),
        VOICE_CLIP,
        &options,
        |frames| {
            if frames % 5 == 0 {
                let secs = frames as f64 / vts_voice::FRAME_RATE;
                progress.line(format!("speaking the sample: {secs:.1} s of audio so far (at most {most:.0} s)"));
            }
            !progress.cancelled()
        },
    )?;
    anyhow::ensure!(!progress.cancelled(), "stopped");
    anyhow::ensure!(!sample.audio.samples.is_empty(), "the model said nothing: try another seed");
    drop(designer);
    speaker(cache, request.base, request.device, progress)?;
    progress.line("making the voice reusable");
    lock(cache).as_ref().context("no Base model")?.1.prepare(&mut profile, &sample.audio)?;
    anyhow::ensure!(!progress.cancelled(), "stopped");
    let clip = Wav::mono(sample.audio.sample_rate, sample.audio.samples.clone()).to_bytes(SampleFormat::Pcm16);
    let output = VoiceOutput { profile: (profile.to_json() + "\n").into_bytes(), clip: Some(clip) };
    let cut = if sample.generation.finished { "" } else { ", cut at the length limit" };
    let note = format!("designed with seed {} ({:.1} s{cut})", request.seed, sample.audio.duration_secs());
    commit(root, Staged::voice(&output), inputs, &note)?;
    Ok("The voice is ready: listen to it, then approve it or design another".to_owned())
}

/// A recording to use as the character's voice.
#[derive(Debug, Clone, PartialEq)]
pub struct OwnVoice {
    /// The recording, mono at the voice model's 24 kHz.
    pub samples: Vec<f32>,
    /// What it says; empty: the app listens to it.
    pub text: String,
    /// The language spoken in it; `None`: the card's usual one.
    pub language: Option<vts_persona::Language>,
    pub base: Checkpoint,
    pub device: DeviceChoice,
}

/// The shortest and longest recording that makes a voice, in seconds:
/// enough to hear the voice, and no more than the model reads with every
/// line it speaks.
pub const OWN_VOICE_SECONDS: (f64, f64) = (2.0, 20.0);

/// An uploaded recording as mono samples at 24 kHz: 16-bit samples at
/// `pcm_rate` as the page sends them (it decodes whatever the browser
/// plays), or else a WAV file.
pub fn clip_samples(bytes: &[u8], pcm_rate: Option<u32>) -> anyhow::Result<Vec<f32>> {
    let (samples, rate) = match pcm_rate {
        Some(rate) => {
            let samples: Vec<f32> =
                bytes.as_chunks::<2>().0.iter().map(|pair| f32::from(i16::from_le_bytes(*pair)) / 32768.0).collect();
            (samples, rate)
        }
        None => {
            let wav = Wav::from_bytes(bytes).ok().context(
                "that file is not a WAV recording (with the page's script on, any audio the browser plays is read)",
            )?;
            (wav.to_mono(), wav.sample_rate)
        }
    };
    anyhow::ensure!((8_000..=192_000).contains(&rate), "the recording's sample rate {rate} is not one the app reads");
    let seconds = samples.len() as f64 / f64::from(rate);
    let (least, most) = OWN_VOICE_SECONDS;
    anyhow::ensure!(
        seconds >= least,
        "the recording is {seconds:.1} s long: use at least {least:.0} seconds of speech"
    );
    anyhow::ensure!(seconds <= most, "the recording is {seconds:.0} s long: use at most {most:.0} seconds");
    anyhow::ensure!(samples.iter().all(|s| s.is_finite()), "the recording holds samples that are not numbers");
    anyhow::ensure!(samples.iter().any(|s| s.abs() > 0.01), "the recording is silent");
    Ok(crate::talk::resample(&samples, rate, vts_voice::SAMPLE_RATE))
}

/// Makes a recording the character's voice: the clip becomes the voice's
/// reference with what it says (heard by `hear` when not given), and the
/// Base model's embedding and the clip's frames make it ready to speak
/// anything.
pub fn own_voice(
    root: &Path,
    request: &OwnVoice,
    cache: &VoiceCache,
    hear: &dyn Fn(&[f32], vts_persona::Language) -> anyhow::Result<String>,
    progress: &Progress,
) -> anyhow::Result<String> {
    let (project, inputs) = inputs_for(root, Stage::Voice)?;
    let input = project.voice_input()?;
    drop(project);
    let card = Card::load_unchecked(&input.card)?;
    let language = request.language.unwrap_or(card.default_language);
    let name = Some(card.name.romanized.trim()).filter(|n| !n.is_empty()).unwrap_or("voice").to_owned();
    let audio = vts_voice::Audio::new(request.samples.clone(), vts_voice::SAMPLE_RATE);
    let text = match request.text.trim() {
        "" => {
            progress.line("listening to what the recording says");
            let heard = hear(&audio.samples, language).context("the recording could not be listened to")?;
            anyhow::ensure!(
                !heard.trim().is_empty(),
                "no speech was heard in the recording: write what it says, or use another"
            );
            heard.trim().to_owned()
        }
        text => text.to_owned(),
    };
    anyhow::ensure!(!progress.cancelled(), "stopped");
    let mut profile = VoiceProfile::new(name);
    profile.reference = Some(vts_voice::ReferenceClip {
        audio: VOICE_CLIP.to_owned(),
        text: text.clone(),
        language: voice_language(language),
        seed: None,
        frames: Vec::new(),
    });
    speaker(cache, request.base, request.device, progress)?;
    progress.line("making the voice reusable");
    lock(cache).as_ref().context("no Base model")?.1.prepare(&mut profile, &audio)?;
    anyhow::ensure!(!progress.cancelled(), "stopped");
    let clip = Wav::mono(audio.sample_rate, audio.samples.clone()).to_bytes(SampleFormat::Pcm16);
    let output = VoiceOutput { profile: (profile.to_json() + "\n").into_bytes(), clip: Some(clip) };
    let note = format!("from a recording ({:.1} s) that says: {text}", audio.duration_secs());
    commit(root, Staged::voice(&output), inputs, &note)?;
    Ok(format!(
        "The recording is the voice now. The app took it to say: \"{text}\". Have it say a line, then approve it"
    ))
}

/// A line said in the character's voice, to hear how it speaks.
#[derive(Debug, Clone, PartialEq)]
pub struct Take {
    pub text: String,
    /// The WAV file's bytes (24 kHz, 16-bit).
    pub wav: Vec<u8>,
    /// How long saying it took.
    pub seconds: f32,
    pub audio_seconds: f32,
}

/// Says `text` in the character's voice with the `base` model (the voice
/// reused, as it will speak when talking). The voice itself never changes.
pub fn say(
    root: &Path,
    text: &str,
    language: vts_persona::Language,
    base: Checkpoint,
    device: DeviceChoice,
    cache: &VoiceCache,
    progress: &Progress,
) -> anyhow::Result<Take> {
    anyhow::ensure!(!text.trim().is_empty(), "write something to say");
    let layout = open(root)?.layout().clone();
    let mut profile = VoiceProfile::load(layout.voice())?;
    speaker(cache, base, device, progress)?;
    let slot = lock(cache);
    let (_, speaker) = slot.as_ref().context("no Base model")?;
    let needs_frames = profile.reference.as_ref().is_some_and(|r| r.frames.is_empty());
    if profile.embedding(base.repo_id()).is_none() || needs_frames {
        // Prepared in memory only: writing it would change the voice.
        progress.line(format!("preparing the voice for {}", base.repo_id()));
        let clip = profile.reference_audio(layout.root())?;
        speaker.prepare(&mut profile, &clip)?;
    }
    let started = std::time::Instant::now();
    let mut samples = 0usize;
    let language = voice_language(language);
    let utterance = speaker.speak_stream(text, language, &profile, &SpeakOptions::default(), 4, |chunk| {
        samples += chunk.len();
        progress.line(format!("{:.1} s of audio so far", samples as f64 / f64::from(vts_voice::SAMPLE_RATE)));
        !progress.cancelled()
    })?;
    anyhow::ensure!(!progress.cancelled(), "stopped");
    let audio_seconds = utterance.audio.duration_secs() as f32;
    let wav = Wav::mono(utterance.audio.sample_rate, utterance.audio.samples).to_bytes(SampleFormat::Pcm16);
    Ok(Take { text: text.trim().to_owned(), wav, seconds: started.elapsed().as_secs_f32(), audio_seconds })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_recording_is_read_as_samples_at_the_voice_models_rate() {
        let tone = |seconds: f64, rate: u32| -> Vec<f32> {
            (0..(seconds * f64::from(rate)) as usize).map(|i| (i as f32 * 0.05).sin() * 0.5).collect()
        };
        let pcm = |samples: &[f32]| -> Vec<u8> {
            samples.iter().flat_map(|s| ((s * 32767.0) as i16).to_le_bytes()).collect()
        };
        let read = clip_samples(&pcm(&tone(3.0, 24_000)), Some(24_000)).unwrap();
        assert_eq!(read.len(), 72_000);
        let wav = Wav::mono(48_000, tone(4.0, 48_000)).to_bytes(SampleFormat::Pcm16);
        assert_eq!(clip_samples(&wav, None).unwrap().len(), 96_000, "a WAV file, brought to 24 kHz");
        let why = |result: anyhow::Result<Vec<f32>>| result.unwrap_err().to_string();
        assert!(why(clip_samples(b"ID3 not a wav", None)).contains("not a WAV recording"));
        assert!(why(clip_samples(&pcm(&tone(1.0, 24_000)), Some(24_000))).contains("at least 2 seconds"));
        assert!(why(clip_samples(&pcm(&tone(21.0, 24_000)), Some(24_000))).contains("at most 20 seconds"));
        assert!(why(clip_samples(&pcm(&vec![0.0; 72_000]), Some(24_000))).contains("silent"));
        assert!(why(clip_samples(&pcm(&tone(3.0, 24_000)), Some(100))).contains("sample rate"));
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("vts-web-stages-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn png(width: u32, height: u32) -> Vec<u8> {
        let image = image::RgbaImage::from_pixel(width, height, image::Rgba([200, 120, 90, 255]));
        let mut bytes = Vec::new();
        image::DynamicImage::ImageRgba8(image)
            .write_to(&mut std::io::Cursor::new(&mut bytes), image::ImageFormat::Png)
            .unwrap();
        bytes
    }

    #[test]
    fn an_uploaded_picture_is_decoded_before_it_is_taken() {
        let dir = scratch("picture");
        let root = dir.join("kemo");
        ProjectDir::create(&root, "Kemo").unwrap();
        assert!(set_picture(&root, "notes.png", b"not a picture").is_err());
        assert!(set_picture(&root, "cut.png", &png(8, 8)[..40]).is_err(), "a picture cut short");
        assert!(!root.join("picture.png").exists());
        // The name on the user's machine never becomes a path here.
        assert_eq!(set_picture(&root, "../../x/ke mo.exe", &png(64, 48)).unwrap(), [64, 48]);
        let project = open(&root).unwrap();
        assert_eq!(project.project().picture.as_deref(), Some("picture.png"));
        assert_eq!(project.project().status(Stage::Picture), vts_project::Status::Ready);
        let entries: Vec<_> = std::fs::read_dir(&root).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(entries.len(), 2, "the picture and project.json only: {entries:?}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn file_names_from_outside_are_made_safe() {
        assert_eq!(safe_stem("../../etc/pass wd.png"), "passwd");
        assert_eq!(safe_stem("루나_01.webp"), "루나_01");
        assert_eq!(safe_stem(".."), "picture");
        assert_eq!(picture_extension(&png(2, 2)), Some("png"));
        assert_eq!(picture_extension(b"GIF89a"), None);
    }

    #[test]
    fn a_checkout_is_told_from_any_folder() {
        let dir = scratch("seethrough");
        assert!(SeeThrough::at(&dir).unwrap_err().contains("is not a See-through checkout"));
        std::fs::create_dir_all(dir.join("inference/scripts")).unwrap();
        std::fs::write(dir.join(SEETHROUGH_SCRIPT), "").unwrap();
        let found = SeeThrough::at(&dir).unwrap();
        assert!(!found.own_python, "no environment of its own: the system's Python");
        #[cfg(unix)]
        {
            std::fs::create_dir_all(dir.join(".venv/bin")).unwrap();
            std::fs::write(dir.join(".venv/bin/python"), "").unwrap();
            let found = SeeThrough::at(&dir).unwrap();
            assert!(found.own_python && found.python == dir.join(".venv/bin/python"));
            let command = found.command(Path::new("/p/picture.png"), Path::new("/p/out $(x)"));
            let args: Vec<_> = command.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
            assert_eq!(args, [SEETHROUGH_SCRIPT, "--srcp", "/p/picture.png", "--save_dir", "/p/out $(x)"]);
            assert_eq!(command.get_current_dir(), Some(dir.as_path()));
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn nothing_runs_before_its_inputs_are_approved() {
        let dir = scratch("order");
        let root = dir.join("kemo");
        ProjectDir::create(&root, "Kemo").unwrap();
        let progress = Progress::default();
        assert!(rig(&root, &progress).is_err(), "no layers yet");
        set_picture(&root, "kemo.png", &png(64, 64)).unwrap();
        let error = import(&root, &dir, &progress).unwrap_err();
        assert!(error.to_string().contains("approved"), "the picture is not approved yet: {error}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_design_takes_the_feedback_on_the_last_voice() {
        assert_eq!(design_description(" a bright voice ", &[]), "a bright voice");
        let feedback = ["lower".to_owned(), "calmer, please".to_owned()];
        assert_eq!(design_description("a bright voice\n", &feedback), "a bright voice lower calmer, please");
    }

    /// The whole avatar side on the sample See-through output, when it is
    /// there: import, approve, rig.
    #[test]
    fn the_sample_layers_import_and_rig() {
        let sample = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../workspace/e2e-1204/seethrough/kemo");
        let picture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../workspace/e2e-1204/kemo.png");
        if !sample.join("face.png").is_file() || !picture.is_file() {
            return eprintln!("skipped: no sample See-through output at {}", sample.display());
        }
        let dir = scratch("sample");
        let root = dir.join("kemo");
        ProjectDir::create(&root, "Kemo").unwrap();
        set_picture(&root, "kemo.png", &std::fs::read(&picture).unwrap()).unwrap();
        open(&root).unwrap().approve(Stage::Picture).unwrap();
        let progress = Progress::default();
        let message = import(&root, &sample, &progress).unwrap();
        assert!(message.ends_with("layers are ready to check"), "{message}");
        assert!(rig(&root, &progress).is_err(), "the layers wait for a check");
        open(&root).unwrap().approve(Stage::Layers).unwrap();
        let message = rig(&root, &progress).unwrap();
        assert!(message.starts_with("The rig is ready to check"), "{message}");
        let project = open(&root).unwrap();
        assert_eq!(project.project().status(Stage::Rig), vts_project::Status::Ready);
        assert!(project.layout().model().is_file());
        std::fs::remove_dir_all(dir).unwrap();
    }
}

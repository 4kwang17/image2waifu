//! What the wizard's jobs do off the UI thread: read and write a stage's
//! files through the project's [`Layout`] and prepare what its step shows.
//! The UI thread then records the result in the project and uploads the
//! textures ([`super::Open::apply`]).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::Context as _;
use eframe::egui;
use serde_json::Value;
use vts_layers::LayerSet;
use vts_model::Model;
use vts_persona::llm::{ApiKey, Client, Endpoint, Timeouts, UreqTransport};
use vts_persona::{Card, DraftHints, DraftOptions, PersonaError, Refine};
use vts_project::{
    Fingerprint, Fingerprints, Layout, PersonaInput, PersonaOutput, RigSettings, Stage, VOICE_CLIP, VoiceOutput,
    import_layers, output,
};
use vts_voice::codec::{SampleFormat, Wav};
use vts_voice::{Checkpoint, DeviceChoice, LoadOptions, SpeakOptions, Speaker, VoiceDesigner, VoiceProfile};

use super::audio::Clip;
use super::images::{self, THUMB_SIDE, VIEW_SIDE};
use super::jobs::Progress;

/// A job's result.
pub enum Done {
    /// The picture, and the new one to record if it was just chosen.
    Picture { record: Option<PictureRecord>, view: PictureData },
    /// The layers, and the new ones to record if they were just imported.
    Layers { record: Option<LayersRecord>, view: LayersData },
    /// The model, and the new one to record if it was just rigged.
    Model { record: Option<RigRecord>, model: Box<Model>, view: RigData },
    /// The character card, and the new one to record if it was just drafted
    /// or refined.
    Persona { record: Option<StageRecord>, view: CardData },
    /// A draft that still breaks the card's rules after the repairs: shown
    /// in the editor for the user to finish, not written.
    UnfinishedCard { value: Value, issues: Vec<String> },
    /// The models the LLM server offers.
    Models(Vec<String>),
    /// The voice, and the new one to record if it was just designed.
    Voice { record: Option<StageRecord>, view: Box<VoiceData> },
    /// Something said in the voice, to listen to.
    Take(Take),
}

/// A new result of the persona or voice stage, written by the job.
pub struct StageRecord {
    pub fingerprints: Fingerprints,
    pub note: String,
}

/// The character card as the editor shows it: the file's JSON (which may
/// break the card's rules if it was edited by hand) and what it breaks.
#[derive(Debug, Clone, PartialEq)]
pub struct CardData {
    pub value: Value,
    pub issues: Vec<String>,
    pub fingerprint: Fingerprint,
}

/// The voice profile and its clip.
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceData {
    pub name: String,
    pub description: String,
    /// The clip's transcript, language and seed.
    pub text: String,
    pub language: String,
    pub seed: Option<u64>,
    /// The Base models the voice is prepared for.
    pub prepared: Vec<String>,
    pub clip: Option<Clip>,
    pub fingerprint: Fingerprint,
}

/// Text said in the voice by a Base model.
#[derive(Debug, Clone, PartialEq)]
pub struct Take {
    pub text: String,
    pub model: &'static str,
    pub clip: Clip,
    /// Generation time.
    pub seconds: f32,
}

pub struct PictureRecord {
    pub name: String,
    pub fingerprints: Fingerprints,
    pub note: String,
}

pub struct LayersRecord {
    pub fingerprints: Fingerprints,
    pub note: String,
    /// The folder imported from, for the next redo.
    pub source: String,
    pub width: u32,
}

pub struct RigRecord {
    pub fingerprints: Fingerprints,
    pub note: String,
    /// The settings it was rigged with.
    pub settings: RigSettings,
}

/// The picture, ready for a texture.
pub struct PictureData {
    pub image: egui::ColorImage,
    pub size: [u32; 2],
    pub bytes: u64,
    pub fingerprint: Fingerprint,
}

/// The layer set, ready for textures.
pub struct LayersData {
    pub canvas: [u32; 2],
    pub layers: Vec<LayerData>,
    pub notes: Notes,
    /// Required roles the set lacks.
    pub missing: Vec<String>,
    pub fingerprint: Fingerprint,
}

pub struct LayerData {
    pub role: String,
    pub image: egui::ColorImage,
    pub thumb: egui::ColorImage,
}

/// What the See-through mapping reported (`mapping.json`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Notes {
    /// Whether the layers came from a mapping at all.
    pub mapped: bool,
    pub merged: Vec<String>,
    pub skipped: Vec<String>,
    pub dropped: Vec<String>,
    pub cleaned: Vec<String>,
}

/// The rig report (`model.rig.json`), as the rig step shows it.
#[derive(Debug, Clone, PartialEq)]
pub struct RigData {
    pub warnings: Vec<String>,
    pub folds: Vec<String>,
    pub fold_poses: u64,
    pub dropped: Vec<String>,
    pub measurements: Vec<(String, f64)>,
    pub parts: usize,
    pub pages: Vec<String>,
    pub fingerprint: Fingerprint,
}

impl Default for RigData {
    fn default() -> Self {
        Self {
            warnings: Vec::new(),
            folds: Vec::new(),
            fold_poses: 0,
            dropped: Vec::new(),
            measurements: Vec::new(),
            parts: 0,
            pages: Vec::new(),
            fingerprint: Fingerprint::of(&[]),
        }
    }
}

/// The fingerprint of `stage`'s files now, which a view is tagged with.
fn fingerprint(layout: &Layout, stage: Stage, picture: Option<&str>) -> anyhow::Result<Fingerprint> {
    let fingerprints = layout.fingerprints(stage, picture)?.with_context(|| format!("the project has no {stage}"))?;
    fingerprints.get(output::FILES).copied().context("no file fingerprint")
}

fn decode(path: &Path) -> anyhow::Result<image::RgbaImage> {
    let reader = image::ImageReader::open(path)
        .and_then(|r| r.with_guessed_format())
        .with_context(|| format!("cannot open {}", path.display()))?;
    Ok(reader.decode().with_context(|| format!("cannot decode {}", path.display()))?.to_rgba8())
}

fn picture_data(path: &Path, fingerprint: Fingerprint) -> anyhow::Result<PictureData> {
    let image = decode(path)?;
    let bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    Ok(PictureData {
        size: [image.width(), image.height()],
        image: images::color_image(&image, 1600),
        bytes,
        fingerprint,
    })
}

/// Checks that `source` decodes as a picture, copies it into the project
/// and prepares it for display.
pub fn choose_picture(layout: &Layout, source: &Path, progress: &Progress) -> anyhow::Result<Done> {
    progress.line(format!("reading {}", source.display()));
    decode(source)?;
    let (name, fingerprints) = layout.write_picture(source)?;
    let fingerprint = fingerprints[output::FILES];
    let view = picture_data(&layout.picture(&name), fingerprint)?;
    let note = format!("from {}", source.display());
    Ok(Done::Picture { record: Some(PictureRecord { name, fingerprints, note }), view })
}

/// The project's picture, for display.
pub fn load_picture(layout: &Layout, name: &str) -> anyhow::Result<Done> {
    let fingerprint = fingerprint(layout, Stage::Picture, Some(name))?;
    Ok(Done::Picture { record: None, view: picture_data(&layout.picture(name), fingerprint)? })
}

/// Imports layers from `source` (See-through output or a layer set), maps
/// them at canvas `width` and writes them into the project.
pub fn import(layout: &Layout, source: &Path, width: u32, progress: &Progress) -> anyhow::Result<Done> {
    progress.line(format!("reading {}", source.display()));
    let imported = import_layers(source, width)?;
    progress.line(match imported.mapping {
        Some(_) => format!("mapped the See-through output in {}", imported.from.display()),
        None => format!("read the layer set in {}", imported.from.display()),
    });
    progress.line(format!("writing {} layers", imported.set.len()));
    let fingerprints = layout.write_layers(&imported.set, imported.mapping.as_deref())?;
    let notes = imported.mapping.as_deref().map(notes_from_json).unwrap_or_default();
    let view = layers_data(&imported.set, notes, fingerprints[output::FILES], progress);
    let note = format!("imported from {}", imported.from.display());
    let record = LayersRecord { fingerprints, note, source: source.display().to_string(), width };
    Ok(Done::Layers { record: Some(record), view })
}

/// Runs the layer split command on the picture, then imports what it wrote.
pub fn split(layout: &Layout, command: &str, picture: &Path, width: u32, progress: &Progress) -> anyhow::Result<Done> {
    let out = seethrough_dir(layout);
    super::command::run(command, picture, &out, layout.root(), progress)?;
    let found = vts_project::find_seethrough_output(&out)?.with_context(|| {
        format!("the command wrote no See-through output (face.png, eyewhite.png) in {}", out.display())
    })?;
    import(layout, &found, width, progress)
}

/// Where the layer split command writes: `<project>/seethrough`.
pub fn seethrough_dir(layout: &Layout) -> PathBuf {
    layout.root().join("seethrough")
}

/// The project's layers, for display.
pub fn load_layers(layout: &Layout, progress: &Progress) -> anyhow::Result<Done> {
    let fingerprint = fingerprint(layout, Stage::Layers, None)?;
    let set = LayerSet::load_dir(&layout.layers_dir())?;
    let notes = std::fs::read_to_string(layout.mapping()).map(|t| notes_from_json(&t)).unwrap_or_default();
    Ok(Done::Layers { record: None, view: layers_data(&set, notes, fingerprint, progress) })
}

fn layers_data(set: &LayerSet, notes: Notes, fingerprint: Fingerprint, progress: &Progress) -> LayersData {
    progress.line("preparing the layer previews");
    let layers = set
        .iter()
        .map(|(role, image)| LayerData {
            role: role.to_string(),
            image: images::color_image(image, VIEW_SIDE),
            thumb: images::color_image(&images::crop_to_content(image), THUMB_SIDE),
        })
        .collect();
    let missing = set.missing_required().iter().map(ToString::to_string).collect();
    LayersData { canvas: [set.width(), set.height()], layers, notes, missing, fingerprint }
}

/// Rigs the project's layers with `settings` (the model named `name`)
/// and writes the model and its report.
pub fn rig(layout: &Layout, name: String, settings: RigSettings, progress: &Progress) -> anyhow::Result<Done> {
    progress.line("reading the layers");
    let set = LayerSet::load_dir(&layout.layers_dir())?;
    #[allow(clippy::needless_update, reason = "options the rigger adds later keep their defaults")]
    let options = vts_rig::Options {
        name,
        texture_scale: settings.texture_scale,
        check_folds: settings.check_folds,
        ..vts_rig::Options::default()
    };
    progress.line(if options.check_folds { "rigging, with the fold check" } else { "rigging" });
    let rigged = vts_rig::rig(&set, &options)?;
    progress.line("writing the model");
    let report = serde_json::to_string_pretty(&rigged.report).context("cannot write the rig report")?;
    let fingerprints = layout.write_model(&rigged.model, &report)?;
    let view = RigData { fingerprint: fingerprints[output::FILES], ..report_from_json(&report) };
    let note = format!(
        "texture scale {}{}",
        settings.texture_scale,
        if settings.check_folds { "" } else { ", no fold check" }
    );
    let record = RigRecord { fingerprints, note, settings };
    Ok(Done::Model { record: Some(record), model: Box::new(rigged.model), view })
}

/// The project's model and its report, for display.
pub fn load_model(layout: &Layout) -> anyhow::Result<Done> {
    let fingerprint = fingerprint(layout, Stage::Rig, None)?;
    let model = Model::load(&layout.model())?;
    let report = std::fs::read_to_string(layout.rig_report()).map(|t| report_from_json(&t)).unwrap_or_default();
    Ok(Done::Model { record: None, model: Box::new(model), view: RigData { fingerprint, ..report } })
}

/// The persona step's LLM server, with the key to use (if any).
#[derive(Clone)]
pub struct LlmEndpoint {
    pub base_url: String,
    pub model: String,
    pub key: Option<ApiKey>,
}

impl LlmEndpoint {
    fn client(&self) -> anyhow::Result<Client<UreqTransport>> {
        anyhow::ensure!(!self.base_url.trim().is_empty(), "set the LLM server's address first");
        anyhow::ensure!(!self.model.trim().is_empty(), "choose the model first (\"List models\" shows the server's)");
        let endpoint = Endpoint::new(self.base_url.trim(), self.model.trim()).with_api_key(self.key.clone());
        // A local model reading a picture on a CPU is slow.
        let timeouts = Timeouts {
            request: Duration::from_secs(1200),
            stream_idle: Duration::from_secs(300),
            ..Timeouts::default()
        };
        Ok(Client::with_transport(endpoint, UreqTransport::new(timeouts)))
    }
}

/// The models the server offers.
pub fn list_models(llm: &LlmEndpoint, progress: &Progress) -> anyhow::Result<Done> {
    progress.line(format!("asking {} for its models", llm.base_url));
    let endpoint = LlmEndpoint { model: "-".into(), ..llm.clone() };
    Ok(Done::Models(endpoint.client()?.list_models()?))
}

/// The card in `bytes` for the editor, with the rules it breaks.
fn card_data(bytes: &[u8], fingerprint: Fingerprint) -> anyhow::Result<CardData> {
    let value: Value = serde_json::from_slice(bytes).context("persona.json is not JSON")?;
    let issues = card_issues(&value);
    Ok(CardData { value, issues, fingerprint })
}

/// The rules the card `value` breaks, as `path: message` lines.
pub fn card_issues(value: &Value) -> Vec<String> {
    match Card::from_value_unchecked(value.clone()) {
        Ok(card) => card.issues().iter().map(ToString::to_string).collect(),
        Err(error) => vec![error.to_string()],
    }
}

/// What the persona stage writes for `card`.
pub fn persona_output(card: &Card) -> anyhow::Result<PersonaOutput> {
    let mut json = card.to_json()?;
    json.push('\n');
    Ok(PersonaOutput { card: json.into_bytes(), voice_description: card.voice.instruction() })
}

/// Writes `card` as the persona's result.
fn write_card(layout: &Layout, card: &Card, note: String) -> anyhow::Result<Done> {
    let output = persona_output(card)?;
    let fingerprints = layout.write_persona(&output)?;
    let view = card_data(&output.card, fingerprints[output::FILES])?;
    Ok(Done::Persona { record: Some(StageRecord { fingerprints, note }), view })
}

/// The project's card, for the editor.
pub fn load_card(layout: &Layout) -> anyhow::Result<Done> {
    let fingerprint = fingerprint(layout, Stage::Persona, None)?;
    let bytes =
        std::fs::read(layout.persona()).with_context(|| format!("cannot read {}", layout.persona().display()))?;
    Ok(Done::Persona { record: None, view: card_data(&bytes, fingerprint)? })
}

/// Drafts the card from the picture with the vision model, the user's hints
/// and the feedback left since the last draft.
pub fn draft_card(
    layout: &Layout,
    input: PersonaInput,
    mut hints: DraftHints,
    llm: LlmEndpoint,
    progress: &Progress,
) -> anyhow::Result<Done> {
    let client = llm.client()?;
    progress.line(format!("reading {}", input.picture.display()));
    let bytes = std::fs::read(&input.picture).with_context(|| format!("cannot read {}", input.picture.display()))?;
    let image = vts_persona::prepare_image(&bytes, vts_persona::DEFAULT_MAX_SIDE)?;
    if !input.feedback.is_empty() {
        let feedback = input.feedback.join("; ");
        hints.vibe = Some(match hints.vibe.take().filter(|v| !v.trim().is_empty()) {
            Some(vibe) => format!("{vibe}. Feedback on the last draft: {feedback}"),
            None => format!("Feedback on the last draft: {feedback}"),
        });
    }
    progress.line(format!("{} is drafting the card from the picture (a local model takes a minute)", llm.model));
    match vts_persona::draft(&client, &image, &hints, &DraftOptions::default()) {
        Ok(draft) => {
            anyhow::ensure!(!progress.cancelled(), "stopped");
            let repairs = match draft.repairs {
                0 => String::new(),
                n => format!(", {n} repair round(s)"),
            };
            write_card(layout, &draft.card, format!("drafted by {}{repairs}", llm.model))
        }
        Err(PersonaError::Invalid { value, issues, .. }) => {
            anyhow::ensure!(!progress.cancelled(), "stopped");
            Ok(Done::UnfinishedCard { value, issues: issues.iter().map(ToString::to_string).collect() })
        }
        Err(error) => Err(error.into()),
    }
}

/// Regenerates the part of the saved card at `path` from `feedback`; the
/// rest stays as it is. `picture`: shown to the model too (appearance).
pub fn refine_card(
    layout: &Layout,
    path: &str,
    feedback: String,
    picture: Option<PathBuf>,
    llm: LlmEndpoint,
    progress: &Progress,
) -> anyhow::Result<Done> {
    let client = llm.client()?;
    let card = Card::load(&layout.persona())?;
    let image = match picture {
        Some(path) => Some(vts_persona::prepare_image(&std::fs::read(&path)?, vts_persona::DEFAULT_MAX_SIDE)?),
        None => None,
    };
    progress.line(format!("{} is rewriting {path}", llm.model));
    let request = Refine { path: path.parse()?, feedback: feedback.clone(), image };
    let refined = vts_persona::refine(&client, &card, &request, &DraftOptions::default())?;
    anyhow::ensure!(!progress.cancelled(), "stopped");
    write_card(layout, &refined.card, format!("{path} rewritten: {}", feedback.trim()))
}

/// The voice models stay loaded between jobs (a Base model takes seconds
/// to load and 2.4 GB or more), one at a time, with the device choice it
/// was loaded for.
pub type VoiceCache = Arc<Mutex<Option<(DeviceChoice, Speaker)>>>;

/// What a voice is designed from.
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceRequest {
    pub name: String,
    pub description: String,
    pub text: String,
    pub language: vts_voice::Language,
    pub seed: u64,
    /// The Base model the voice is prepared for, to speak it afterwards.
    pub base: Checkpoint,
    /// Where the models run.
    pub device: DeviceChoice,
}

/// The device and precision for `choice`, and how to say so.
fn load_options(choice: DeviceChoice) -> anyhow::Result<(LoadOptions, String)> {
    let options = LoadOptions::choose(choice)?;
    let place = format!("the {} ({:?})", vts_voice::describe_device(&options.device), options.dtype);
    Ok((options, place))
}

/// Where a checkpoint is, or how to get it.
fn locate(checkpoint: Checkpoint) -> anyhow::Result<PathBuf> {
    checkpoint.locate().with_context(|| {
        format!(
            "{} is not downloaded: run `hf download {}` (or set HF_HUB_CACHE to the cache that has it)",
            checkpoint.repo_id(),
            checkpoint.repo_id()
        )
    })
}

fn lock(cache: &VoiceCache) -> std::sync::MutexGuard<'_, Option<(DeviceChoice, Speaker)>> {
    cache.lock().unwrap_or_else(|e| e.into_inner())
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

/// Designs the voice: the VoiceDesign model speaks the sample sentence in
/// the described voice, the clip becomes the voice, and the Base model's
/// embedding and the clip's frames make it ready to speak anything.
pub fn design_voice(
    layout: &Layout,
    request: VoiceRequest,
    cache: &VoiceCache,
    progress: &Progress,
) -> anyhow::Result<Done> {
    anyhow::ensure!(!request.text.trim().is_empty(), "write a sample sentence first");
    let dir = locate(Checkpoint::VoiceDesign1_7B)?;
    // The 1.7B designer and a Base model need not share memory.
    *lock(cache) = None;
    let (options, place) = load_options(request.device)?;
    progress.line(format!("loading Qwen3-TTS 1.7B VoiceDesign on {place}"));
    let designer = VoiceDesigner::load(Some(&dir), &options)?;
    let options = SpeakOptions { seed: request.seed, ..SpeakOptions::default() };
    let most = designer.max_frames(&request.text, &options) as f64 / vts_voice::FRAME_RATE;
    let (mut profile, sample) = designer.design_with_progress(
        &request.name,
        &request.description,
        &request.text,
        request.language,
        VOICE_CLIP,
        &options,
        |frames| {
            if frames % 5 == 0 {
                let secs = frames as f64 / vts_voice::FRAME_RATE;
                progress.line(format!("speaking the sample: {secs:.1} s of audio (at most {most:.0} s)"));
            }
            !progress.cancelled()
        },
    )?;
    anyhow::ensure!(!progress.cancelled(), "stopped");
    anyhow::ensure!(!sample.audio.samples.is_empty(), "the model said nothing: try another seed");
    drop(designer);
    speaker(cache, request.base, request.device, progress)?;
    progress.line("making the voice reusable (speaker embedding, the clip's codec frames)");
    lock(cache).as_ref().context("no Base model")?.1.prepare(&mut profile, &sample.audio)?;
    let clip = Wav::mono(sample.audio.sample_rate, sample.audio.samples.clone()).to_bytes(SampleFormat::Pcm16);
    let output = VoiceOutput { profile: (profile.to_json() + "\n").into_bytes(), clip: Some(clip) };
    let fingerprints = layout.write_voice(&output)?;
    let cut = if sample.generation.finished { "" } else { ", cut at the length limit" };
    let note = format!("designed with seed {} ({:.1} s{cut})", request.seed, sample.audio.duration_secs());
    let view = voice_data(layout, &profile, fingerprints[output::FILES])?;
    Ok(Done::Voice { record: Some(StageRecord { fingerprints, note }), view: Box::new(view) })
}

fn voice_data(layout: &Layout, profile: &VoiceProfile, fingerprint: Fingerprint) -> anyhow::Result<VoiceData> {
    let clip = match &profile.reference {
        Some(_) => {
            let audio = profile.reference_audio(layout.root())?;
            Some(Clip::new(audio.samples, audio.sample_rate))
        }
        None => None,
    };
    let reference = profile.reference.as_ref();
    Ok(VoiceData {
        name: profile.name.clone(),
        description: profile.description.clone(),
        text: reference.map(|r| r.text.clone()).unwrap_or_default(),
        language: reference.map(|r| format!("{:?}", r.language)).unwrap_or_default(),
        seed: reference.and_then(|r| r.seed),
        prepared: profile.embeddings.iter().map(|e| e.model.clone()).collect(),
        clip,
        fingerprint,
    })
}

/// The project's voice and its clip, to listen to.
pub fn load_voice(layout: &Layout) -> anyhow::Result<Done> {
    let fingerprint = fingerprint(layout, Stage::Voice, None)?;
    let profile = VoiceProfile::load(layout.voice())?;
    Ok(Done::Voice { record: None, view: Box::new(voice_data(layout, &profile, fingerprint)?) })
}

/// Says `text` in the project's voice with the `base` model (the voice
/// reused, as the companion will speak).
pub fn say(
    layout: &Layout,
    text: String,
    language: vts_voice::Language,
    base: Checkpoint,
    device: DeviceChoice,
    cache: &VoiceCache,
    progress: &Progress,
) -> anyhow::Result<Done> {
    anyhow::ensure!(!text.trim().is_empty(), "write something to say");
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
    let utterance = speaker.speak_stream(&text, language, &profile, &SpeakOptions::default(), 4, |chunk| {
        samples += chunk.len();
        progress.line(format!("{:.1} s of audio", samples as f64 / f64::from(vts_voice::SAMPLE_RATE)));
        !progress.cancelled()
    })?;
    anyhow::ensure!(!progress.cancelled(), "stopped");
    let model = if base == Checkpoint::Base1_7B { "1.7B Base" } else { "0.6B Base" };
    Ok(Done::Take(Take {
        text,
        model,
        clip: Clip::new(utterance.audio.samples, utterance.audio.sample_rate),
        seconds: started.elapsed().as_secs_f32(),
    }))
}

fn strings(value: &Value, key: &str) -> Vec<String> {
    value[key].as_array().map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_owned)).collect()).unwrap_or_default()
}

/// The notes in a See-through mapping report (`mapping.json`).
pub fn notes_from_json(text: &str) -> Notes {
    let Ok(value) = serde_json::from_str::<Value>(text) else {
        return Notes::default();
    };
    let merged = value["merged"]
        .as_object()
        .map(|roles| {
            roles
                .iter()
                .map(|(role, tags)| {
                    let tags: Vec<&str> = tags.as_array().into_iter().flatten().filter_map(Value::as_str).collect();
                    format!("{role}: {}", tags.join(", "))
                })
                .collect()
        })
        .unwrap_or_default();
    Notes {
        mapped: true,
        merged,
        skipped: strings(&value, "skipped"),
        dropped: strings(&value, "dropped"),
        cleaned: strings(&value, "cleaned"),
    }
}

/// The parts of a rig report (`model.rig.json`) the rig step shows.
pub fn report_from_json(text: &str) -> RigData {
    let Ok(value) = serde_json::from_str::<Value>(text) else {
        return RigData::default();
    };
    let measurements = value["measurements"]
        .as_object()
        .map(|m| m.iter().filter_map(|(k, v)| Some((k.clone(), v.as_f64()?))).collect())
        .unwrap_or_default();
    let pages = value["pages"]
        .as_array()
        .map(|pages| {
            pages.iter().filter_map(|p| Some(format!("{}×{}", p.get(0)?.as_u64()?, p.get(1)?.as_u64()?))).collect()
        })
        .unwrap_or_default();
    RigData {
        warnings: strings(&value, "warnings"),
        folds: strings(&value, "folds"),
        fold_poses: value["fold_poses"].as_u64().unwrap_or(0),
        dropped: strings(&value, "dropped"),
        measurements,
        parts: value["parts"].as_array().map_or(0, Vec::len),
        pages,
        ..RigData::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapping_notes_are_read_from_the_report() {
        let notes = notes_from_json(
            r#"{"merged": {"body": ["neck", "topwear"]}, "skipped": ["tail"], "dropped": ["headwear: an island"],
                "cleaned": ["nose: re-derived"], "crop": [0, 0, 1, 1]}"#,
        );
        assert!(notes.mapped);
        assert_eq!(notes.merged, ["body: neck, topwear"]);
        assert_eq!((notes.skipped.len(), notes.dropped.len(), notes.cleaned.len()), (1, 1, 1));
        assert_eq!(notes_from_json("not json"), Notes::default());
    }

    #[test]
    fn the_rig_report_is_read_for_the_step() {
        let report = report_from_json(
            r#"{"measurements": {"hh": 190.5}, "parts": [{"id": "face"}, {"id": "mouth"}], "pages": [[2048, 1024]],
                "warps": [], "dropped": ["arm_L: absent"], "warnings": ["nose: big"], "fold_poses": 600, "folds": []}"#,
        );
        assert_eq!(report.measurements, [("hh".to_owned(), 190.5)]);
        assert_eq!((report.parts, report.pages.clone(), report.fold_poses), (2, vec!["2048×1024".to_owned()], 600));
        assert_eq!((report.warnings.len(), report.dropped.len(), report.folds.len()), (1, 1, 0));
    }
}

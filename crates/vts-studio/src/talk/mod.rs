//! Talking to the character in companion mode (native only;
//! `docs/design/app.md` section 5): a character project's model in the
//! transparent companion window, a text box and a push-to-talk button
//! under it, the reply as a subtitle bubble over it, a status line, and a
//! settings popover (the LLM server as the wizard keeps it, the key never
//! in the project, where the voice runs, how she listens). The
//! conversation itself is `vts_live`: the reply streams from the LLM, each
//! sentence is spoken as soon as it is written, and the puppet's mouth and
//! face follow what is heard; spoken turns come from its ears (Whisper on
//! the microphone: push-to-talk with F2 or the button, or always
//! listening) into the same pipeline as typed ones.
//!
//! - `ui`: the bar, the bubble and the settings.

#[cfg(test)]
mod tests;
mod ui;

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::{Duration, Instant};

use anyhow::Context as _;
use vts_live::ears::Source;
use vts_live::{
    Character, ConductorOptions, DeviceOutput, EarSettings, EarSnapshot, EarState, Ears, FileSink, ListenMode, Live,
    Llm, Phase, Playout, PuppetDriver, Snapshot, SystemClock, VoiceSettings, VoiceState,
};
use vts_persona::chat::{ChatOptions, PromptOptions};
use vts_persona::llm::{ApiKey, Client, Endpoint, Timeouts, UreqTransport};
use vts_persona::{Emotion, Language};
use vts_voice::{Checkpoint, DeviceChoice};

use crate::state::{LipSync, Studio};
use crate::wizard::config::{Config, LlmSettings};

/// How long the bubble stays after the reply has been heard.
const BUBBLE_SECONDS: f64 = 12.0;

/// A sound device playing the conversation (a trait, so tests can stand
/// in a broken one).
trait Speakers: Send {
    /// Whether it broke (unplugged, the sound server restarted).
    fn failed(&self) -> bool;
}

impl Speakers for DeviceOutput {
    fn failed(&self) -> bool {
        DeviceOutput::failed(self)
    }
}

/// Opens the system's sound device on a playout (it can take seconds: off
/// the UI thread).
type OpenSpeakers = Arc<dyn Fn(Playout) -> Result<Box<dyn Speakers>, String> + Send + Sync>;

fn open_device(playout: Playout) -> Result<Box<dyn Speakers>, String> {
    DeviceOutput::open(playout, 1.0).map(|d| Box::new(d) as Box<dyn Speakers>).map_err(|e| e.to_string())
}

/// Where the voice goes.
enum Output {
    /// The system's audio output.
    Speakers(Box<dyn Speakers>),
    /// A WAV file (`--audio-out`), written as it is heard.
    File(FileSink),
    /// Nowhere (no audio output on this machine, or a test): the
    /// playback clock still runs, so replies are timed as if heard.
    Silent(#[expect(dead_code, reason = "held for its clock")] FileSink),
    /// The device broke and opens again on a thread of its own; a silent
    /// output keeps the clock meanwhile.
    Reopening { _silent: FileSink, opened: Receiver<Result<Box<dyn Speakers>, String>> },
    /// No output at all (a silent one could not start).
    Nowhere,
}

/// How a conversation starts.
#[derive(Debug, Clone, Default)]
pub struct TalkOptions {
    /// Write the voice to this WAV file instead of the speakers.
    pub audio_out: Option<PathBuf>,
    /// Turns to say one after another (`--say`, for screenshots).
    pub script: Vec<String>,
    /// Where the voice runs, overriding the settings.
    pub voice_device: Option<DeviceChoice>,
    /// The expressions the model has (the prompt offers only these).
    pub expressions: Option<Vec<Emotion>>,
    /// How she listens this session, overriding the settings (`Some(None)`:
    /// not at all).
    pub listen: Option<Option<ListenMode>>,
    /// Spoken turns from WAV files, heard one after another before the
    /// typed `script` (`--hear`, for screenshots); the microphone stays
    /// closed.
    pub hear: Vec<PathBuf>,
}

/// A scripted turn.
#[derive(Debug, Clone)]
enum Scripted {
    Say(String),
    Hear(PathBuf),
}

/// The settings popover's fields, applied with its buttons.
#[derive(Debug, Clone, PartialEq)]
struct Drafts {
    llm: LlmSettings,
    /// A key typed for this session; never saved.
    api_key: String,
    device: DeviceChoice,
    base: Checkpoint,
    language: Language,
    /// How she listens (`None`: she does not).
    listen: Option<ListenMode>,
}

/// A conversation in companion mode.
pub struct Talk {
    live: Live,
    driver: PuppetDriver,
    output: Output,
    character: Character,
    /// The text box.
    input: String,
    /// Give the text box the keyboard on the next frame.
    focus: bool,
    settings_open: bool,
    drafts: Drafts,
    /// The server a typed key was given for: it goes nowhere else.
    api_key_host: Option<String>,
    config: Config,
    /// What the conversation's own snapshot does not say (an audio output
    /// that did not open, settings applied), for the status line.
    message: Option<String>,
    script: VecDeque<Scripted>,
    sent: usize,
    /// `GET /models` under way, and its answer.
    models: Option<Receiver<Result<Vec<String>, String>>>,
    model_list: Vec<String>,
    /// The snapshot this frame, and when the last reply ended.
    snapshot: Snapshot,
    ended_at: Option<Instant>,
    /// Speech recognition, when she listens; its snapshot this frame.
    ears: Option<Ears>,
    ear: EarSnapshot,
    /// Whether the push-to-talk key or button is held.
    held: bool,
    /// A scripted file being heard.
    hearing_file: bool,
    /// The UI to wake when the conversation or the ears change.
    repaint: Option<eframe::egui::Context>,
    /// Finished turns seen so far (a reply that started and ended between
    /// two frames still ends the bubble's wait).
    records_seen: usize,
    /// Companion mode shows the conversation (else it is set aside: she
    /// stops, the microphone is muted).
    engaged: bool,
    /// How the sound device is opened (again).
    open_speakers: OpenSpeakers,
}

impl Talk {
    /// Starts talking with `character` (its voice loads in the background)
    /// with the LLM server and voice device the user's settings name.
    pub fn open(character: Character, config: Config, options: TalkOptions) -> anyhow::Result<Self> {
        let playout = Playout::new(vts_voice::SAMPLE_RATE, Arc::new(SystemClock::new()));
        let mut message = None;
        let output = match &options.audio_out {
            Some(path) => Output::File(
                FileSink::start(playout.clone(), Some(path))
                    .with_context(|| format!("cannot write {}", path.display()))?,
            ),
            None => match open_device(playout.clone()) {
                Ok(device) => Output::Speakers(device),
                Err(e) => {
                    message = Some(format!("No sound: {e}"));
                    Output::Silent(FileSink::start(playout.clone(), None)?)
                }
            },
        };
        let device = options.voice_device.unwrap_or_else(|| config.voice_device());
        let drafts = Drafts {
            llm: config.llm.clone(),
            api_key: config.session_key.0.clone(),
            device,
            base: Checkpoint::Base0_6B,
            language: character.card.default_language,
            listen: options.listen.unwrap_or_else(|| config.listen()),
        };
        let llm = match endpoint(&drafts, None) {
            Ok(endpoint) => Some(client(endpoint)),
            Err(e) => {
                message.get_or_insert(format!("{e} (⚙)"));
                None
            }
        };
        let voice = character.voice_factory(voice_settings(&drafts));
        let chat = ChatOptions {
            prompt: PromptOptions { expressions: options.expressions.clone(), ..PromptOptions::default() },
            ..ChatOptions::default()
        };
        let live = Live::start(
            character.card.clone(),
            ConductorOptions { chat, ..ConductorOptions::default() },
            llm,
            voice,
            playout,
        );
        let script: Vec<Scripted> = options
            .hear
            .iter()
            .cloned()
            .map(Scripted::Hear)
            .chain(options.script.iter().cloned().map(Scripted::Say))
            .collect();
        let mut talk = Self::assemble(live, output, character, config, drafts, message, script);
        // Scripted files are heard as always-listening hears them, with
        // the microphone closed.
        if !options.hear.is_empty() {
            talk.drafts.listen = Some(match talk.drafts.listen {
                Some(ListenMode::FullDuplex) => ListenMode::FullDuplex,
                _ => ListenMode::HalfDuplex,
            });
        }
        // What to download comes after the problems found above.
        if let Some(problem) = talk.start_ears(options.hear.is_empty()) {
            talk.message.get_or_insert(problem);
        }
        Ok(talk)
    }

    /// A conversation over a running [`Live`] that plays nowhere (tests).
    #[cfg(test)]
    pub fn with_live(live: Live, character: Character, script: Vec<String>) -> anyhow::Result<Self> {
        let output = Output::Silent(FileSink::start(live.playout().clone(), None)?);
        let drafts = Drafts {
            llm: LlmSettings::default(),
            api_key: String::new(),
            device: DeviceChoice::Cpu,
            base: Checkpoint::Base0_6B,
            language: character.card.default_language,
            listen: None,
        };
        let script = script.into_iter().map(Scripted::Say).collect();
        Ok(Self::assemble(live, output, character, Config::default(), drafts, None, script))
    }

    fn assemble(
        live: Live,
        output: Output,
        character: Character,
        config: Config,
        drafts: Drafts,
        message: Option<String>,
        script: Vec<Scripted>,
    ) -> Self {
        // An empty turn is never answered: a script would wait for ever.
        let script = script.into_iter().filter(|s| !matches!(s, Scripted::Say(text) if text.trim().is_empty()));
        Self {
            snapshot: live.snapshot(),
            live,
            driver: PuppetDriver::new(),
            output,
            character,
            input: String::new(),
            focus: true,
            settings_open: false,
            drafts,
            api_key_host: None,
            config,
            message,
            script: script.collect(),
            sent: 0,
            models: None,
            model_list: Vec::new(),
            ended_at: None,
            ears: None,
            ear: EarSnapshot::default(),
            held: false,
            hearing_file: false,
            repaint: None,
            records_seen: 0,
            engaged: true,
            open_speakers: Arc::new(open_device),
        }
    }

    /// Starts the ears for the listening mode chosen (the microphone open
    /// when `microphone`, else only scripted files), or stops them. Returns
    /// what keeps them from starting (a model not downloaded), to show.
    fn start_ears(&mut self, microphone: bool) -> Option<String> {
        let Some(mode) = self.drafts.listen else {
            if let Some(ears) = self.ears.take() {
                ears.shutdown(Duration::ZERO);
            }
            self.ear = EarSnapshot::default();
            return None;
        };
        if let Some(ears) = &self.ears {
            ears.set_mode(mode);
            return None;
        }
        let model = self.config.stt_model.trim().to_owned();
        let settings = EarSettings { model: model.clone(), mode, ..EarSettings::default() };
        if let Err(e) = settings.check() {
            return Some(if model.is_empty() {
                "To talk by voice, download Whisper: hf download openai/whisper-small (then reopen)".to_owned()
            } else {
                format!("Speech recognition ({model}): {e}")
            });
        }
        let source = microphone.then_some(Source::Microphone { device: None });
        let ears = Ears::start(self.live.turns(), settings, source);
        if let Some(notify) = &self.repaint {
            let ctx = notify.clone();
            ears.set_notify(Some(Box::new(move || ctx.request_repaint())));
        }
        self.ear = ears.snapshot();
        self.ears = Some(ears);
        None
    }

    /// The conversation (for tests and the screenshot's checks).
    #[cfg(test)]
    pub fn live(&self) -> &Live {
        &self.live
    }

    /// Asks egui for a frame whenever the conversation or the ears change.
    pub fn set_repaint(&mut self, ctx: &eframe::egui::Context) {
        let wake = ctx.clone();
        self.live.set_notify(Some(Box::new(move || wake.request_repaint())));
        if let Some(ears) = &self.ears {
            let wake = ctx.clone();
            ears.set_notify(Some(Box::new(move || wake.request_repaint())));
        }
        self.repaint = Some(ctx.clone());
    }

    /// The character's name.
    pub fn name(&self) -> &str {
        &self.character.name
    }

    /// Says `text` (typed: it ended now).
    pub fn send(&mut self, text: &str) {
        let text = text.trim();
        if !text.is_empty() {
            self.live.say(text.to_owned());
            self.ended_at = None;
        }
    }

    /// Stops the reply now.
    pub fn interrupt(&self) {
        self.live.interrupt();
    }

    /// Whether she is thinking or speaking.
    pub fn busy(&self) -> bool {
        self.snapshot.phase != Phase::Listening
    }

    /// Whether a screenshot should wait: scripted turns left, the voice
    /// loading, or a reply not heard yet.
    pub fn screenshot_busy(&self) -> bool {
        let loading = matches!(self.snapshot.voice, VoiceState::Loading);
        !self.script.is_empty() || loading || self.snapshot.phase == Phase::Thinking || self.hearing_file
    }

    /// Once per frame: takes the conversation's snapshot, sends the next
    /// scripted turn when due, and notes the end of a reply.
    pub fn update(&mut self) {
        let was = self.snapshot.phase;
        self.snapshot = self.live.snapshot();
        let records = self.live.record_count();
        let finished = records != self.records_seen;
        self.records_seen = records;
        if self.snapshot.phase == Phase::Listening && (was != Phase::Listening || finished) {
            self.ended_at = Some(Instant::now());
        }
        let answer = match &self.models {
            Some(models) => match models.try_recv() {
                Ok(answer) => Some(answer),
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Disconnected) => Some(Err("the request stopped".to_owned())),
            },
            None => None,
        };
        if let Some(answer) = answer {
            self.models = None;
            match answer {
                Ok(list) => {
                    if self.drafts.llm.model.trim().is_empty()
                        && let Some(first) = list.first()
                    {
                        self.drafts.llm.model = first.clone();
                    }
                    self.message = Some(format!("The server offers {} model(s).", list.len()));
                    self.model_list = list;
                }
                Err(e) => self.message = Some(format!("Cannot list the models: {e}")),
            }
        }
        let output = std::mem::replace(&mut self.output, Output::Nowhere);
        self.output = self.watch(output);
        if let Some(ears) = &self.ears {
            let heard_before = self.ear.last.clone();
            self.ear = ears.snapshot();
            if self.ear.last != heard_before && self.ear.last.is_some() {
                // A spoken turn went to the conversation.
                self.sent += usize::from(self.hearing_file);
                self.ended_at = None;
            }
            if self.hearing_file && self.ear.idle && self.ear.transcribing == 0 && !self.ear.hearing {
                self.hearing_file = false;
            }
        }
        let ready = !matches!(self.snapshot.voice, VoiceState::Loading)
            && (self.ears.is_none() || !matches!(self.ear.state, EarState::Loading))
            && !self.hearing_file;
        let answered = records >= self.sent;
        if ready
            && (self.sent == 0 || (answered && self.snapshot.phase == Phase::Listening))
            && let Some(next) = self.script.pop_front()
        {
            match next {
                Scripted::Say(text) => {
                    self.send(&text);
                    self.sent += 1;
                    // The snapshot catches up on the next frames.
                    self.snapshot.phase = Phase::Thinking;
                }
                Scripted::Hear(path) => match &self.ears {
                    Some(ears) if !matches!(self.ear.state, EarState::Failed(_)) => {
                        ears.listen(Source::File { path, realtime: true });
                        self.hearing_file = true;
                    }
                    _ => self.message = Some(format!("Cannot hear {}: no speech recognition", path.display())),
                },
            }
        }
    }

    /// The sound device: a broken one is opened again off the UI thread
    /// (it can take seconds), with a silent output keeping the clock
    /// meanwhile; one that does not open leaves the silent output.
    fn watch(&mut self, output: Output) -> Output {
        match output {
            Output::Speakers(device) if device.failed() => {
                let Ok(silent) = FileSink::start(self.live.playout().clone(), None) else {
                    return Output::Speakers(device);
                };
                let (tx, opened) = std::sync::mpsc::channel();
                let (open, playout) = (self.open_speakers.clone(), self.live.playout().clone());
                let spawned = std::thread::Builder::new().name("vts-studio audio reopen".into()).spawn(move || {
                    // The broken stream goes first, off the UI thread too.
                    drop(device);
                    let _ = tx.send(open(playout));
                });
                if let Err(e) = spawned {
                    self.message = Some(format!("No sound: {e}"));
                    return Output::Silent(silent);
                }
                self.message = Some("The sound output broke: opening it again…".to_owned());
                Output::Reopening { _silent: silent, opened }
            }
            Output::Reopening { _silent: silent, opened } => match opened.try_recv() {
                Ok(Ok(device)) => {
                    self.message = Some("Sound is back.".to_owned());
                    Output::Speakers(device)
                }
                Ok(Err(e)) => {
                    self.message = Some(format!("No sound: {e}"));
                    Output::Silent(silent)
                }
                Err(TryRecvError::Disconnected) => {
                    self.message = Some("No sound: the output did not open again".to_owned());
                    Output::Silent(silent)
                }
                Err(TryRecvError::Empty) => Output::Reopening { _silent: silent, opened },
            },
            other => other,
        }
    }

    /// The push-to-talk key (F2) or button is held (`true`) or let go:
    /// a press pauses her and opens the microphone, a release sends what
    /// was said (which cuts her reply; nothing said, and she goes on).
    pub fn push_to_talk(&mut self, held: bool) {
        if held == self.held {
            return;
        }
        self.held = held;
        if let Some(ears) = &self.ears {
            if held {
                ears.press();
            } else {
                ears.release();
            }
        }
    }

    /// Whether the ears are listening (for the button and the status).
    pub fn listening(&self) -> bool {
        self.ears.is_some()
    }

    /// Moves the puppet with what is heard; call before the puppet's
    /// update. The viewer's own lip-sync is set aside meanwhile.
    pub fn drive(&mut self, studio: &mut Studio, dt: f32) {
        studio.lip_sync = LipSync::Live;
        if let Some(loaded) = &mut studio.loaded {
            let heard = self.live.heard();
            self.driver.drive(&mut loaded.puppet, self.live.cues(), heard, dt);
        }
    }

    /// Hands the puppet back to the viewer (leaving companion mode): the
    /// reply stops, the push-to-talk key is let go, the microphone is
    /// muted (nothing said in the editor reaches the LLM, not even a turn
    /// being transcribed), and the mouth and face rest.
    pub fn release(&mut self, studio: &mut Studio) {
        if !self.engaged {
            return;
        }
        self.engaged = false;
        self.push_to_talk(false);
        if let Some(ears) = &self.ears {
            ears.set_muted(true);
        }
        self.live.interrupt();
        if let Some(loaded) = &mut studio.loaded {
            self.driver.release(&mut loaded.puppet);
        }
        if studio.lip_sync == LipSync::Live {
            studio.lip_sync = LipSync::Off;
        }
    }

    /// Back in companion mode: the microphone listens again.
    pub fn resume(&mut self) {
        if self.engaged {
            return;
        }
        self.engaged = true;
        if let Some(ears) = &self.ears {
            ears.set_muted(false);
        }
    }

    /// Whether companion mode shows the conversation ([`Self::release`],
    /// [`Self::resume`]).
    pub fn engaged(&self) -> bool {
        self.engaged
    }

    /// Whether the bubble shows: while she thinks or speaks, and a while
    /// after.
    fn bubble_shown(&self) -> bool {
        match self.snapshot.phase {
            Phase::Thinking | Phase::Speaking => true,
            Phase::Listening => {
                !self.snapshot.subtitle.is_empty()
                    && self.ended_at.is_none_or(|t| t.elapsed() < Duration::from_secs_f64(BUBBLE_SECONDS))
            }
        }
    }

    /// Applies the popover's LLM server (the key rules as in the wizard).
    fn apply_llm(&mut self) {
        self.forget_key_host();
        match endpoint(&self.drafts, self.api_key_host.as_deref()) {
            Ok(endpoint) => {
                self.bind_key_host();
                self.live.set_llm(Some(client(endpoint)));
                self.message = Some(format!("Talking through {}.", self.drafts.llm.model.trim()));
            }
            Err(e) => self.message = Some(e.to_string()),
        }
    }

    /// Loads the voice again where the popover says.
    fn apply_voice(&mut self) {
        let factory = self.character.voice_factory(voice_settings(&self.drafts));
        if factory.is_none() {
            self.message = Some("This project has no voice yet: replies show as text.".into());
        }
        self.live.set_voice(factory);
    }

    /// Listens as the popover says from now on.
    fn apply_listen(&mut self) {
        let microphone = !self.hearing_file;
        if let Some(problem) = self.start_ears(microphone) {
            self.message = Some(problem);
        }
    }

    /// A key cleared from the box is bound to no server any more: the next
    /// one typed goes to the server it is first used with.
    fn forget_key_host(&mut self) {
        if self.drafts.api_key.trim().is_empty() {
            self.api_key_host = None;
        }
    }

    /// The key typed is now the server's in the box (it was used or saved
    /// there).
    fn bind_key_host(&mut self) {
        if !self.drafts.api_key.trim().is_empty() {
            self.api_key_host = Some(crate::wizard::server(&self.drafts.llm.base_url));
        }
    }

    /// Keeps the LLM server and the voice device in the user's settings
    /// (`wizard.json`; never the key).
    fn save_settings(&mut self) {
        self.forget_key_host();
        if !crate::wizard::is_variable_name(self.drafts.llm.api_key_env.trim()) {
            self.message = Some("\"Key variable\" must name an environment variable, not hold a key.".into());
            return;
        }
        self.config.llm = LlmSettings {
            base_url: self.drafts.llm.base_url.trim().to_owned(),
            model: self.drafts.llm.model.trim().to_owned(),
            api_key_env: self.drafts.llm.api_key_env.trim().to_owned(),
        };
        self.config.voice_device = self.drafts.device.to_string();
        self.config.listen = self.drafts.listen.map_or("off", ListenMode::name).to_owned();
        match self.config.save() {
            Ok(()) => {
                self.message = Some("Settings saved (not the key).".into());
                self.bind_key_host();
            }
            Err(e) => self.message = Some(format!("Cannot save the settings: {e:#}")),
        }
    }

    /// Asks the server for its models, off the UI thread (a typed key goes
    /// with it, so it is the server's from now on, as with "Use").
    fn list_models(&mut self) {
        self.forget_key_host();
        let endpoint = match endpoint(
            &Drafts { llm: LlmSettings { model: "-".into(), ..self.drafts.llm.clone() }, ..self.drafts.clone() },
            self.api_key_host.as_deref(),
        ) {
            Ok(endpoint) => endpoint,
            Err(e) => {
                self.message = Some(e.to_string());
                return;
            }
        };
        self.bind_key_host();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let client = Client::with_transport(endpoint, UreqTransport::new(Timeouts::default()));
            let _ = tx.send(client.list_models().map_err(|e| e.to_string()));
        });
        self.models = Some(rx);
    }

    /// Stops the conversation's threads (the app's exit).
    pub fn shutdown(self) {
        let Talk { live, output, ears, .. } = self;
        if let Some(ears) = ears {
            ears.shutdown(Duration::from_secs(1));
        }
        live.shutdown(Duration::from_secs(2));
        if let Output::File(sink) = output
            && let Err(e) = sink.finish()
        {
            log::warn!("the voice's WAV file: {e}");
        }
    }
}

/// The voice settings for the popover's fields.
fn voice_settings(drafts: &Drafts) -> VoiceSettings {
    VoiceSettings { checkpoint: drafts.base, device: drafts.device, ..VoiceSettings::default() }
}

/// The LLM endpoint for the settings: the key typed for this session (only
/// for the server it was given for) or else the named variable's, and no
/// key in the clear beyond this machine and the local network.
fn endpoint(drafts: &Drafts, key_host: Option<&str>) -> anyhow::Result<Endpoint> {
    let llm = &drafts.llm;
    anyhow::ensure!(!llm.base_url.trim().is_empty(), "Set the LLM server's address");
    anyhow::ensure!(!llm.model.trim().is_empty(), "Choose the LLM's model");
    let here = crate::wizard::server(&llm.base_url);
    let typed = drafts.api_key.trim();
    let key = if typed.is_empty() {
        Some(llm.api_key_env.trim()).filter(|v| !v.is_empty()).and_then(ApiKey::from_env)
    } else {
        if let Some(bound) = key_host.filter(|bound| *bound != here) {
            anyhow::bail!(
                "The key typed for this session is for {bound}, not {here}: save the settings to use it there"
            );
        }
        Some(ApiKey::new(typed))
    };
    anyhow::ensure!(
        key.is_none() || !crate::wizard::sends_in_the_clear(&llm.base_url),
        "{} is plain http to another machine: a key would cross the network unencrypted",
        llm.base_url.trim()
    );
    Ok(Endpoint::new(llm.base_url.trim(), llm.model.trim()).with_api_key(key))
}

/// A client with a stream timeout fit for a conversation.
fn client(endpoint: Endpoint) -> Arc<dyn Llm> {
    let timeouts = Timeouts { stream_idle: Duration::from_secs(60), ..Timeouts::default() };
    Arc::new(Client::with_transport(endpoint, UreqTransport::new(timeouts)))
}

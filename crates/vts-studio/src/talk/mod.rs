//! Talking to the character in companion mode (native only;
//! `docs/design/app.md` section 5): a character project's model in the
//! transparent companion window, a text box under it, the reply as a
//! subtitle bubble over it, a status line, and a settings popover (the LLM
//! server as the wizard keeps it, the key never in the project, where the
//! voice runs). The conversation itself is `vts_live`: the reply streams
//! from the LLM, each sentence is spoken as soon as it is written, and the
//! puppet's mouth and face follow what is heard.
//!
//! - `ui`: the bar, the bubble and the settings.

#[cfg(test)]
mod tests;
mod ui;

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

use anyhow::Context as _;
use vts_live::{
    Character, ConductorOptions, DeviceOutput, FileSink, Live, Llm, Phase, Playout, PuppetDriver, Snapshot,
    SystemClock, VoiceSettings, VoiceState,
};
use vts_persona::chat::{ChatOptions, PromptOptions};
use vts_persona::llm::{ApiKey, Client, Endpoint, Timeouts, UreqTransport};
use vts_persona::{Emotion, Language};
use vts_voice::{Checkpoint, DeviceChoice};

use crate::state::{LipSync, Studio};
use crate::wizard::config::{Config, LlmSettings};

/// How long the bubble stays after the reply has been heard.
const BUBBLE_SECONDS: f64 = 12.0;

/// Where the voice goes.
enum Output {
    /// The system's audio output.
    Speakers(DeviceOutput),
    /// A WAV file (`--audio-out`), written as it is heard.
    File(FileSink),
    /// Nowhere (no audio output on this machine, or a test): the
    /// playback clock still runs, so replies are timed as if heard.
    Silent(#[expect(dead_code, reason = "held for its clock")] FileSink),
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
    script: VecDeque<String>,
    sent: usize,
    /// `GET /models` under way, and its answer.
    models: Option<Receiver<Result<Vec<String>, String>>>,
    model_list: Vec<String>,
    /// The snapshot this frame, and when the last reply ended.
    snapshot: Snapshot,
    ended_at: Option<Instant>,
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
            None => match DeviceOutput::open(playout.clone(), 1.0) {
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
        Ok(Self::assemble(live, output, character, config, drafts, message, options.script))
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
        };
        Ok(Self::assemble(live, output, character, Config::default(), drafts, None, script))
    }

    fn assemble(
        live: Live,
        output: Output,
        character: Character,
        config: Config,
        drafts: Drafts,
        message: Option<String>,
        script: Vec<String>,
    ) -> Self {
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
            script: script.into(),
            sent: 0,
            models: None,
            model_list: Vec::new(),
            ended_at: None,
        }
    }

    /// The conversation (for tests and the screenshot's checks).
    #[cfg(test)]
    pub fn live(&self) -> &Live {
        &self.live
    }

    /// Asks egui for a frame whenever the conversation changes.
    pub fn set_repaint(&self, ctx: &eframe::egui::Context) {
        let ctx = ctx.clone();
        self.live.set_notify(Some(Box::new(move || ctx.request_repaint())));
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
        !self.script.is_empty() || loading || self.snapshot.phase == Phase::Thinking
    }

    /// Once per frame: takes the conversation's snapshot, sends the next
    /// scripted turn when due, and notes the end of a reply.
    pub fn update(&mut self) {
        let was = self.snapshot.phase;
        self.snapshot = self.live.snapshot();
        if was != Phase::Listening && self.snapshot.phase == Phase::Listening {
            self.ended_at = Some(Instant::now());
        }
        if let Some(models) = &self.models
            && let Ok(answer) = models.try_recv()
        {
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
        if let Output::Speakers(device) = &self.output
            && device.failed()
        {
            // Open the output again (unplugged, the sound server restarted).
            match DeviceOutput::open(self.live.playout().clone(), 1.0) {
                Ok(device) => self.output = Output::Speakers(device),
                Err(e) => {
                    self.message = Some(format!("No sound: {e}"));
                    if let Ok(sink) = FileSink::start(self.live.playout().clone(), None) {
                        self.output = Output::Silent(sink);
                    }
                }
            }
        }
        let ready = !matches!(self.snapshot.voice, VoiceState::Loading);
        let answered = self.live.records().len() >= self.sent;
        if ready
            && (self.sent == 0 || (answered && self.snapshot.phase == Phase::Listening))
            && let Some(next) = self.script.pop_front()
        {
            self.send(&next);
            self.sent += 1;
            // The snapshot catches up on the next frames.
            self.snapshot.phase = Phase::Thinking;
        }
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
    /// reply stops, the mouth and face rest.
    pub fn release(&mut self, studio: &mut Studio) {
        self.live.interrupt();
        if let Some(loaded) = &mut studio.loaded {
            self.driver.release(&mut loaded.puppet);
        }
        if studio.lip_sync == LipSync::Live {
            studio.lip_sync = LipSync::Off;
        }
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
        match endpoint(&self.drafts, self.api_key_host.as_deref()) {
            Ok(endpoint) => {
                if !self.drafts.api_key.trim().is_empty() {
                    self.api_key_host = Some(crate::wizard::server(&self.drafts.llm.base_url));
                }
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

    /// Keeps the LLM server and the voice device in the user's settings
    /// (`wizard.json`; never the key).
    fn save_settings(&mut self) {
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
        self.message = Some(match self.config.save() {
            Ok(()) => "Settings saved (not the key).".into(),
            Err(e) => format!("Cannot save the settings: {e:#}"),
        });
        if !self.drafts.api_key.trim().is_empty() {
            self.api_key_host = Some(crate::wizard::server(&self.drafts.llm.base_url));
        }
    }

    /// Asks the server for its models, off the UI thread.
    fn list_models(&mut self) {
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
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let client = Client::with_transport(endpoint, UreqTransport::new(Timeouts::default()));
            let _ = tx.send(client.list_models().map_err(|e| e.to_string()));
        });
        self.models = Some(rx);
    }

    /// Stops the conversation's threads (the app's exit).
    pub fn shutdown(self) {
        let Talk { live, output, .. } = self;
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

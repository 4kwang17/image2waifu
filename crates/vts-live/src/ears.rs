// Ported in part from AIRI (MIT), https://github.com/moeru-ai/airi:
// Copyright (c) 2024-PRESENT Neko Ayaka. The MIT license, with its
// permission notice, is in third_party/licenses/airi-LICENSE.txt; NOTICE
// lists the AIRI sources.

//! Speech recognition as the conversation's input (`docs/design/live.md`
//! 6.3): a vts-stt listener on the microphone or a WAV file, whose turns
//! become the user's turns and whose starts of speech stop the reply.
//!
//! ```text
//! mic / WAV ──► vts_stt::Listener ──► bridge thread ──► TurnSender
//!               (VAD, Whisper)        SpeechStarted ──► hold (she pauses at once)
//!                                     Utterance ─────► user_turn(text, language, ended_at): cuts her
//!                                     Discarded ─────► let go (a cough: she goes on)
//!                     ▲               the phase ─────► set_speaking (half-duplex)
//!                     └─────────────── press / release, mode, mute, a new source
//! ```
//!
//! [`Ears`] owns the bridge thread, which loads the Whisper model (so the
//! UI never waits for it), runs one listener at a time (a new source
//! replaces the old one; the model is handed from one to the next) and
//! carries the listener's events to the conversation. Three ways to
//! listen ([`ListenMode`]): push-to-talk (only while a key or button is
//! held; a press pauses her), always listening and deaf while she speaks
//! (half-duplex: her voice from the speakers is not taken for the
//! user's), and always listening, also while she speaks (headphones or an
//! echo-cancelled microphone: speaking interrupts her).
//!
//! A start of speech is tentative (a cough starts like a word): it holds
//! her reply where it is heard, and only a turn heard cuts it. When the
//! speech is dropped (too short, no words, noise) and nothing else is
//! pending, the hold lets go and she goes on, so a cough neither cuts her
//! off nor cancels the answer she is thinking of.
//!
//! Ported from AIRI (MIT, https://github.com/moeru-ai/airi): a speech
//! onset the echo gate accepts interrupts the turns under way before the
//! input is captured (packages/core-agent/src/voice/policy/rules.ts,
//! `createSpeechActivityRule`, and voice/input/attempt.ts), and speech is
//! accepted while the character speaks only when the input has no echo
//! (packages/stage-ui/src/stores/voice.ts). The hold, the modes, the
//! push-to-talk barge-in and the threads are this project's own.

use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use vts_persona::Language;
use vts_stt::listener::{Discard, Event, Listener, ListenerConfig, ListenerHandle};
use vts_stt::vad::Mode;
use vts_stt::{Device, LoadOptions, ModelId, TranscribeOptions, Transcriber, hub};

pub use vts_stt::DeviceChoice as SttDevice;
pub use vts_stt::listener::Source;

use crate::conductor::Phase;
use crate::runtime::TurnSender;

/// How the conversation listens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ListenMode {
    /// Only while the key or button is held. A press pauses her (what is
    /// said then cuts her reply), and the microphone is open while it is
    /// held even when she speaks.
    #[default]
    PushToTalk,
    /// Always listening, deaf while she speaks and 300 ms after (her voice
    /// from the speakers would be heard as the user's). Speaking cannot
    /// stop her; the key still does.
    HalfDuplex,
    /// Always listening, also while she speaks: speaking interrupts her.
    /// Only with headphones or a microphone with echo cancellation, or she
    /// hears herself.
    FullDuplex,
}

impl ListenMode {
    pub const ALL: [ListenMode; 3] = [ListenMode::PushToTalk, ListenMode::HalfDuplex, ListenMode::FullDuplex];

    /// The name in settings and on the command line: `ptt`, `continuous`,
    /// `headphones`.
    pub fn name(self) -> &'static str {
        match self {
            ListenMode::PushToTalk => "ptt",
            ListenMode::HalfDuplex => "continuous",
            ListenMode::FullDuplex => "headphones",
        }
    }

    /// From [`name`](Self::name) or a longer spelling.
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "ptt" | "push-to-talk" | "push" => ListenMode::PushToTalk,
            "continuous" | "always" | "half" | "half-duplex" => ListenMode::HalfDuplex,
            "headphones" | "full" | "full-duplex" => ListenMode::FullDuplex,
            _ => return None,
        })
    }

    fn stt_mode(self) -> Mode {
        match self {
            ListenMode::PushToTalk => Mode::PushToTalk,
            ListenMode::HalfDuplex | ListenMode::FullDuplex => Mode::Continuous,
        }
    }
}

impl std::fmt::Display for ListenMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// A listening mode or `off`, as settings and command lines spell it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Listening(pub Option<ListenMode>);

impl std::str::FromStr for Listening {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.trim().eq_ignore_ascii_case("off") {
            return Ok(Self(None));
        }
        ListenMode::parse(s).map(|m| Self(Some(m))).ok_or_else(|| format!("{s:?}: off, ptt, continuous or headphones"))
    }
}

impl std::fmt::Display for Listening {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0.map_or("off", ListenMode::name))
    }
}

/// Which recogniser, where, and how it listens.
#[derive(Debug, Clone, PartialEq)]
pub struct EarSettings {
    /// `small`, `large-v3-turbo`, `kotoba-v2`, a repository id in the
    /// Hugging Face cache or a checkpoint directory; empty: the default for
    /// the device and the language (`ModelId::default_for`: whisper-small
    /// on the CPU).
    pub model: String,
    /// Where Whisper runs (the CPU by default: the GPU is for the chat
    /// model and the voice, docs/design/stt.md).
    pub device: SttDevice,
    /// The language the user speaks; `None`: Korean or Japanese, detected
    /// per turn (and the reply follows it, `ConductorOptions::follow_language`).
    pub language: Option<Language>,
    pub mode: ListenMode,
    /// Quiet that ends a turn in the always-listening modes (ms).
    pub end_silence_ms: u32,
    /// Start with the microphone muted.
    pub muted: bool,
}

impl Default for EarSettings {
    fn default() -> Self {
        Self {
            model: String::new(),
            device: SttDevice::Cpu,
            language: None,
            mode: ListenMode::PushToTalk,
            end_silence_ms: 600,
            muted: false,
        }
    }
}

impl EarSettings {
    /// Whether a model these settings would load is downloaded (without
    /// loading it).
    pub fn available(&self) -> bool {
        self.check().is_ok()
    }

    /// Whether a model these settings would load is downloaded, and if not,
    /// why (what to download), without loading it or touching a GPU.
    pub fn check(&self) -> Result<(), String> {
        match self.device {
            SttDevice::Cpu => self.locate(true),
            // The device is chosen at load time: either model will do.
            SttDevice::Auto => self.locate(true).or_else(|_| self.locate(false)),
            SttDevice::Cuda(_) | SttDevice::Metal(_) => self.locate(false),
        }
        .map(|_| ())
    }

    /// The model to load (its name and folder) for a recogniser on the CPU
    /// (`cpu`) or a GPU.
    fn locate(&self, cpu: bool) -> Result<(String, std::path::PathBuf), String> {
        let spec = self.model.trim();
        if !spec.is_empty() {
            let dir = hub::resolve(spec).map_err(|e| e.to_string())?;
            let name = spec.parse::<ModelId>().map_or_else(|_| spec.to_owned(), |id| id.short_name().to_owned());
            return Ok((name, dir));
        }
        let language = self.language.map(stt_language);
        let (id, dir) = ModelId::default_for(language, cpu).map_err(|e| e.to_string())?;
        Ok((id.short_name().to_owned(), dir))
    }

    /// The device first (auto may fall back to the CPU), then the model
    /// for it: whisper-small on the CPU, not a GPU's large model.
    fn resolve(&self) -> Result<(String, std::path::PathBuf, Device), String> {
        let device = self.device.device().map_err(|e| e.to_string())?;
        let (name, dir) = self.locate(device.is_cpu())?;
        Ok((name, dir, device))
    }

    /// Loads the recogniser; returns it and where it runs, for the status.
    pub fn load(&self) -> Result<(Transcriber, String), String> {
        let (name, dir, device) = self.resolve()?;
        let transcriber =
            Transcriber::load(&dir, &LoadOptions { device, dtype: None }).map_err(|e| format!("{name}: {e}"))?;
        let place = format!(
            "whisper {name} on the {} ({:?})",
            vts_stt::device::describe(transcriber.device()),
            transcriber.dtype()
        );
        Ok((transcriber, place))
    }

    /// The listener's settings.
    pub fn listener_config(&self) -> ListenerConfig {
        let mut config = ListenerConfig { mode: self.mode.stt_mode(), muted: self.muted, ..ListenerConfig::default() };
        config.vad.end_silence_ms = self.end_silence_ms.clamp(200, 5000);
        if let Some(language) = self.language {
            config.transcribe = TranscribeOptions::language(language.code());
        }
        config
    }
}

fn stt_language(language: Language) -> vts_stt::Language {
    match language {
        Language::Korean => vts_stt::Language::Korean,
        Language::Japanese => vts_stt::Language::Japanese,
    }
}

/// The recogniser's state.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum EarState {
    #[default]
    Loading,
    /// Listening; the model and where it runs.
    Ready(String),
    /// It could not load, or the microphone could not open.
    Failed(String),
}

/// One turn heard and handed to the conversation.
#[derive(Debug, Clone, PartialEq)]
pub struct Heard {
    pub text: String,
    /// The language Whisper heard (its code), and as the conversation
    /// takes it (`None`: neither Korean nor Japanese).
    pub code: String,
    pub language: Option<Language>,
    pub confidence: f32,
    /// Seconds of speech in it, and the transcription's time.
    pub speech_secs: f32,
    pub transcribe_secs: f32,
    /// When the speech ended, and when the transcript went to the
    /// conversation.
    pub ended_at: Instant,
    pub sent_at: Instant,
}

impl Heard {
    /// Seconds from the end of speech to the transcript (the end-of-turn
    /// silence and the transcription).
    pub fn delay(&self) -> f64 {
        self.sent_at.saturating_duration_since(self.ended_at).as_secs_f64()
    }
}

/// What the ears are doing, for the status line.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EarSnapshot {
    pub state: EarState,
    pub mode: ListenMode,
    pub muted: bool,
    /// The push-to-talk key or button is held.
    pub pressed: bool,
    /// The user is speaking: a start of speech heard, the turn not over.
    pub hearing: bool,
    /// Turns being transcribed.
    pub transcribing: usize,
    /// The input's level (dBFS) over the last 20 ms.
    pub level_db: f32,
    /// No source, or it ended (a file) and all of it was transcribed.
    pub idle: bool,
    /// The last turn heard.
    pub last: Option<Heard>,
    /// Why the last turn heard was dropped (a cough, no words, ...).
    pub note: Option<String>,
    pub error: Option<String>,
}

enum Command {
    Listen(Source),
    Press(bool),
    Mode(ListenMode),
    Mute(bool),
    Quit,
}

type Notify = Box<dyn Fn() + Send>;

#[derive(Default)]
struct Shared {
    snapshot: Mutex<EarSnapshot>,
    heard: Mutex<Vec<Heard>>,
    notify: Mutex<Option<Notify>>,
}

impl Shared {
    /// Changes the snapshot; calls the notifier when more than the level
    /// changed.
    fn update<R>(&self, f: impl FnOnce(&mut EarSnapshot) -> R) -> R {
        let mut snapshot = self.snapshot.lock().unwrap_or_else(|e| e.into_inner());
        let mut before = snapshot.clone();
        let result = f(&mut snapshot);
        before.level_db = snapshot.level_db;
        let changed = before != *snapshot;
        drop(snapshot);
        if changed && let Some(notify) = &*self.notify.lock().unwrap_or_else(|e| e.into_inner()) {
            notify();
        }
        result
    }
}

/// Speech recognition feeding a conversation. Dropping it stops listening
/// (without waiting for a transcription under way).
pub struct Ears {
    commands: Sender<Command>,
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
    turns: TurnSender,
}

impl Ears {
    /// Loads the recogniser `settings` name (on a thread of its own) and
    /// listens to `source` (`None`: nothing until [`listen`](Self::listen)),
    /// sending what it hears to `turns`.
    pub fn start(turns: TurnSender, settings: EarSettings, source: Option<Source>) -> Ears {
        let shared = Arc::new(Shared::default());
        shared.update(|s| {
            s.mode = settings.mode;
            s.muted = settings.muted;
            s.level_db = -100.0;
            s.idle = source.is_none();
        });
        let (commands, inbox) = mpsc::channel();
        let thread = {
            let (shared, turns) = (shared.clone(), turns.clone());
            let load: Loader = {
                let settings = settings.clone();
                Box::new(move || settings.load())
            };
            std::thread::Builder::new()
                .name("vts-live ears".into())
                .spawn(move || run(inbox, turns, settings, source, shared, load))
                .ok()
        };
        Ears { commands, shared, thread, turns }
    }

    /// Listens to `source` from now on (the old source stops; a turn being
    /// transcribed is finished first). Ears that failed to load stay idle:
    /// there is nothing to listen with.
    pub fn listen(&self, source: Source) {
        self.shared.update(|s| {
            if !matches!(s.state, EarState::Failed(_)) {
                s.idle = false;
            }
        });
        let _ = self.commands.send(Command::Listen(source));
    }

    /// The push-to-talk key or button went down: she pauses (at once,
    /// whatever the recogniser is doing), and the microphone opens. What is
    /// said cuts her reply; nothing said, and she goes on.
    pub fn press(&self) {
        self.turns.hold(true);
        self.shared.update(|s| s.pressed = true);
        let _ = self.commands.send(Command::Press(true));
    }

    /// The key or button went up: what was said goes to the conversation.
    /// Ears not listening (loading, failed) have nothing to send: she goes
    /// on at once.
    pub fn release(&self) {
        let ready = self.shared.update(|s| {
            s.pressed = false;
            matches!(s.state, EarState::Ready(_))
        });
        if !ready {
            self.turns.hold(false);
        }
        let _ = self.commands.send(Command::Press(false));
    }

    pub fn set_mode(&self, mode: ListenMode) {
        self.shared.update(|s| s.mode = mode);
        let _ = self.commands.send(Command::Mode(mode));
    }

    pub fn set_muted(&self, muted: bool) {
        self.shared.update(|s| s.muted = muted);
        let _ = self.commands.send(Command::Mute(muted));
    }

    pub fn snapshot(&self) -> EarSnapshot {
        self.shared.snapshot.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Called (from the ears' thread) whenever the snapshot changes beyond
    /// the level: e.g. asks the UI for a frame.
    pub fn set_notify(&self, notify: Option<Box<dyn Fn() + Send>>) {
        *self.shared.notify.lock().unwrap_or_else(|e| e.into_inner()) = notify;
    }

    /// Every turn heard so far, oldest first.
    pub fn heard(&self) -> Vec<Heard> {
        self.shared.heard.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// The turns heard from the `start`th on (those not seen yet).
    pub fn heard_from(&self, start: usize) -> Vec<Heard> {
        let heard = self.shared.heard.lock().unwrap_or_else(|e| e.into_inner());
        heard.get(start..).map(<[Heard]>::to_vec).unwrap_or_default()
    }

    /// Stops listening and waits for the thread (at most `wait`: a model
    /// still loading, or a turn still being transcribed, is left to finish
    /// on its own; what it heard is dropped).
    pub fn shutdown(mut self, wait: Duration) {
        let _ = self.commands.send(Command::Quit);
        if let Some(thread) = self.thread.take() {
            let deadline = Instant::now() + wait;
            while !thread.is_finished() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(10));
            }
            if thread.is_finished() {
                let _ = thread.join();
            }
        }
    }
}

impl Drop for Ears {
    fn drop(&mut self) {
        let _ = self.commands.send(Command::Quit);
    }
}

/// How long the ears wait, with nothing heard, nothing being transcribed
/// and the key up, before letting go of a hold no verdict answered (a
/// push-to-talk tap the listener never saw).
const LET_GO_AFTER: Duration = Duration::from_millis(400);

/// The listener's events turned into the conversation's turns, holds and
/// stops. Separate from the thread so tests feed it events.
pub struct Bridge {
    turns: TurnSender,
    mode: ListenMode,
    /// A hold was asked for and not let go of.
    held: bool,
    /// Since when nothing has been pending while held.
    quiet_since: Option<Instant>,
}

impl Bridge {
    pub fn new(turns: TurnSender, mode: ListenMode) -> Self {
        Self { turns, mode, held: false, quiet_since: None }
    }

    /// She pauses where she is heard (a start of speech, a press).
    pub fn hold(&mut self) {
        self.turns.hold(true);
        self.held = true;
        self.quiet_since = None;
    }

    /// She goes on (the speech was dropped, the key let go with nothing
    /// said).
    pub fn let_go(&mut self) {
        if self.held {
            self.turns.hold(false);
            self.held = false;
        }
        self.quiet_since = None;
    }

    /// Whether a hold is outstanding.
    pub fn holding(&self) -> bool {
        self.held
    }

    /// Called often: lets go of a hold that nothing answers any more
    /// ([`LET_GO_AFTER`] with the key up, nothing heard or transcribed).
    pub fn tick(&mut self, snapshot: &EarSnapshot) {
        if !self.held || !quiet(snapshot) {
            self.quiet_since = None;
            return;
        }
        let since = *self.quiet_since.get_or_insert_with(Instant::now);
        if since.elapsed() >= LET_GO_AFTER {
            self.let_go();
        }
    }

    pub fn set_mode(&mut self, mode: ListenMode) {
        self.mode = mode;
    }

    /// Whether the microphone should be deaf now: she speaks and the mode
    /// is half-duplex.
    pub fn deaf(&self) -> bool {
        self.mode == ListenMode::HalfDuplex && self.turns.phase() == Phase::Speaking
    }

    /// Carries one listener event to the conversation; returns the turn
    /// heard, if it was one.
    pub fn handle(&mut self, event: Event, snapshot: &mut EarSnapshot) -> Option<Heard> {
        match event {
            Event::Started { .. } => {
                snapshot.error = None;
                None
            }
            Event::SpeechStarted { .. } => {
                // The user speaks (or goes on after a pause): she pauses
                // where she is heard. Half-duplex never hears this while
                // she speaks. A turn heard then cuts her (while she thinks:
                // the reply is cancelled and the next turn joins this one,
                // docs/design/live.md 3); a cough lets her go on.
                snapshot.hearing = true;
                self.hold();
                None
            }
            Event::SpeechEnded { .. } => {
                snapshot.hearing = false;
                snapshot.transcribing += 1;
                None
            }
            Event::Utterance(u) => {
                snapshot.transcribing = snapshot.transcribing.saturating_sub(1);
                let text = u.text.trim().to_owned();
                if snapshot.muted {
                    // Muted since it was said (companion mode left): it
                    // goes nowhere.
                    snapshot.note = Some(describe(&Discard::Muted));
                    if quiet(snapshot) {
                        self.let_go();
                    }
                    return None;
                }
                let language = Language::parse(&u.language);
                self.turns.user_turn(text.clone(), language, u.ended_at);
                // The turn cut the held reply (and ended the hold); if the
                // user goes on speaking, the next reply waits too.
                self.held = false;
                if snapshot.hearing || snapshot.pressed {
                    self.hold();
                }
                let heard = Heard {
                    text,
                    code: u.language,
                    language,
                    confidence: u.confidence,
                    speech_secs: u.speech_secs,
                    transcribe_secs: u.transcribe_secs,
                    ended_at: u.ended_at,
                    sent_at: Instant::now(),
                };
                snapshot.last = Some(heard.clone());
                snapshot.note = None;
                snapshot.error = None;
                Some(heard)
            }
            Event::Discarded { reason, .. } => {
                // The segmenter's verdicts end the speech under way; the
                // transcriber's answer a `SpeechEnded` (and can come after
                // the next speech started).
                if matches!(reason, Discard::TooShort | Discard::Muted) {
                    snapshot.hearing = false;
                } else {
                    snapshot.transcribing = snapshot.transcribing.saturating_sub(1);
                }
                if let Discard::Failed { error } = &reason {
                    snapshot.error = Some(error.clone());
                }
                snapshot.note = Some(describe(&reason));
                if quiet(snapshot) {
                    // Nothing more to come of it: she goes on.
                    self.let_go();
                }
                None
            }
            Event::Error(error) => {
                snapshot.error = Some(error);
                None
            }
            Event::Finished => {
                snapshot.hearing = false;
                snapshot.transcribing = 0;
                snapshot.idle = true;
                self.let_go();
                None
            }
        }
    }
}

/// Nothing pending: no speech under way, none being transcribed, the key
/// up.
fn quiet(snapshot: &EarSnapshot) -> bool {
    !snapshot.pressed && !snapshot.hearing && snapshot.transcribing == 0
}

/// Why a turn was dropped, in a few words.
fn describe(reason: &Discard) -> String {
    match reason {
        Discard::TooShort => "too short to be speech".into(),
        Discard::Muted => "not heard: muted, or she was speaking".into(),
        Discard::NoSpeech => "no words in it".into(),
        Discard::LowConfidence { text, confidence } => format!("unsure ({confidence:.2}): {text}"),
        Discard::Phrase { text } => format!("dropped as noise: {text}"),
        Discard::Failed { error } => format!("not transcribed: {error}"),
    }
}

/// Loads the recogniser (on the bridge thread).
type Loader = Box<dyn FnOnce() -> Result<(Transcriber, String), String> + Send>;

/// The bridge thread: loads the model, runs the listeners, carries their
/// events, keeps the half-duplex gate.
fn run(
    inbox: Receiver<Command>,
    turns: TurnSender,
    settings: EarSettings,
    source: Option<Source>,
    shared: Arc<Shared>,
    load: Loader,
) {
    let mut bridge = Bridge::new(turns, settings.mode);
    let mut config = settings.listener_config();
    let mut pressed = false;
    let loaded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(load))
        .unwrap_or_else(|_| Err("loading the recogniser panicked".into()));
    let mut idle = match loaded {
        Ok((transcriber, place)) => {
            shared.update(|s| s.state = EarState::Ready(place));
            Some(transcriber)
        }
        Err(error) => {
            shared.update(|s| s.state = EarState::Failed(error));
            // Nothing to listen with: wait for the end. (A key pressed
            // meanwhile was let go of by `Ears::release`.)
            while let Ok(command) = inbox.recv() {
                if matches!(command, Command::Quit) {
                    break;
                }
            }
            return;
        }
    };
    let mut listener: Option<Listener> = None;
    let mut handle: Option<ListenerHandle> = None;
    let mut pending = source;
    // Whether the conversation was told the user speaks or is transcribed.
    let mut active = false;
    loop {
        let now_active = pressed || shared.update(|s| s.hearing || s.transcribing > 0);
        if now_active != active {
            active = now_active;
            bridge.turns.hearing(active);
        }
        // Commands first: a press pauses her at once, and a stop (or a
        // newer source) that came while the model loaded opens nothing.
        // With nothing to listen to, wait for one.
        let mut wait = listener.is_none() && pending.is_none();
        loop {
            let command = if std::mem::take(&mut wait) {
                inbox.recv_timeout(Duration::from_millis(50)).map_err(|e| match e {
                    RecvTimeoutError::Timeout => TryRecvError::Empty,
                    RecvTimeoutError::Disconnected => TryRecvError::Disconnected,
                })
            } else {
                inbox.try_recv()
            };
            match command {
                Ok(Command::Quit) | Err(TryRecvError::Disconnected) => {
                    return quit(&mut bridge, active, listener.take());
                }
                Ok(Command::Listen(source)) => pending = Some(source),
                Ok(Command::Press(down)) => {
                    pressed = down;
                    if let Some(h) = &handle {
                        h.set_pressed(down);
                    }
                    if down {
                        bridge.hold();
                    } else if listener.is_none() {
                        // Nothing listening: nothing was said.
                        bridge.let_go();
                    }
                }
                Ok(Command::Mode(mode)) => {
                    bridge.set_mode(mode);
                    config.mode = mode.stt_mode();
                    if let Some(h) = &handle {
                        h.set_mode(mode.stt_mode());
                    }
                }
                Ok(Command::Mute(muted)) => {
                    config.muted = muted;
                    if let Some(h) = &handle {
                        h.set_muted(muted);
                    }
                }
                Err(TryRecvError::Empty) => break,
            }
        }
        if let Some(source) = pending.take() {
            let transcriber = match listener.take() {
                Some(old) => {
                    // What the old source said up to here still counts.
                    old.handle().stop();
                    while let Ok(event) = old.events().recv() {
                        let last = matches!(event, Event::Finished);
                        deliver(&mut bridge, &shared, event);
                        if last {
                            break;
                        }
                    }
                    old.wait()
                }
                None => idle.take(),
            };
            let Some(transcriber) = transcriber else {
                shared.update(|s| s.state = EarState::Failed("the recogniser was lost".into()));
                return quit(&mut bridge, active, None);
            };
            match Listener::try_start(transcriber, source, config.clone()) {
                Ok(started) => {
                    let h = started.handle();
                    h.set_pressed(pressed);
                    shared.update(|s| {
                        s.idle = false;
                        s.hearing = false;
                        s.transcribing = 0;
                    });
                    handle = Some(h);
                    listener = Some(started);
                }
                Err(failed) => {
                    let error = failed.error.to_string();
                    idle = failed.transcriber;
                    shared.update(|s| {
                        s.error = Some(error);
                        s.idle = true;
                    });
                }
            }
            continue;
        }
        shared.update(|s| bridge.tick(s));
        let Some(current) = &listener else { continue };
        if let Some(h) = &handle {
            h.set_speaking(bridge.deaf());
            let level = h.level_db();
            shared.update(|s| s.level_db = level);
        }
        let mut finished = false;
        match current.events().recv_timeout(Duration::from_millis(10)) {
            Ok(event) => {
                finished = matches!(event, Event::Finished);
                deliver(&mut bridge, &shared, event);
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => finished = true,
        }
        if finished && let Some(done) = listener.take() {
            // The source ended: the model waits for the next one.
            idle = done.wait();
            handle = None;
            shared.update(|s| s.idle = true);
        }
    }
}

/// The ears stop: she is not left held or waiting for the user, and the
/// listener's threads are stopped and waited for (with the microphone
/// muted first, so nothing more is heard; a turn being transcribed is
/// finished and dropped).
fn quit(bridge: &mut Bridge, active: bool, listener: Option<Listener>) {
    bridge.let_go();
    if active {
        bridge.turns.hearing(false);
    }
    if let Some(listener) = listener {
        listener.handle().set_muted(true);
        drop(listener.stop());
    }
}

/// Carries one event to the conversation and the snapshot.
fn deliver(bridge: &mut Bridge, shared: &Shared, event: Event) {
    shared.update(|s| {
        if let Some(heard) = bridge.handle(event, s) {
            shared.heard.lock().unwrap_or_else(|e| e.into_inner()).push(heard);
        }
    });
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{ConductorOptions, Live, Playout, SystemClock};

    fn live() -> Live {
        let card = vts_persona::Card::from_json(include_str!("../../vts-persona/tests/data/card_ko.json")).unwrap();
        let playout = Playout::new(24_000, Arc::new(SystemClock::new()));
        Live::start(card, ConductorOptions::default(), None, None, playout)
    }

    /// A recogniser whose loading panics says it failed (a scripted run
    /// waiting for it would otherwise wait for ever).
    #[test]
    fn a_load_that_panics_is_a_failure() {
        let live = live();
        let shared = Arc::new(Shared::default());
        let (commands, inbox) = mpsc::channel();
        let thread = {
            let (shared, turns) = (shared.clone(), live.turns());
            let load: Loader = Box::new(|| panic!("out of memory in the loader"));
            std::thread::spawn(move || run(inbox, turns, EarSettings::default(), None, shared, load))
        };
        let deadline = Instant::now() + Duration::from_secs(5);
        while !matches!(shared.snapshot.lock().unwrap().state, EarState::Failed(_)) {
            assert!(Instant::now() < deadline, "the failure was not reported");
            std::thread::sleep(Duration::from_millis(5));
        }
        let _ = commands.send(Command::Quit);
        thread.join().unwrap();
    }

    /// Auto that ends up on the CPU (no GPU in this build, or no room on
    /// it) loads the CPU's model, whisper-small, not a GPU's large one.
    #[test]
    fn auto_on_the_cpu_takes_the_cpu_model() {
        let settings = EarSettings { device: SttDevice::Auto, ..EarSettings::default() };
        if ModelId::Small.locate().is_err() {
            return eprintln!("skipped: whisper-small is not downloaded");
        }
        let (name, _, device) = settings.resolve().unwrap();
        if device.is_cpu() {
            assert_eq!(name, "small");
        }
        assert!(settings.check().is_ok());
        let missing = EarSettings { model: "/nonexistent/whisper".into(), ..EarSettings::default() };
        assert!(missing.check().unwrap_err().contains("nonexistent"), "{:?}", missing.check());
    }
}

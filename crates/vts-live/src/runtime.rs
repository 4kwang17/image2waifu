//! The threads around the conductor: the conductor's own (events in,
//! effects out, the playback clock watched), one LLM stream per turn, and
//! the TTS worker that owns the voice model and its device. The audio
//! output (a sound device's callback, a WAV file, a test) only takes
//! samples from the [`Playout`]; the UI only sends messages and reads the
//! snapshot and the cues, so it never waits.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use vts_persona::{Card, Language};

use crate::backend::{Llm, Tts, TtsFactory};
use crate::calibrate;
use crate::clock::Clock;
use crate::conductor::{
    Conductor, ConductorOptions, Effect, Event, Phase, Snapshot, SpeechJob, Turn, TurnId, TurnRecord, VoiceState,
};
use crate::cues::{Cues, SharedCues};
use crate::lipsync::VowelProfile;
use crate::playout::Playout;

/// How often the conductor checks the playback clock while a reply is
/// under way.
const TICK: Duration = Duration::from_millis(5);

enum Message {
    Event(Event),
    /// The user is speaking or being transcribed (background work waits).
    Hearing(bool),
    SetLlm(Option<Arc<dyn Llm>>),
    /// Replace the voice (carried out on the conductor's thread, so no
    /// sentence of a reply goes to the worker between the cut and the load).
    SetVoice(Option<TtsFactory>),
    Notify(Option<Box<dyn Fn() + Send>>),
    Quit,
}

enum TtsMessage {
    /// Load the voice of this generation (`None`: none). A load whose
    /// generation is no longer the newest is skipped (a newer one follows).
    Load(u64, Option<TtsFactory>),
    Job(SpeechJob),
    Quit,
}

/// What the conductor shares with the handles.
#[derive(Default)]
struct Shared {
    snapshot: Mutex<Snapshot>,
    records: Mutex<Vec<TurnRecord>>,
}

/// The running conversation. Dropping it stops the threads (a voice that
/// is still loading finishes loading on its own first).
pub struct Live {
    messages: Sender<Message>,
    tts: Sender<TtsMessage>,
    shared: Arc<Shared>,
    cues: SharedCues,
    playout: Playout,
    clock: Arc<dyn Clock>,
    /// The turn the TTS worker may speak for (0: none).
    tts_turn: Arc<AtomicU64>,
    /// Set when the threads stop: the worker's background work stops too.
    quit: Arc<AtomicBool>,
    conductor: Option<JoinHandle<()>>,
    worker: Option<JoinHandle<()>>,
}

/// Sends user turns and stops to a [`Live`] from any thread: what speech
/// recognition holds. It calls [`TurnSender::interrupt`] when the user
/// starts speaking (the voice stops at once) and
/// [`TurnSender::user_turn`] with the text when the user has finished.
#[derive(Clone)]
pub struct TurnSender {
    messages: Sender<Message>,
    clock: Arc<dyn Clock>,
    shared: Arc<Shared>,
}

impl TurnSender {
    /// What the user said, in `language` if known, finished at `ended_at`.
    pub fn user_turn(&self, text: impl Into<String>, language: Option<Language>, ended_at: Instant) {
        let ended_at = self.clock.now() - ended_at.elapsed().as_secs_f64();
        let turn = Turn { text: text.into(), language, ended_at };
        let _ = self.messages.send(Message::Event(Event::User(turn)));
    }

    /// Stops the reply now.
    pub fn interrupt(&self) {
        let _ = self.messages.send(Message::Event(Event::Stop));
    }

    /// Holds the reply where it is heard (`true`: the user started
    /// speaking, so she pauses at once), or lets it go on (`false`: it was
    /// a cough, nothing was said). A turn heard ([`TurnSender::user_turn`])
    /// cuts the held reply instead.
    pub fn hold(&self, held: bool) {
        let _ = self.messages.send(Message::Event(Event::Hold(held)));
    }

    /// The user is speaking, or what was said is being transcribed: the
    /// voice's background work (measuring its vowels) waits, so it takes no
    /// processor from the recogniser and holds up no reply.
    pub fn hearing(&self, active: bool) {
        let _ = self.messages.send(Message::Hearing(active));
    }

    /// What the character is doing now (speech recognition stops listening
    /// while she speaks: [`Phase::Speaking`]).
    pub fn phase(&self) -> Phase {
        self.shared.snapshot.lock().unwrap_or_else(|e| e.into_inner()).phase
    }
}

impl Live {
    /// Starts a conversation with `card`: the replies come from `llm` (set
    /// one later with [`Live::set_llm`]), are spoken by the voice `voice`
    /// builds on the TTS worker (`None`: text only) and played into
    /// `playout`, timed by its clock. Something must take the playout's
    /// samples (a sound device, a file sink) for the replies to be heard
    /// and end.
    pub fn start(
        card: Card,
        options: ConductorOptions,
        llm: Option<Arc<dyn Llm>>,
        voice: Option<TtsFactory>,
        playout: Playout,
    ) -> Live {
        let clock = playout.clock().clone();
        let hop = (options.lipsync.hop * playout.sample_rate() as f32).round().max(1.0) as usize;
        let cues = Cues::shared(hop);
        let shared = Arc::new(Shared::default());
        let (messages, inbox) = mpsc::channel();
        let (tts, tts_inbox) = mpsc::channel();
        let tts_turn = Arc::new(AtomicU64::new(0));
        let quit = Arc::new(AtomicBool::new(false));
        let flags = WorkerFlags {
            active: tts_turn.clone(),
            idle: Arc::new(AtomicBool::new(true)),
            queued: Arc::new(AtomicUsize::new(0)),
            voice: Arc::new(AtomicU64::new(0)),
            quit: quit.clone(),
        };

        let worker = {
            let events = messages.clone();
            let flags = flags.clone();
            std::thread::Builder::new()
                .name("vts-live tts".into())
                .spawn(move || tts_worker(tts_inbox, events, flags))
                .ok()
        };
        let has_voice = voice.is_some();
        let _ = tts.send(TtsMessage::Load(0, voice));

        let mut conductor = Conductor::new(card, options, playout.clone(), cues.clone());
        if has_voice {
            conductor.handle(Event::Voice(VoiceState::Loading), clock.now());
        }
        let thread = {
            let state = Runner {
                conductor,
                llm,
                notify: None,
                clock: clock.clone(),
                messages: messages.clone(),
                tts: tts.clone(),
                flags,
                cancels: HashMap::new(),
                shared: shared.clone(),
                published: None,
                records: 0,
                hearing: false,
            };
            std::thread::Builder::new().name("vts-live conductor".into()).spawn(move || state.run(inbox)).ok()
        };
        Live { messages, tts, shared, cues, playout, clock, tts_turn, quit, conductor: thread, worker }
    }

    /// A handle for speech recognition (or any other source of turns).
    pub fn turns(&self) -> TurnSender {
        TurnSender { messages: self.messages.clone(), clock: self.clock.clone(), shared: self.shared.clone() }
    }

    /// The user said `text` (typed: it ended now).
    pub fn say(&self, text: impl Into<String>) {
        self.turns().user_turn(text, None, Instant::now());
    }

    /// The user said `text`, in `language` if known, ending at `ended_at`.
    pub fn user_turn(&self, text: impl Into<String>, language: Option<Language>, ended_at: Instant) {
        self.turns().user_turn(text, language, ended_at);
    }

    /// Stops the reply now: the audio, the LLM stream and the speech.
    pub fn interrupt(&self) {
        self.turns().interrupt();
    }

    /// Replies in `language` from the next turn on.
    pub fn set_language(&self, language: Language) {
        let _ = self.messages.send(Message::Event(Event::Language(language)));
    }

    /// The LLM for the next turns.
    pub fn set_llm(&self, llm: Option<Arc<dyn Llm>>) {
        let _ = self.messages.send(Message::SetLlm(llm));
    }

    /// Replaces the voice: the reply under way stops (the history keeps
    /// what was heard), the old model is dropped, then the new one loads on
    /// the TTS worker (`None`: text only).
    pub fn set_voice(&self, voice: Option<TtsFactory>) {
        let _ = self.messages.send(Message::SetVoice(voice));
    }

    /// Called (from the conductor's thread) whenever the snapshot changes:
    /// e.g. asks the UI for a frame.
    pub fn set_notify(&self, notify: Option<Box<dyn Fn() + Send>>) {
        let _ = self.messages.send(Message::Notify(notify));
    }

    /// The conversation as the UI shows it.
    pub fn snapshot(&self) -> Snapshot {
        self.shared.snapshot.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Finished turns, oldest first.
    pub fn records(&self) -> Vec<TurnRecord> {
        self.shared.records.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// How many turns have finished (without copying them).
    pub fn record_count(&self) -> usize {
        self.shared.records.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// The finished turns from the `start`th on (those not seen yet).
    pub fn records_from(&self, start: usize) -> Vec<TurnRecord> {
        let records = self.shared.records.lock().unwrap_or_else(|e| e.into_inner());
        records.get(start..).map(<[TurnRecord]>::to_vec).unwrap_or_default()
    }

    /// The puppet's cues (for [`crate::PuppetDriver::drive`]).
    pub fn cues(&self) -> &SharedCues {
        &self.cues
    }

    pub fn playout(&self) -> &Playout {
        &self.playout
    }

    /// The playout position heard now.
    pub fn heard(&self) -> u64 {
        self.playout.heard()
    }

    /// Stops the threads and waits for them (the TTS worker for at most
    /// `wait`: a model still loading is left to finish on its own).
    pub fn shutdown(mut self, wait: Duration) {
        self.stop_threads();
        if let Some(thread) = self.conductor.take() {
            let _ = thread.join();
        }
        if let Some(thread) = self.worker.take() {
            let deadline = Instant::now() + wait;
            while !thread.is_finished() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(10));
            }
            if thread.is_finished() {
                let _ = thread.join();
            }
        }
    }

    fn stop_threads(&self) {
        self.tts_turn.store(0, Ordering::SeqCst);
        self.quit.store(true, Ordering::SeqCst);
        let _ = self.messages.send(Message::Quit);
        let _ = self.tts.send(TtsMessage::Quit);
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        self.stop_threads();
        if let Some(thread) = self.conductor.take() {
            let _ = thread.join();
        }
    }
}

/// The conductor's thread.
struct Runner {
    conductor: Conductor,
    llm: Option<Arc<dyn Llm>>,
    notify: Option<Box<dyn Fn() + Send>>,
    clock: Arc<dyn Clock>,
    messages: Sender<Message>,
    tts: Sender<TtsMessage>,
    flags: WorkerFlags,
    /// Cancel flags of the LLM streams under way.
    cancels: HashMap<TurnId, Arc<AtomicBool>>,
    shared: Arc<Shared>,
    published: Option<Snapshot>,
    records: usize,
    /// The user is speaking or being transcribed.
    hearing: bool,
}

impl Runner {
    fn run(mut self, inbox: Receiver<Message>) {
        loop {
            let wait = if self.conductor.busy() { TICK } else { Duration::from_millis(100) };
            let mut effects = Vec::new();
            match inbox.recv_timeout(wait) {
                Ok(Message::Event(event)) => effects = self.conductor.handle(event, self.clock.now()),
                Ok(Message::Hearing(active)) => self.hearing = active,
                Ok(Message::SetLlm(llm)) => self.llm = llm,
                Ok(Message::SetVoice(voice)) => effects = self.set_voice(voice),
                Ok(Message::Notify(notify)) => self.notify = notify,
                Ok(Message::Quit) | Err(RecvTimeoutError::Disconnected) => break,
                Err(RecvTimeoutError::Timeout) => {}
            }
            effects.extend(self.conductor.tick(self.clock.now()));
            for effect in effects {
                self.execute(effect);
            }
            self.flags.idle.store(!self.conductor.busy() && !self.hearing, Ordering::SeqCst);
            self.publish();
        }
        for cancel in self.cancels.values() {
            cancel.store(true, Ordering::SeqCst);
        }
    }

    /// Cuts the reply under way (its sentences are not left waiting for a
    /// voice that is going), then has the worker drop the old voice and load
    /// the new one; a load still under way is abandoned.
    fn set_voice(&mut self, voice: Option<TtsFactory>) -> Vec<Effect> {
        let now = self.clock.now();
        let mut effects = self.conductor.handle(Event::Stop, now);
        let generation = self.flags.voice.fetch_add(1, Ordering::SeqCst) + 1;
        let state = if voice.is_some() { VoiceState::Loading } else { VoiceState::Off };
        let _ = self.tts.send(TtsMessage::Load(generation, voice));
        effects.extend(self.conductor.handle(Event::Voice(state), now));
        effects
    }

    fn execute(&mut self, effect: Effect) {
        match effect {
            Effect::StartLlm { turn, request } => {
                self.flags.idle.store(false, Ordering::SeqCst);
                self.flags.active.store(turn, Ordering::SeqCst);
                self.cancels.retain(|_, c| !c.load(Ordering::SeqCst));
                let Some(llm) = self.llm.clone() else {
                    let error = "no LLM server is set up".to_owned();
                    let _ = self.messages.send(Message::Event(Event::LlmFailed { turn, error }));
                    return;
                };
                let cancel = Arc::new(AtomicBool::new(false));
                self.cancels.insert(turn, cancel.clone());
                let events = self.messages.clone();
                let spawned = std::thread::Builder::new().name("vts-live llm".into()).spawn(move || {
                    let mut on_delta = |text: &str| {
                        !cancel.load(Ordering::SeqCst)
                            && events.send(Message::Event(Event::LlmDelta { turn, text: text.to_owned() })).is_ok()
                    };
                    let result = llm.stream(&request, &mut on_delta);
                    if cancel.load(Ordering::SeqCst) {
                        return;
                    }
                    let event = match result {
                        Ok(()) => Event::LlmDone { turn },
                        Err(error) => Event::LlmFailed { turn, error },
                    };
                    let _ = events.send(Message::Event(event));
                    cancel.store(true, Ordering::SeqCst);
                });
                if let Err(e) = spawned {
                    let error = format!("cannot start the LLM thread: {e}");
                    let _ = self.messages.send(Message::Event(Event::LlmFailed { turn, error }));
                }
            }
            Effect::CancelLlm { turn } => {
                if let Some(cancel) = self.cancels.remove(&turn) {
                    cancel.store(true, Ordering::SeqCst);
                }
            }
            Effect::Speak(job) => {
                self.flags.queued.fetch_add(1, Ordering::SeqCst);
                if self.tts.send(TtsMessage::Job(job)).is_err() {
                    self.flags.queued.fetch_sub(1, Ordering::SeqCst);
                }
            }
            Effect::CancelSpeech => self.flags.active.store(0, Ordering::SeqCst),
        }
    }

    fn publish(&mut self) {
        let snapshot = self.conductor.snapshot();
        let records = self.conductor.records();
        if records.len() != self.records {
            let mut shared = self.shared.records.lock().unwrap_or_else(|e| e.into_inner());
            shared.extend_from_slice(&records[self.records..]);
            self.records = records.len();
        }
        if self.published.as_ref() != Some(&snapshot) {
            *self.shared.snapshot.lock().unwrap_or_else(|e| e.into_inner()) = snapshot.clone();
            self.published = Some(snapshot);
            if let Some(notify) = &self.notify {
                notify();
            }
        }
    }
}

/// What the TTS worker shares with the conductor's thread.
#[derive(Clone)]
struct WorkerFlags {
    /// The turn it may speak for (0: none).
    active: Arc<AtomicU64>,
    /// No reply is under way: time to measure the voice's vowels.
    idle: Arc<AtomicBool>,
    /// Jobs sent and not yet taken.
    queued: Arc<AtomicUsize>,
    /// The newest voice's generation (each `set_voice` adds one).
    voice: Arc<AtomicU64>,
    /// The runtime is stopping.
    quit: Arc<AtomicBool>,
}

impl WorkerFlags {
    /// Whether background work for the voice of `generation` may go on: no
    /// reply under way or waiting, the voice not replaced, no shutdown.
    fn free_for(&self, generation: u64) -> bool {
        self.idle.load(Ordering::SeqCst)
            && self.queued.load(Ordering::SeqCst) == 0
            && self.voice.load(Ordering::SeqCst) == generation
            && !self.quit.load(Ordering::SeqCst)
    }
}

/// The TTS worker: owns the voice, speaks the jobs of the active turn in
/// order, skips the rest; while the conversation is idle it measures the
/// voice's vowel templates (once per voice, then cached).
fn tts_worker(inbox: Receiver<TtsMessage>, events: Sender<Message>, flags: WorkerFlags) {
    let send = |event: Event| {
        let _ = events.send(Message::Event(event));
    };
    let mut tts: Option<Box<dyn Tts>> = None;
    let mut calibration: Option<Calibration> = None;
    loop {
        let message = if calibration.is_some() {
            match inbox.try_recv() {
                Ok(message) => message,
                Err(TryRecvError::Disconnected) => break,
                Err(TryRecvError::Empty) => {
                    let free = calibration.as_ref().is_some_and(|c| flags.free_for(c.generation));
                    if let (true, Some(voice), Some(c)) = (free, tts.as_mut(), calibration.as_mut()) {
                        match c.step(voice.as_mut(), &flags) {
                            None => {}
                            Some(Ok(profile)) => {
                                calibrate::save(&c.key, &profile);
                                send(Event::Vowels(Box::new(profile)));
                                calibration = None;
                            }
                            Some(Err(why)) => {
                                eprintln!("vts-live: the vowels were not measured: {why}");
                                calibration = None;
                            }
                        }
                        continue;
                    }
                    match inbox.recv_timeout(Duration::from_millis(50)) {
                        Ok(message) => message,
                        Err(RecvTimeoutError::Timeout) => continue,
                        Err(RecvTimeoutError::Disconnected) => break,
                    }
                }
            }
        } else {
            match inbox.recv() {
                Ok(message) => message,
                Err(_) => break,
            }
        };
        match message {
            TtsMessage::Quit => break,
            TtsMessage::Load(generation, factory) => {
                // The old model goes before the new one loads.
                tts = None;
                calibration = None;
                let current = || flags.voice.load(Ordering::SeqCst) == generation;
                if !current() {
                    // Replaced again before it loaded: the newer load follows.
                    continue;
                }
                let Some(factory) = factory else {
                    // (Said again here: a voice that finished loading just
                    // as it was replaced may have said it was ready.)
                    send(Event::Voice(VoiceState::Off));
                    continue;
                };
                send(Event::Voice(VoiceState::Loading));
                let loaded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(factory));
                if !current() {
                    // Replaced while it loaded: dropped unannounced.
                    continue;
                }
                match loaded {
                    Ok(Ok(loaded)) => {
                        send(Event::Voice(VoiceState::Ready(loaded.describe())));
                        send(Event::VoiceSpeed(loaded.speed_hint()));
                        match loaded.voice_key() {
                            Some(key) => match calibrate::load(&key) {
                                Some(profile) => send(Event::Vowels(Box::new(profile))),
                                None => {
                                    send(Event::Vowels(Box::default()));
                                    calibration = Some(Calibration::new(key, loaded.voice_language(), generation));
                                }
                            },
                            // Not measured: the default templates, not the
                            // last voice's.
                            None => send(Event::Vowels(Box::default())),
                        }
                        tts = Some(loaded);
                    }
                    Ok(Err(error)) => send(Event::Voice(VoiceState::Failed(error))),
                    Err(_) => send(Event::Voice(VoiceState::Failed("loading the voice panicked".into()))),
                }
            }
            TtsMessage::Job(job) => {
                flags.queued.fetch_sub(1, Ordering::SeqCst);
                let active = &flags.active;
                let (turn, seq) = (job.turn, job.seq);
                if active.load(Ordering::SeqCst) != turn {
                    continue;
                }
                let Some(voice) = tts.as_mut() else {
                    send(Event::SpeechFailed { turn, seq, error: "no voice".into() });
                    continue;
                };
                let mut on_audio = |samples: &[f32]| {
                    if active.load(Ordering::SeqCst) != turn {
                        return false;
                    }
                    send(Event::Audio { turn, seq, samples: samples.to_vec() });
                    true
                };
                let started = Instant::now();
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    voice.speak(&job.text, job.language, &mut on_audio)
                }))
                .unwrap_or_else(|_| Err("the voice panicked".into()));
                if active.load(Ordering::SeqCst) != turn {
                    continue;
                }
                send(Event::SpeechTime { turn, seq, seconds: started.elapsed().as_secs_f64() });
                send(match result {
                    Ok(()) => Event::SpeechDone { turn, seq },
                    Err(error) => Event::SpeechFailed { turn, seq, error },
                });
            }
        }
    }
}

/// The vowel measurement under way: one clip per vowel, each spoken while
/// nothing else waits (a clip cut by a new turn is spoken again later; a
/// new voice or the runtime stopping ends it within a piece).
struct Calibration {
    key: String,
    language: vts_voice::Language,
    /// The voice's generation.
    generation: u64,
    clips: Vec<(char, Vec<f32>)>,
    failures: u32,
}

impl Calibration {
    fn new(key: String, language: vts_voice::Language, generation: u64) -> Self {
        Self { key, language, generation, clips: Vec::new(), failures: 0 }
    }

    /// Speaks the next vowel; the templates once all five are in.
    fn step(&mut self, voice: &mut dyn Tts, flags: &WorkerFlags) -> Option<Result<VowelProfile, String>> {
        let texts = calibrate::vowel_texts(self.language);
        let (vowel, text) = texts[self.clips.len().min(texts.len() - 1)];
        let generation = self.generation;
        let free = || flags.free_for(generation);
        let mut samples = Vec::new();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            voice.speak(text, self.language, &mut |piece| {
                samples.extend_from_slice(piece);
                free()
            })
        }))
        .unwrap_or_else(|_| Err("the voice panicked".into()));
        if !free() {
            return None;
        }
        if let Err(e) = result {
            self.failures += 1;
            return (self.failures >= 3).then_some(Err(e));
        }
        self.clips.push((vowel, samples));
        if self.clips.len() < texts.len() {
            return None;
        }
        let refs: Vec<(char, &[f32])> = self.clips.iter().map(|(v, c)| (*v, c.as_slice())).collect();
        Some(
            VowelProfile::calibrate(voice.sample_rate(), &refs).ok_or_else(|| "the clips held too little voice".into()),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Keyless;

    impl Tts for Keyless {
        fn describe(&self) -> String {
            "keyless".into()
        }

        fn speak(&mut self, _: &str, _: vts_voice::Language, _: &mut dyn FnMut(&[f32]) -> bool) -> Result<(), String> {
            Ok(())
        }
    }

    /// A voice that is not measured gets the default vowel templates, not
    /// those of the voice before it.
    #[test]
    fn a_voice_without_measurement_resets_the_vowel_templates() {
        let (tts, inbox) = mpsc::channel();
        let (events, received) = mpsc::channel();
        let flags = WorkerFlags {
            active: Arc::default(),
            idle: Arc::new(AtomicBool::new(false)),
            queued: Arc::default(),
            voice: Arc::default(),
            quit: Arc::default(),
        };
        let worker = std::thread::spawn(move || tts_worker(inbox, events, flags));
        tts.send(TtsMessage::Load(0, Some(Box::new(|| Ok(Box::new(Keyless) as Box<dyn Tts>))))).unwrap();
        tts.send(TtsMessage::Quit).unwrap();
        worker.join().unwrap();
        let vowels: Vec<VowelProfile> = received
            .try_iter()
            .filter_map(|m| match m {
                Message::Event(Event::Vowels(profile)) => Some(*profile),
                _ => None,
            })
            .collect();
        assert_eq!(vowels.len(), 1);
        assert_eq!(vowels[0].templates, VowelProfile::default().templates);
    }
}

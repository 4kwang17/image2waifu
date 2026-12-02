//! The live runtime's ear (`docs/design/stt.md`, "Listener").
//!
//! Three threads, so a slow transcription never holds up the microphone:
//!
//! ```text
//! source ──chunks──► turns ──utterances──► transcriber ──► Event channel
//! (mic / file)      resample, gate,        Whisper, checks
//!                   VAD + segmenter
//! ```
//!
//! The *turns* thread sends [`Event::SpeechStarted`] (tentative: a cough is
//! discarded later), [`Event::SpeechEnded`] when a turn is over and goes to
//! the transcriber, and [`Event::Discarded`]; the *transcriber* thread sends
//! [`Event::Utterance`] or a [`Event::Discarded`] for audio that held no
//! words or could not be transcribed, so every `SpeechEnded` is answered.
//! A [`ListenerHandle`] mutes the microphone, tells the listener
//! when the character speaks (half-duplex: its own voice from the speakers
//! is not transcribed, see stt.md "Echo"), presses and releases
//! push-to-talk, and stops it all.
//!
//! The gate follows AIRI's echo gate (MIT,
//! `packages/stage-ui/src/stores/voice.ts`: speech is accepted while the
//! character speaks only when the input has echo cancellation, which this
//! listener does not have yet).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::audio::{Audio, Resampler};
use crate::vad::{DiscardReason, Mode, Segment, SegmentEvent, Segmenter, VadConfig};
use crate::whisper::LanguageChoice;
use crate::{Error, SAMPLE_RATE, TranscribeOptions, Transcriber, Transcript, cer};

/// Where the audio comes from.
#[derive(Debug, Clone)]
pub enum Source {
    /// The input device whose id or name contains this (the default input
    /// when `None`).
    #[cfg(feature = "mic")]
    Microphone { device: Option<String> },
    /// A WAV file, at the pace of real time (as a microphone would deliver
    /// it) or as fast as it can be read.
    File { path: PathBuf, realtime: bool },
    /// Audio in memory, likewise.
    Samples { audio: Audio, realtime: bool },
}

/// Listener settings.
#[derive(Debug, Clone, PartialEq)]
pub struct ListenerConfig {
    pub mode: Mode,
    pub vad: VadConfig,
    pub transcribe: TranscribeOptions,
    /// How long the microphone stays ignored after the character stops
    /// speaking: the speakers' latency and the room's echo.
    pub echo_tail_ms: u32,
    /// Utterances less confident than this (see
    /// [`crate::Transcript::confidence`]) are discarded.
    pub min_confidence: Option<f32>,
    /// Whole transcripts that are dropped: what Whisper writes over noise
    /// and silence (its training data's video endings). Compared after
    /// [`cer::normalise`].
    pub drop_phrases: Vec<String>,
    /// Start muted ([`ListenerHandle::set_muted`] unmutes).
    pub muted: bool,
    /// An utterance whose `<|nospeech|>` probability is above this and whose
    /// confidence is below [`no_speech_max_confidence`](Self::no_speech_max_confidence)
    /// is taken as having no words. Stricter than transformers' rule (which
    /// needs an average log probability below -1): Whisper writes "MBC 뉴스
    /// ...입니다" over silence at exactly -1.00 (stt.md, "Hallucinations").
    pub no_speech_prob: f32,
    pub no_speech_max_confidence: f32,
}

impl Default for ListenerConfig {
    fn default() -> Self {
        Self {
            mode: Mode::Continuous,
            vad: VadConfig::default(),
            transcribe: TranscribeOptions::default(),
            echo_tail_ms: 300,
            min_confidence: Some(0.4),
            drop_phrases: DEFAULT_DROP_PHRASES.iter().map(|s| (*s).to_owned()).collect(),
            muted: false,
            no_speech_prob: 0.6,
            no_speech_max_confidence: 0.5,
        }
    }
}

impl ListenerConfig {
    /// Why a transcript is not an utterance, if it is not: no words, a
    /// dropped phrase, too little confidence.
    pub fn judge(&self, t: &Transcript) -> Option<Discard> {
        let text = cer::normalise(&t.text);
        if t.no_speech
            || text.is_empty()
            || (t.no_speech_prob > self.no_speech_prob && t.confidence() < self.no_speech_max_confidence)
        {
            Some(Discard::NoSpeech)
        } else if self.drop_phrases.iter().any(|p| cer::normalise(p) == text) {
            Some(Discard::Phrase { text: t.text.clone() })
        } else if self.min_confidence.is_some_and(|m| t.confidence() < m) {
            Some(Discard::LowConfidence { text: t.text.clone(), confidence: t.confidence() })
        } else {
            None
        }
    }
}

/// Whisper's best-known inventions over silence in Korean and Japanese.
pub const DEFAULT_DROP_PHRASES: &[&str] = &[
    "시청해주셔서 감사합니다",
    "시청해 주셔서 감사합니다",
    "구독과 좋아요 부탁드립니다",
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございます",
    "チャンネル登録よろしくお願いします",
];

/// One transcribed turn.
#[derive(Debug, Clone, PartialEq)]
pub struct Utterance {
    pub text: String,
    /// The language code it was transcribed in (`ko`, `ja`, ...).
    pub language: String,
    /// Where the speech started and ended, in seconds since the listener
    /// started (stream time).
    pub start: f64,
    pub end: f64,
    /// [`crate::Transcript::confidence`], in `[0, 1]`.
    pub confidence: f32,
    pub avg_logprob: f32,
    pub no_speech_prob: f32,
    /// Seconds of speech the detector heard in it.
    pub speech_secs: f32,
    /// Seconds the transcription took.
    pub transcribe_secs: f32,
    /// Whether the turn was cut at the length limit (the speaker had not
    /// finished; the next utterance continues it).
    pub cut: bool,
    /// When the speech ended on this machine's clock (for a live source;
    /// latencies count from it). For a file read faster than real time it
    /// only orders the turns.
    pub ended_at: Instant,
}

/// A turn on its way to the transcriber.
struct Job {
    segment: Segment,
    ended_at: Instant,
}

/// Why a turn produced no utterance.
#[derive(Debug, Clone, PartialEq)]
pub enum Discard {
    /// Less speech than the minimum.
    TooShort,
    /// Muted, or the character spoke, while it was going on.
    Muted,
    /// Whisper heard no words.
    NoSpeech,
    /// Below [`ListenerConfig::min_confidence`].
    LowConfidence { text: String, confidence: f32 },
    /// One of [`ListenerConfig::drop_phrases`].
    Phrase { text: String },
    /// The transcription failed (out of GPU memory, a model error); the
    /// listener goes on with the next turn.
    Failed { error: String },
}

/// What the listener reports.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// Listening began.
    Started {
        source: String,
        sample_rate: u32,
    },
    /// Someone started speaking (stream seconds). Tentative.
    SpeechStarted {
        at: f64,
    },
    /// The turn is over; it is being transcribed.
    SpeechEnded {
        start: f64,
        end: f64,
    },
    Utterance(Utterance),
    Discarded {
        start: f64,
        end: f64,
        reason: Discard,
    },
    /// Something failed; listening may go on (a bad utterance) or end.
    Error(String),
    /// The source ended or the listener was stopped; nothing follows.
    Finished,
}

#[derive(Debug)]
struct Shared {
    muted: AtomicBool,
    speaking: AtomicBool,
    pressed: AtomicBool,
    mode: AtomicU8,
    stop: AtomicBool,
    /// f32 bits of the last frame's level (dBFS).
    level: AtomicU32,
    /// When the character last stopped speaking.
    speaking_ended: Mutex<Option<Instant>>,
    mute_until: Mutex<Option<Instant>>,
    /// Stream samples the turns thread has handled.
    position: AtomicU32,
}

fn mode_code(mode: Mode) -> u8 {
    match mode {
        Mode::Continuous => 0,
        Mode::PushToTalk => 1,
    }
}

/// Controls a running [`Listener`] from any thread.
#[derive(Debug, Clone)]
pub struct ListenerHandle {
    shared: Arc<Shared>,
    echo_tail: Duration,
}

impl ListenerHandle {
    /// Mutes or unmutes the input (the user's own switch).
    pub fn set_muted(&self, muted: bool) {
        self.shared.muted.store(muted, Ordering::SeqCst);
    }

    /// Half-duplex: the character is speaking (`true` when its audio starts
    /// playing, `false` when it ends). While it speaks, and for the echo
    /// tail after, the microphone is ignored.
    pub fn set_speaking(&self, speaking: bool) {
        let was = self.shared.speaking.swap(speaking, Ordering::SeqCst);
        if was && !speaking {
            *self.shared.speaking_ended.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
        }
    }

    /// Ignores the input for `duration` from now (a clip of known length
    /// about to play); the echo tail is added.
    pub fn mute_for(&self, duration: Duration) {
        let until = Instant::now() + duration + self.echo_tail;
        let mut slot = self.shared.mute_until.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none_or(|t| t < until) {
            *slot = Some(until);
        }
    }

    /// Push-to-talk: the key went down (`true`) or up. A press opens the
    /// microphone even while the character speaks (the app should stop its
    /// voice): only [`set_muted`](Self::set_muted) overrides it.
    pub fn set_pressed(&self, pressed: bool) {
        self.shared.pressed.store(pressed, Ordering::SeqCst);
    }

    pub fn set_mode(&self, mode: Mode) {
        self.shared.mode.store(mode_code(mode), Ordering::SeqCst);
    }

    /// The input's level (dBFS) over the last 20 ms, for a meter.
    pub fn level_db(&self) -> f32 {
        f32::from_bits(self.shared.level.load(Ordering::Relaxed))
    }

    /// Seconds of audio handled so far.
    pub fn position_secs(&self) -> f64 {
        f64::from(self.shared.position.load(Ordering::Relaxed)) / f64::from(SAMPLE_RATE)
    }

    /// Asks the listener to stop; [`Event::Finished`] follows.
    pub fn stop(&self) {
        self.shared.stop.store(true, Ordering::SeqCst);
    }

    /// Whether input is ignored now.
    pub fn gated(&self) -> bool {
        let s = &self.shared;
        if s.muted.load(Ordering::SeqCst) {
            return true;
        }
        if s.mode.load(Ordering::SeqCst) == mode_code(Mode::PushToTalk) && s.pressed.load(Ordering::SeqCst) {
            return false;
        }
        let now = Instant::now();
        s.speaking.load(Ordering::SeqCst)
            || s.speaking_ended.lock().unwrap_or_else(|e| e.into_inner()).is_some_and(|t| now < t + self.echo_tail)
            || s.mute_until.lock().unwrap_or_else(|e| e.into_inner()).is_some_and(|t| now < t)
    }
}

/// Audio from the source thread, at its own rate.
struct Chunk {
    samples: Vec<f32>,
    rate: u32,
}

/// A listener that did not start: why, and the transcriber back (`None`
/// only when the machine could not start a thread).
pub struct NotStarted {
    pub transcriber: Option<Transcriber>,
    pub error: Error,
}

impl std::fmt::Debug for NotStarted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NotStarted").field("error", &self.error).finish_non_exhaustive()
    }
}

/// A running listener. Dropping it stops it (without waiting).
pub struct Listener {
    handle: ListenerHandle,
    events: Receiver<Event>,
    source: Option<JoinHandle<()>>,
    turns: Option<JoinHandle<()>>,
    transcribe: Option<JoinHandle<Transcriber>>,
}

impl std::fmt::Debug for Listener {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Listener").field("handle", &self.handle).finish_non_exhaustive()
    }
}

impl Listener {
    /// Starts listening to `source` with `transcriber`, which the listener
    /// owns until [`stop`](Self::stop) gives it back. A microphone that
    /// cannot be opened is an error here; later failures are
    /// [`Event::Error`]s.
    pub fn start(transcriber: Transcriber, source: Source, config: ListenerConfig) -> Result<Self, Error> {
        Self::try_start(transcriber, source, config).map_err(|e| e.error)
    }

    /// [`start`](Self::start), giving the transcriber back when the source
    /// cannot be opened (no microphone, an unreadable file), so a caller
    /// can try another source without loading the model again. (`None`
    /// only when the machine cannot start a thread.)
    pub fn try_start(
        transcriber: Transcriber,
        source: Source,
        config: ListenerConfig,
    ) -> Result<Self, Box<NotStarted>> {
        let fail = |transcriber, error| Box::new(NotStarted { transcriber, error });
        if let LanguageChoice::Fixed(code) = &config.transcribe.decode.language
            && !transcriber.knows_language(code)
        {
            let error = Error::Unsupported(format!("this model has no language {code:?}"));
            return Err(fail(Some(transcriber), error));
        }
        let shared = Arc::new(Shared {
            muted: AtomicBool::new(config.muted),
            speaking: AtomicBool::new(false),
            pressed: AtomicBool::new(false),
            mode: AtomicU8::new(mode_code(config.mode)),
            stop: AtomicBool::new(false),
            level: AtomicU32::new((-100f32).to_bits()),
            speaking_ended: Mutex::new(None),
            mute_until: Mutex::new(None),
            position: AtomicU32::new(0),
        });
        let handle = ListenerHandle { shared, echo_tail: Duration::from_millis(u64::from(config.echo_tail_ms)) };
        let (event_tx, events) = mpsc::channel();
        let (chunk_tx, chunk_rx) = mpsc::channel::<Chunk>();
        let (job_tx, job_rx) = mpsc::channel::<Job>();

        let source = match spawn_source(source, chunk_tx, event_tx.clone(), handle.clone()) {
            Ok(thread) => thread,
            Err(e) => return Err(fail(Some(transcriber), e)),
        };
        let turns = {
            let (handle, events, config) = (handle.clone(), event_tx.clone(), config.clone());
            std::thread::Builder::new()
                .name("vts-stt-turns".into())
                .spawn(move || turns_thread(chunk_rx, job_tx, events, handle, config))
        };
        let turns = match turns {
            Ok(thread) => thread,
            Err(e) => {
                handle.stop();
                return Err(fail(Some(transcriber), Error::Device(format!("cannot start a thread: {e}"))));
            }
        };
        let transcribe = std::thread::Builder::new()
            .name("vts-stt-transcribe".into())
            .spawn(move || transcribe_thread(transcriber, job_rx, event_tx, config))
            .map_err(|e| {
                handle.stop();
                fail(None, Error::Device(format!("cannot start a thread: {e}")))
            })?;
        Ok(Self { handle, events, source: Some(source), turns: Some(turns), transcribe: Some(transcribe) })
    }

    /// The events, in order. The channel ends after [`Event::Finished`].
    pub fn events(&self) -> &Receiver<Event> {
        &self.events
    }

    pub fn handle(&self) -> ListenerHandle {
        self.handle.clone()
    }

    /// Stops listening, waits for the threads (an utterance being
    /// transcribed is finished first) and gives the transcriber back.
    pub fn stop(mut self) -> Option<Transcriber> {
        self.handle.stop();
        self.join()
    }

    /// Waits until the source ends (a file) and everything is transcribed,
    /// then gives the transcriber back.
    pub fn wait(mut self) -> Option<Transcriber> {
        self.join()
    }

    fn join(&mut self) -> Option<Transcriber> {
        if let Some(t) = self.source.take() {
            let _ = t.join();
        }
        if let Some(t) = self.turns.take() {
            let _ = t.join();
        }
        self.transcribe.take().and_then(|t| t.join().ok())
    }
}

impl Drop for Listener {
    fn drop(&mut self) {
        self.handle.stop();
    }
}

fn spawn_source(
    source: Source,
    chunks: Sender<Chunk>,
    events: Sender<Event>,
    handle: ListenerHandle,
) -> Result<JoinHandle<()>, Error> {
    let spawn = |name: &str, f: Box<dyn FnOnce() + Send>| {
        std::thread::Builder::new()
            .name(name.into())
            .spawn(f)
            .map_err(|e| Error::Device(format!("cannot start a thread: {e}")))
    };
    match source {
        #[cfg(feature = "mic")]
        Source::Microphone { device } => {
            // The stream is opened on its own thread (some backends want it
            // kept where it was made); the result comes back here.
            let (ready_tx, ready_rx) = mpsc::channel::<Result<(String, u32), Error>>();
            let errors = events.clone();
            let thread = spawn(
                "vts-stt-mic",
                Box::new(move || {
                    let rate = Arc::new(AtomicU32::new(0));
                    let rate_in = Arc::clone(&rate);
                    let sink = chunks.clone();
                    let opened = crate::mic::open(
                        device.as_deref(),
                        move |samples| {
                            let _ =
                                sink.send(Chunk { samples: samples.to_vec(), rate: rate_in.load(Ordering::Relaxed) });
                        },
                        move |e| {
                            let _ = errors.send(Event::Error(format!("microphone: {e}")));
                        },
                    );
                    let mic = match opened {
                        Ok(mic) => mic,
                        Err(e) => {
                            let _ = ready_tx.send(Err(e));
                            return;
                        }
                    };
                    rate.store(mic.sample_rate, Ordering::Relaxed);
                    let _ = ready_tx.send(Ok((mic.name.clone(), mic.sample_rate)));
                    while !handle.shared.stop.load(Ordering::SeqCst) {
                        std::thread::sleep(Duration::from_millis(20));
                    }
                    drop(mic);
                    drop(chunks);
                }),
            )?;
            match ready_rx.recv() {
                Ok(Ok((name, rate))) => {
                    let _ = events.send(Event::Started { source: format!("microphone: {name}"), sample_rate: rate });
                    Ok(thread)
                }
                Ok(Err(e)) => {
                    let _ = thread.join();
                    Err(e)
                }
                Err(_) => Err(Error::Device("the microphone thread ended".into())),
            }
        }
        Source::File { path, realtime } => {
            let audio = Audio::read_wav(&path)?;
            let name = format!("file: {}", path.display());
            spawn("vts-stt-file", Box::new(move || feed(audio, realtime, name, chunks, events, handle)))
        }
        Source::Samples { audio, realtime } => {
            spawn("vts-stt-samples", Box::new(move || feed(audio, realtime, "samples".into(), chunks, events, handle)))
        }
    }
}

/// Sends `audio` in 20 ms chunks, at the pace of real time if asked.
fn feed(
    audio: Audio,
    realtime: bool,
    name: String,
    chunks: Sender<Chunk>,
    events: Sender<Event>,
    handle: ListenerHandle,
) {
    let _ = events.send(Event::Started { source: name, sample_rate: audio.sample_rate });
    let per_chunk = (audio.sample_rate as usize / 50).max(1);
    let began = Instant::now();
    for (i, c) in audio.samples.chunks(per_chunk).enumerate() {
        if handle.shared.stop.load(Ordering::SeqCst) {
            break;
        }
        if realtime {
            let due = began + Duration::from_secs_f64((i * per_chunk) as f64 / f64::from(audio.sample_rate));
            if let Some(wait) = due.checked_duration_since(Instant::now()) {
                std::thread::sleep(wait);
            }
        }
        if chunks.send(Chunk { samples: c.to_vec(), rate: audio.sample_rate }).is_err() {
            break;
        }
    }
}

fn turns_thread(
    chunks: Receiver<Chunk>,
    jobs: Sender<Job>,
    events: Sender<Event>,
    handle: ListenerHandle,
    config: ListenerConfig,
) {
    let mut seg = Segmenter::new(config.vad.clone(), config.mode);
    let mut resampler: Option<Resampler> = None;
    let mut buf = Vec::new();
    // `now`: the stream time the segmenter has reached, to place a turn's
    // end on the wall clock.
    let emit = |events_out: Vec<SegmentEvent>, now: f64, jobs: &Sender<Job>| {
        for e in events_out {
            match e {
                SegmentEvent::SpeechStarted { at } => {
                    let _ = events.send(Event::SpeechStarted { at });
                }
                SegmentEvent::Utterance(segment) => {
                    let _ = events.send(Event::SpeechEnded { start: segment.start, end: segment.end });
                    let lag = Duration::from_secs_f64((now - segment.end).max(0.0));
                    let ended_at = Instant::now().checked_sub(lag).unwrap_or_else(Instant::now);
                    let _ = jobs.send(Job { segment, ended_at });
                }
                SegmentEvent::Discarded { start, end, reason } => {
                    let reason = match reason {
                        DiscardReason::TooShort => Discard::TooShort,
                        DiscardReason::Muted => Discard::Muted,
                    };
                    let _ = events.send(Event::Discarded { start, end, reason });
                }
            }
        }
    };
    loop {
        if handle.shared.stop.load(Ordering::SeqCst) {
            break;
        }
        let chunk = match chunks.recv_timeout(Duration::from_millis(50)) {
            Ok(c) => c,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => break,
        };
        if chunk.rate == 0 {
            continue;
        }
        let r = resampler.get_or_insert_with(|| Resampler::new(chunk.rate, SAMPLE_RATE));
        if r.from_rate() != chunk.rate {
            *r = Resampler::new(chunk.rate, SAMPLE_RATE);
        }
        buf.clear();
        r.process(&chunk.samples, &mut buf);
        let mode = if handle.shared.mode.load(Ordering::SeqCst) == mode_code(Mode::PushToTalk) {
            Mode::PushToTalk
        } else {
            Mode::Continuous
        };
        seg.set_mode(mode);
        seg.set_pressed(handle.shared.pressed.load(Ordering::SeqCst));
        let out = seg.push(&buf, handle.gated());
        if let Some(frame) = seg.last_frame() {
            handle.shared.level.store(frame.level_db.to_bits(), Ordering::Relaxed);
        }
        handle.shared.position.store((seg.now() * f64::from(SAMPLE_RATE)) as u32, Ordering::Relaxed);
        emit(out, seg.now(), &jobs);
    }
    // The source ended (or the listener stops): what was said up to here
    // still counts.
    if let Some(r) = resampler.as_mut() {
        buf.clear();
        r.flush(&mut buf);
        let out = seg.push(&buf, handle.gated());
        emit(out, seg.now(), &jobs);
    }
    let out = seg.finish();
    emit(out, seg.now(), &jobs);
}

fn transcribe_thread(
    transcriber: Transcriber,
    jobs: Receiver<Job>,
    events: Sender<Event>,
    config: ListenerConfig,
) -> Transcriber {
    while let Ok(Job { segment, ended_at }) = jobs.recv() {
        let (start, end) = (segment.start, segment.end);
        let t = match transcriber.transcribe(&segment.samples, &config.transcribe) {
            Ok(t) => t,
            Err(e) => {
                let error = format!("transcribing {start:.2}-{end:.2} s: {e}");
                let _ = events.send(Event::Discarded { start, end, reason: Discard::Failed { error } });
                continue;
            }
        };
        let reason = config.judge(&t);
        let event = match reason {
            Some(reason) => Event::Discarded { start, end, reason },
            None => Event::Utterance(Utterance {
                confidence: t.confidence(),
                text: t.text,
                language: t.language,
                start,
                end,
                avg_logprob: t.avg_logprob,
                no_speech_prob: t.no_speech_prob,
                speech_secs: segment.speech_secs,
                transcribe_secs: t.encode_secs + t.decode_secs,
                cut: segment.cut,
                ended_at,
            }),
        };
        let _ = events.send(event);
    }
    let _ = events.send(Event::Finished);
    transcriber
}

#[cfg(test)]
mod tests {
    use super::*;

    fn handle() -> ListenerHandle {
        ListenerHandle {
            shared: Arc::new(Shared {
                muted: AtomicBool::new(false),
                speaking: AtomicBool::new(false),
                pressed: AtomicBool::new(false),
                mode: AtomicU8::new(0),
                stop: AtomicBool::new(false),
                level: AtomicU32::new(0),
                speaking_ended: Mutex::new(None),
                mute_until: Mutex::new(None),
                position: AtomicU32::new(0),
            }),
            echo_tail: Duration::from_millis(150),
        }
    }

    #[test]
    fn the_gate_follows_speaking_mute_and_push_to_talk() {
        let h = handle();
        assert!(!h.gated());
        h.set_speaking(true);
        assert!(h.gated());
        h.set_speaking(false);
        assert!(h.gated(), "the echo tail");
        std::thread::sleep(Duration::from_millis(200));
        assert!(!h.gated());
        h.mute_for(Duration::from_millis(50));
        assert!(h.gated());
        std::thread::sleep(Duration::from_millis(250));
        assert!(!h.gated());
        // A push-to-talk press opens the microphone over the character's
        // voice, but not over the user's mute.
        h.set_mode(Mode::PushToTalk);
        h.set_speaking(true);
        h.set_pressed(true);
        assert!(!h.gated());
        h.set_muted(true);
        assert!(h.gated());
    }
}

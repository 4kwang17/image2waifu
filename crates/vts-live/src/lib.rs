//! The live conversation runtime of vtuber-studio: what makes the
//! companion talk.
//!
//! ```text
//! user turn ──► ChatSession ──► LLM stream ──► ReplyParser ──► [smile] ─────────────► cues ──► expressions
//! (text, lang,   (vts-persona)   (own thread)   (vts-persona)  sentences ─► TTS worker      │
//!  ended at)                                                   (in order)  (vts-voice,      │
//!                                                                          streamed) ─► playout ──► audio output
//!                                                                                 └─► lip-sync ─► cues ──► mouth
//! ```
//!
//! - [`Conductor`]: the pure core. A user turn starts the LLM stream; its
//!   parser yields expression markers and speakable sentences; each
//!   sentence goes to the voice as soon as it is complete, so the first is
//!   heard while the LLM still writes the rest, and their audio is played
//!   strictly in order. A new turn or a stop cuts everything at once; the
//!   history keeps what was heard.
//! - [`Playout`]: the samples on their way out and the playback clock
//!   (which sample is heard now); [`DeviceOutput`] (cpal) and
//!   [`FileSink`] (a WAV file in real time, or nothing) take them.
//! - [`lipsync`]: loudness and the vowel (a linear-prediction envelope
//!   matched against vowel templates measured on the voice) per 10 ms
//!   frame, analysed as the voice hands its audio over and scheduled on
//!   the playback clock with the expression changes ([`Cues`]);
//!   [`PuppetDriver`] applies them to a `vts_engine::Puppet`.
//! - [`Live`]: the threads (the conductor, one LLM stream per turn, the
//!   TTS worker owning the model) around it, and [`TurnSender`], the
//!   input speech recognition plugs into.
//! - [`Ears`]: speech recognition (vts-stt) as the input: the
//!   microphone or a WAV file, push-to-talk or always listening; a start
//!   of speech pauses her, a turn heard is a user turn (and cuts her).
//! - [`Character`]: a character project's card, voice and model.
//!
//! The design is in `docs/design/live.md`.

mod backend;
pub mod calibrate;
mod character;
pub mod clock;
mod conductor;
pub mod cues;
mod device;
pub mod ears;
pub mod lipsync;
mod playout;
mod runtime;
mod sink;

pub use crate::backend::{Llm, Tts, TtsFactory, VoiceSettings, VoiceTts};
pub use crate::character::Character;
pub use crate::clock::{Clock, ManualClock, SystemClock};
pub use crate::conductor::{
    Conductor, ConductorOptions, Effect, Event, Latencies, Phase, Snapshot, SpeechJob, Turn, TurnId, TurnRecord,
    VoiceState, script_language, voice_language,
};
pub use crate::cues::{Cue, Cues, PuppetDriver, SharedCues};
pub use crate::device::DeviceOutput;
pub use crate::ears::{EarSettings, EarSnapshot, EarState, Ears, Heard, ListenMode, Listening};
pub use crate::lipsync::{Analyzer, LipSyncOptions, MouthFrame};
pub use crate::playout::{Cut, FADE_SAMPLES, Playout};
pub use crate::runtime::{Live, TurnSender};
pub use crate::sink::{FileSink, WavWriter};

/// What can go wrong outside the conversation itself.
#[derive(Debug, thiserror::Error)]
pub enum LiveError {
    #[error("{0}")]
    Project(String),
    #[error("the voice: {0}")]
    Voice(String),
    #[error("the audio output: {0}")]
    Audio(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

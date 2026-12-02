//! Speech recognition for vtuber-studio characters.
//!
//! Whisper (OpenAI, MIT; transformers' port, Apache-2.0, is the reference)
//! runs on our own candle code: a log-mel front end ([`mel`]), the encoder
//! and decoder ([`whisper`]) and transformers' decoding rules. Around it:
//!
//! - [`Transcriber`]: one utterance of 16 kHz audio in, its text out
//!   (Korean or Japanese, fixed or detected), with the model's confidence.
//! - [`audio`]: WAV files and resampling to 16 kHz.
//! - [`vad`]: an energy voice activity detector with an adaptive noise
//!   floor, and the turn segmenter that cuts a stream into utterances.
//! - [`listener`]: the live runtime's ear. It reads the microphone (or a
//!   file), finds turns, transcribes them and sends [`listener::Event`]s
//!   over a channel; continuous or push-to-talk, muted while the character
//!   speaks.
//!
//! The design is in `docs/design/stt.md`.

pub mod audio;
pub mod cer;
pub mod device;
pub mod hub;
pub mod listener;
pub mod mel;
#[cfg(feature = "mic")]
pub mod mic;
pub mod vad;
pub mod whisper;

mod transcriber;

use std::path::{Path, PathBuf};

pub use candle_core::{DType, Device};
pub use device::DeviceChoice;
pub use hub::ModelId;
pub use transcriber::{EncoderWindow, LoadOptions, TranscribeOptions, Transcriber, Transcript};
pub use whisper::{DecodeOptions, LanguageChoice};

/// The sample rate the recogniser hears.
pub const SAMPLE_RATE: u32 = 16_000;

/// The languages a character speaks, as Whisper names them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Language {
    Korean,
    Japanese,
    English,
}

impl Language {
    /// The ISO 639-1 code Whisper's language tokens use.
    pub fn code(self) -> &'static str {
        match self {
            Language::Korean => "ko",
            Language::Japanese => "ja",
            Language::English => "en",
        }
    }

    /// From a code or an English name.
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "ko" | "kor" | "korean" => Language::Korean,
            "ja" | "jpn" | "japanese" => Language::Japanese,
            "en" | "eng" | "english" => Language::English,
            _ => return None,
        })
    }
}

/// Errors from speech recognition.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A file could not be read or written.
    #[error("{}: {source}", path.display())]
    Io { path: PathBuf, source: std::io::Error },
    /// A model or data file is malformed.
    #[error("bad file: {0}")]
    Format(String),
    /// The model files are not where they were looked for.
    #[error("model not found: {0}")]
    ModelNotFound(String),
    /// The request asks for something this model or build cannot do.
    #[error("unsupported: {0}")]
    Unsupported(String),
    /// Audio of the wrong kind (too long, not a number, unreadable).
    #[error("audio: {0}")]
    Audio(String),
    /// The audio device failed.
    #[error("audio device: {0}")]
    Device(String),
    /// A tensor operation failed.
    #[error(transparent)]
    Candle(#[from] candle_core::Error),
}

impl Error {
    pub(crate) fn io(path: impl AsRef<Path>, source: std::io::Error) -> Self {
        Self::Io { path: path.as_ref().to_owned(), source }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn languages_parse() {
        for lang in [Language::Korean, Language::Japanese, Language::English] {
            assert_eq!(Language::parse(lang.code()), Some(lang));
        }
        assert_eq!(Language::parse("Japanese"), Some(Language::Japanese));
        assert_eq!(Language::parse("zh"), None);
    }
}

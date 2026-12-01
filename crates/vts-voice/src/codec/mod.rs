//! The Qwen3-TTS 12 Hz speech tokenizer: codec tokens to waveform and back.
//!
//! The talker writes 16 codes per frame at 12.5 frames per second; the
//! [`CodecDecoder`] turns them into 24 kHz audio, 1920 samples per frame.
//! It runs whole sequences the way the reference does
//! ([`CodecDecoder::decode`]) or a few frames at a time for low latency
//! ([`CodecDecoder::stream`]); because every layer is causal, streaming gives
//! the same samples as decoding in one pass.
//!
//! The [`CodecEncoder`] goes the other way, 24 kHz audio to codes: a
//! reference clip's codes are what in-context voice cloning feeds the talker.
//!
//! ```no_run
//! use vts_voice::codec::{CodecDecoder, Codes, Wav, SampleFormat, find_speech_tokenizer};
//! # fn main() -> Result<(), vts_voice::codec::Error> {
//! let dir = find_speech_tokenizer().expect("Qwen3-TTS 12 Hz weights in the HF cache");
//! let decoder = CodecDecoder::load(dir, &candle_core::Device::Cpu)?;
//! let codes = Codes::read_npy("codes.npy")?; // (frames, 16)
//! let wav = decoder.decode(&codes)?;
//! Wav::mono(decoder.sample_rate(), wav).write("out.wav", SampleFormat::Pcm16)?;
//! # Ok(()) }
//! ```
//!
//! The design is in `docs/design/voice.md` ("Codec").

mod codes;
mod config;
mod decoder;
mod encoder;
mod nn;
mod quantizer;
mod transformer;
pub mod wav;
mod weights;

use std::path::{Path, PathBuf};

pub use codes::Codes;
pub use config::{CodecConfig, DecoderConfig, EncoderConfig, MODEL_TYPE_12HZ};
pub use decoder::{
    CodecDecoder, DecodeOptions, DecoderState, Restart, STEP_FRAMES, Stream, find_speech_tokenizer,
    find_speech_tokenizer_in, speech_tokenizer_in,
};
pub use encoder::CodecEncoder;
pub use wav::{SampleFormat, Wav};
pub use weights::SafeTensorsFile;
pub(crate) use weights::tensor_bytes;

/// Errors from loading or running the codec.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A file could not be read or written.
    #[error("{}: {source}", path.display())]
    Io {
        /// The file.
        path: PathBuf,
        /// What went wrong.
        source: std::io::Error,
    },
    /// `config.json` is missing a piece or describes a model this port does not support.
    #[error("codec config: {0}")]
    Config(String),
    /// The checkpoint is malformed or lacks a tensor.
    #[error("codec weights: {0}")]
    Weights(String),
    /// Codes of the wrong shape or outside the codebooks.
    #[error("codec codes: {0}")]
    Codes(String),
    /// A WAV file could not be decoded.
    #[error("wav: {0}")]
    Wav(String),
    /// A tensor operation failed (shape mismatch, missing tensor, device error).
    #[error(transparent)]
    Candle(#[from] candle_core::Error),
}

impl Error {
    pub(crate) fn io(path: &Path, source: std::io::Error) -> Self {
        Self::Io { path: path.to_path_buf(), source }
    }
}

/// Codec results.
pub type Result<T> = std::result::Result<T, Error>;

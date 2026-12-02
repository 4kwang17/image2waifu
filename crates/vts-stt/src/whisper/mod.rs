//! Whisper on candle: configuration, weights, tokenizer, model and decoding.
//! [`crate::Transcriber`] puts them together.

pub mod config;
pub mod decode;
pub mod linear;
pub mod model;
pub mod tokenizer;
pub mod weights;

pub use config::{Config, GenerationConfig};
pub use decode::{DecodeOptions, Decoded, LanguageChoice};
pub use model::Whisper;
pub use tokenizer::Tokenizer;

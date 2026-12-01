//! Text to codec tokens: the Qwen3-TTS talker and its code predictor.
//!
//! - [`TextTokenizer`]: the Qwen2 BPE tokenizer (IDs identical to Python's).
//! - [`Talker`]: the 12 Hz talker (a Qwen3 decoder) and code predictor that
//!   write 16 codec tokens per frame, 12.5 frames per second, from a
//!   [`Request`]: text, language, and a voice description (VoiceDesign) or a
//!   speaker embedding (Base).
//! - [`SpeakerEncoder`]: the Base models' ECAPA-TDNN that turns a reference
//!   clip into that speaker embedding.
//! - [`hub`]: finding the checkpoints in the Hugging Face cache.
//!
//! The design is in `docs/design/voice.md` ("Talker").

pub mod config;
pub mod decoder;
pub mod hub;
pub mod linear;
pub mod mel;
pub mod model;
pub mod sampling;
pub mod speaker;
pub mod tokenizer;
pub mod weights;

pub use config::{GenerationConfig, ModelConfig, ModelKind};
pub use hub::Checkpoint;
pub use model::{Conditioning, GenerateOptions, Generation, LoadOptions, Prompt, Request, Talker};
pub use sampling::Sampling;
pub use speaker::SpeakerEncoder;
pub use tokenizer::TextTokenizer;

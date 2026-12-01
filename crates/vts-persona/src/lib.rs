//! The persona stage of vtuber-studio and the language core of its chat
//! runtime.
//!
//! - [`Card`]: the character card, one JSON file: name in Korean and
//!   Japanese, personality, appearance taken from the picture, speech style
//!   for each language, the voice description the voice stage designs a
//!   voice from, and expression hints. Validation names every broken rule.
//! - [`llm`]: a client for any OpenAI-compatible server (Ollama, LM Studio,
//!   llama.cpp, vLLM, OpenRouter, OpenAI, Gemini), sans-IO at its core.
//! - [`draft()`] and [`refine()`]: a vision model drafts the card from the
//!   picture; the user's feedback regenerates one field or section at a
//!   time.
//! - [`chat`]: the system prompt in Korean or Japanese, the history within
//!   a budget, and the parser that turns a streamed reply into expression
//!   events and sentence chunks for TTS.
//!
//! The design is in `docs/design/persona.md`. Without default features the
//! crate builds for `wasm32-unknown-unknown`; the `native` feature adds the
//! blocking HTTP transport and `image` the picture preparation.

pub mod card;
pub mod chat;
mod draft;
mod emotion;
#[cfg(feature = "image")]
mod image;
pub mod llm;
pub mod text;

pub use crate::card::{Card, CardError, Issue, Language, ValidationError};
pub use crate::draft::{
    Draft, DraftHints, DraftOptions, PersonaError, Refine, Refined, draft, draft_messages, refine, refine_messages,
    repair_messages, repair_targets,
};
pub use crate::emotion::Emotion;
#[cfg(feature = "image")]
pub use crate::image::{DEFAULT_MAX_SIDE, ImageError, prepare_image};

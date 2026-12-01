//! Speech for vtuber-studio characters.
//!
//! Qwen3-TTS (Apache-2.0, <https://github.com/QwenLM/Qwen3-TTS>) is the
//! reference: its released weights run on our own candle code. Two halves
//! meet at the codec tokens:
//!
//! - [`talker`]: text (and a voice description or a speaker embedding) to
//!   codec tokens, 16 codebooks at 12.5 frames per second.
//! - [`codec`]: codec tokens to a 24 kHz waveform.
//!
//! The design is in `docs/design/voice.md`.

pub mod codec;
pub mod talker;

//! A client for OpenAI-compatible chat completion servers: Ollama, LM
//! Studio, llama.cpp's server, vLLM, OpenRouter, OpenAI and Gemini's
//! OpenAI-compatible endpoint.
//!
//! Sans-IO at the core: [`chat_request`] builds the HTTP request,
//! [`parse_chat_response`], [`StreamDecoder`] and [`classify_error`] read
//! what comes back, [`extract_json_object`] finds JSON in free text. They
//! are pure and build for `wasm32-unknown-unknown`, so the web app can send
//! the requests with fetch. [`Client`] puts them together over a blocking
//! [`Transport`]; the `native` feature provides [`UreqTransport`].
//!
//! The API key travels only in the `Authorization` header; this module
//! never logs it or writes it anywhere, and masks it in error messages.

mod client;
mod error;
mod extract;
#[cfg(feature = "native")]
mod native;
mod retry;
mod sse;
mod types;
mod wire;

pub use self::client::{ChatStream, Client, HttpResponse, Structured, StructuredMode, Transport, TransportError};
pub use self::error::LlmError;
pub use self::extract::{extract_json_object, strip_think};
#[cfg(feature = "native")]
pub use self::native::{Timeouts, UreqTransport};
pub use self::retry::RetryPolicy;
pub use self::sse::{SseEvent, SseParser, StreamDecoder};
pub use self::types::{
    ApiKey, ChatRequest, ChatResponse, Endpoint, ImageInput, JsonSchema, Message, Part, Provider, ResponseFormat, Role,
    Usage,
};
pub use self::wire::{
    ErrorContext, HttpRequest, Method, StreamEvent, chat_request, classify_error, header, models_request,
    parse_chat_response, parse_models, parse_stream_data, retry_after,
};

#[cfg(test)]
pub(crate) use self::client::tests::Scripted;

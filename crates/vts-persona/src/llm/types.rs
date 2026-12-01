//! What a chat completion request is made of: the endpoint, messages with
//! text and images, and the response format.

use std::fmt;

use base64::Engine as _;

/// An API key. It is only ever written into the `Authorization` header of a
/// request: `Debug` prints `ApiKey(***)`, there is no `Display` or
/// `Serialize`, and error messages that echo it have it replaced by `***`.
#[derive(Clone, PartialEq, Eq)]
pub struct ApiKey(String);

impl ApiKey {
    pub fn new(key: impl Into<String>) -> Self {
        Self(key.into())
    }

    /// Reads the key from the environment variable `name` (the setting
    /// stores the variable's name, never the key). Empty counts as unset.
    pub fn from_env(name: &str) -> Option<Self> {
        std::env::var(name).ok().map(|k| k.trim().to_owned()).filter(|k| !k.is_empty()).map(Self)
    }

    /// The key itself, for a transport that builds its own requests.
    pub fn expose(&self) -> &str {
        &self.0
    }

    /// `text` with every occurrence of the key replaced by `***`.
    pub(crate) fn redact(&self, text: &str) -> String {
        if self.0.len() < 4 { text.to_owned() } else { text.replace(&self.0, "***") }
    }
}

impl fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ApiKey(***)")
    }
}

/// An OpenAI-compatible server and the model to use there.
#[derive(Debug, Clone)]
pub struct Endpoint {
    /// The API root, usually ending in `/v1`, e.g.
    /// `http://localhost:11434/v1`. A URL that already ends in
    /// `/chat/completions` is used as it is.
    pub base_url: String,
    pub model: String,
    pub api_key: Option<ApiKey>,
}

impl Endpoint {
    pub fn new(base_url: impl Into<String>, model: impl Into<String>) -> Self {
        Self { base_url: base_url.into(), model: model.into(), api_key: None }
    }

    pub fn with_api_key(mut self, key: Option<ApiKey>) -> Self {
        self.api_key = key;
        self
    }

    /// `{base}/chat/completions`.
    pub fn chat_url(&self) -> String {
        let base = self.base_url.trim().trim_end_matches('/');
        if base.ends_with("/chat/completions") { base.to_owned() } else { format!("{base}/chat/completions") }
    }

    /// `{base}/models`.
    pub fn models_url(&self) -> String {
        let base = self.base_url.trim().trim_end_matches('/');
        let base = base.strip_suffix("/chat/completions").unwrap_or(base);
        format!("{base}/models")
    }

    /// OpenAI's own API wants `max_completion_tokens` (newer models reject
    /// `max_tokens`); every other server reads `max_tokens`.
    pub(crate) fn default_token_field(&self) -> TokenField {
        if self.base_url.contains("api.openai.com") { TokenField::MaxCompletionTokens } else { TokenField::MaxTokens }
    }
}

/// Well-known OpenAI-compatible servers: where they listen by default and
/// which environment variable conventionally holds their key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Provider {
    Ollama,
    LmStudio,
    LlamaCpp,
    Vllm,
    OpenRouter,
    OpenAi,
    Gemini,
}

impl Provider {
    pub const ALL: [Provider; 7] = [
        Provider::Ollama,
        Provider::LmStudio,
        Provider::LlamaCpp,
        Provider::Vllm,
        Provider::OpenRouter,
        Provider::OpenAi,
        Provider::Gemini,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Provider::Ollama => "ollama",
            Provider::LmStudio => "lmstudio",
            Provider::LlamaCpp => "llamacpp",
            Provider::Vllm => "vllm",
            Provider::OpenRouter => "openrouter",
            Provider::OpenAi => "openai",
            Provider::Gemini => "gemini",
        }
    }

    pub fn from_id(id: &str) -> Option<Provider> {
        Provider::ALL.into_iter().find(|p| p.id() == id.trim().to_lowercase())
    }

    pub fn default_base_url(self) -> &'static str {
        match self {
            Provider::Ollama => "http://localhost:11434/v1",
            Provider::LmStudio => "http://localhost:1234/v1",
            Provider::LlamaCpp => "http://localhost:8080/v1",
            Provider::Vllm => "http://localhost:8000/v1",
            Provider::OpenRouter => "https://openrouter.ai/api/v1",
            Provider::OpenAi => "https://api.openai.com/v1",
            Provider::Gemini => "https://generativelanguage.googleapis.com/v1beta/openai",
        }
    }

    /// The environment variable that conventionally holds the key; `None`
    /// for local servers, which need none.
    pub fn api_key_env(self) -> Option<&'static str> {
        match self {
            Provider::OpenRouter => Some("OPENROUTER_API_KEY"),
            Provider::OpenAi => Some("OPENAI_API_KEY"),
            Provider::Gemini => Some("GEMINI_API_KEY"),
            _ => None,
        }
    }
}

/// Which field carries the reply length limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TokenField {
    MaxTokens,
    MaxCompletionTokens,
}

/// Who wrote a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
}

impl Role {
    pub fn as_str(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        }
    }
}

/// An image for a vision model, carried as a base64 data URL.
#[derive(Clone, PartialEq, Eq)]
pub struct ImageInput {
    data_url: String,
}

impl ImageInput {
    /// Wraps encoded image bytes; the type is read from the bytes (PNG,
    /// JPEG, WebP or GIF). `None` for anything else.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let mime = sniff_image(bytes)?;
        let data = base64::engine::general_purpose::STANDARD.encode(bytes);
        Some(Self { data_url: format!("data:{mime};base64,{data}") })
    }

    /// A ready `data:image/...;base64,...` URL (or an `https://` URL, which
    /// most servers also accept).
    pub fn from_url(url: impl Into<String>) -> Self {
        Self { data_url: url.into() }
    }

    pub fn url(&self) -> &str {
        &self.data_url
    }
}

impl fmt::Debug for ImageInput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let head: String = self.data_url.chars().take(32).collect();
        write!(f, "ImageInput({head}... {} bytes)", self.data_url.len())
    }
}

fn sniff_image(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("image/jpeg")
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Some("image/gif")
    } else {
        None
    }
}

/// A piece of a message.
#[derive(Debug, Clone, PartialEq)]
pub enum Part {
    Text(String),
    Image(ImageInput),
}

/// One message of the conversation.
#[derive(Debug, Clone, PartialEq)]
pub struct Message {
    pub role: Role,
    pub parts: Vec<Part>,
}

impl Message {
    pub fn system(text: impl Into<String>) -> Self {
        Self { role: Role::System, parts: vec![Part::Text(text.into())] }
    }

    pub fn user(text: impl Into<String>) -> Self {
        Self { role: Role::User, parts: vec![Part::Text(text.into())] }
    }

    pub fn assistant(text: impl Into<String>) -> Self {
        Self { role: Role::Assistant, parts: vec![Part::Text(text.into())] }
    }

    /// A user message with an image before the text (vision models read
    /// the picture first).
    pub fn user_with_image(image: ImageInput, text: impl Into<String>) -> Self {
        Self { role: Role::User, parts: vec![Part::Image(image), Part::Text(text.into())] }
    }

    pub fn has_image(&self) -> bool {
        self.parts.iter().any(|p| matches!(p, Part::Image(_)))
    }

    /// The text parts joined.
    pub fn text(&self) -> String {
        let mut out = String::new();
        for part in &self.parts {
            if let Part::Text(t) = part {
                out.push_str(t);
            }
        }
        out
    }
}

/// A JSON Schema for structured output. The schema is kept as JSON text so
/// its property order, which constrained decoders follow when they
/// generate, reaches the server unchanged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonSchema {
    /// A short identifier (`[a-zA-Z0-9_-]`, at most 64 characters).
    pub name: String,
    /// The schema as JSON text.
    pub schema: String,
    /// Ask for strict adherence (OpenAI's `strict`); the schema must then
    /// list every property as required and forbid additional ones.
    pub strict: bool,
}

impl JsonSchema {
    pub fn new(name: impl Into<String>, schema: impl Into<String>) -> Self {
        Self { name: name.into(), schema: schema.into(), strict: true }
    }

    pub fn from_value(name: impl Into<String>, schema: &serde_json::Value) -> Self {
        Self::new(name, schema.to_string())
    }
}

/// How the reply must be formatted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResponseFormat {
    /// `{"type": "json_schema", ...}`: constrained to the schema.
    JsonSchema(JsonSchema),
    /// `{"type": "json_object"}`: any JSON object.
    JsonObject,
}

/// A chat completion request. Whether it streams is chosen by the call
/// ([`crate::llm::Client::chat`] or [`crate::llm::Client::chat_stream`]).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChatRequest {
    pub messages: Vec<Message>,
    pub temperature: Option<f32>,
    /// The reply length limit, in tokens.
    pub max_tokens: Option<u32>,
    pub response_format: Option<ResponseFormat>,
}

impl ChatRequest {
    pub fn new(messages: Vec<Message>) -> Self {
        Self { messages, ..Self::default() }
    }

    pub fn temperature(mut self, t: f32) -> Self {
        self.temperature = Some(t);
        self
    }

    pub fn max_tokens(mut self, n: u32) -> Self {
        self.max_tokens = Some(n);
        self
    }

    pub fn has_image(&self) -> bool {
        self.messages.iter().any(Message::has_image)
    }
}

/// Token counts the server reports.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
}

/// A finished (non-streamed) reply.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChatResponse {
    pub content: String,
    /// Reasoning text some servers return beside the answer
    /// (`reasoning_content`), if any.
    pub reasoning: Option<String>,
    /// `stop`, `length`, ...
    pub finish_reason: Option<String>,
    pub model: Option<String>,
    pub usage: Option<Usage>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urls() {
        let e = Endpoint::new("http://localhost:11434/v1/", "m");
        assert_eq!(e.chat_url(), "http://localhost:11434/v1/chat/completions");
        assert_eq!(e.models_url(), "http://localhost:11434/v1/models");
        let e = Endpoint::new("https://x.test/api/v1/chat/completions", "m");
        assert_eq!(e.chat_url(), "https://x.test/api/v1/chat/completions");
        assert_eq!(e.models_url(), "https://x.test/api/v1/models");
        let gemini = Endpoint::new(Provider::Gemini.default_base_url(), "gemini-2.5-flash");
        assert_eq!(gemini.chat_url(), "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions");
        assert_eq!(
            Endpoint::new(Provider::OpenAi.default_base_url(), "m").default_token_field(),
            TokenField::MaxCompletionTokens
        );
        assert_eq!(e.default_token_field(), TokenField::MaxTokens);
    }

    #[test]
    fn providers() {
        for p in Provider::ALL {
            assert_eq!(Provider::from_id(p.id()), Some(p));
        }
        assert_eq!(Provider::from_id("LMStudio"), Some(Provider::LmStudio));
        assert_eq!(Provider::Ollama.api_key_env(), None);
    }

    #[test]
    fn api_key_never_prints() {
        let key = ApiKey::new("sk-secret-123");
        assert_eq!(format!("{key:?}"), "ApiKey(***)");
        let e = Endpoint::new("u", "m").with_api_key(Some(key.clone()));
        assert!(!format!("{e:?}").contains("secret"));
        assert_eq!(key.redact("bad key sk-secret-123!"), "bad key ***!");
    }

    #[test]
    fn images_become_data_urls() {
        let png = b"\x89PNG\r\n\x1a\nrest";
        let img = ImageInput::from_bytes(png).unwrap();
        assert!(img.url().starts_with("data:image/png;base64,iVBORw0KGg"));
        assert!(ImageInput::from_bytes(&[0xFF, 0xD8, 0xFF, 0xE0]).unwrap().url().starts_with("data:image/jpeg;"));
        assert!(ImageInput::from_bytes(b"RIFF\0\0\0\0WEBPVP8 ").unwrap().url().starts_with("data:image/webp;"));
        assert!(ImageInput::from_bytes(b"hello").is_none());
        assert!(format!("{img:?}").starts_with("ImageInput(data:image/png;base64,"));
    }
}

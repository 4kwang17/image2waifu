//! The OpenAI chat completions wire format, without IO: request building,
//! response parsing and error classification. Every function here is pure.

use std::fmt;
use std::time::Duration;

use serde::Serialize;
use serde_json::Value;
use serde_json::value::RawValue;

use super::error::LlmError;
use super::types::{ApiKey, ChatRequest, ChatResponse, Endpoint, Part, ResponseFormat, TokenField, Usage};

/// An HTTP method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    Get,
    Post,
}

/// A request for a transport to send. `Debug` hides the `Authorization`
/// header and abbreviates the body (it may hold a megabyte of image).
#[derive(Clone, PartialEq, Eq)]
pub struct HttpRequest {
    pub method: Method,
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    /// The response is an event stream: a transport should time out on
    /// silence between reads rather than on the whole body.
    pub stream: bool,
}

impl fmt::Debug for HttpRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let headers: Vec<(&str, &str)> = self
            .headers
            .iter()
            .map(|(k, v)| (k.as_str(), if k.eq_ignore_ascii_case("authorization") { "***" } else { v.as_str() }))
            .collect();
        f.debug_struct("HttpRequest")
            .field("method", &self.method)
            .field("url", &self.url)
            .field("headers", &headers)
            .field("body_len", &self.body.len())
            .field("stream", &self.stream)
            .finish()
    }
}

impl HttpRequest {
    /// The value of header `name` (any case).
    pub fn header(&self, name: &str) -> Option<&str> {
        header(&self.headers, name)
    }
}

/// The first header called `name`, ignoring case.
pub fn header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
}

/// Request options the client learns from server errors.
#[derive(Debug, Clone, Copy)]
pub(crate) struct WireOptions {
    pub token_field: TokenField,
    pub send_temperature: bool,
}

impl WireOptions {
    pub(crate) fn for_endpoint(endpoint: &Endpoint) -> Self {
        Self { token_field: endpoint.default_token_field(), send_temperature: true }
    }
}

#[derive(Serialize)]
struct WireRequest<'a> {
    model: &'a str,
    messages: Vec<WireMessage<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_completion_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<WireFormat<'a>>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    stream: bool,
}

#[derive(Serialize)]
struct WireMessage<'a> {
    role: &'static str,
    content: WireContent<'a>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum WireContent<'a> {
    Text(&'a str),
    Parts(Vec<WirePart<'a>>),
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WirePart<'a> {
    Text { text: &'a str },
    ImageUrl { image_url: WireUrl<'a> },
}

#[derive(Serialize)]
struct WireUrl<'a> {
    url: &'a str,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WireFormat<'a> {
    JsonSchema { json_schema: WireSchema<'a> },
    JsonObject,
}

#[derive(Serialize)]
struct WireSchema<'a> {
    name: &'a str,
    strict: bool,
    schema: Box<RawValue>,
}

/// The HTTP request for a chat completion; `stream` asks for server-sent
/// events.
pub fn chat_request(endpoint: &Endpoint, request: &ChatRequest, stream: bool) -> Result<HttpRequest, LlmError> {
    chat_request_with(endpoint, request, stream, WireOptions::for_endpoint(endpoint))
}

pub(crate) fn chat_request_with(
    endpoint: &Endpoint,
    request: &ChatRequest,
    stream: bool,
    options: WireOptions,
) -> Result<HttpRequest, LlmError> {
    let messages = request
        .messages
        .iter()
        .map(|m| {
            let content = match m.parts.as_slice() {
                [Part::Text(text)] => WireContent::Text(text),
                parts => WireContent::Parts(
                    parts
                        .iter()
                        .map(|p| match p {
                            Part::Text(text) => WirePart::Text { text },
                            Part::Image(image) => WirePart::ImageUrl { image_url: WireUrl { url: image.url() } },
                        })
                        .collect(),
                ),
            };
            WireMessage { role: m.role.as_str(), content }
        })
        .collect();
    let response_format = match &request.response_format {
        None => None,
        Some(ResponseFormat::JsonObject) => Some(WireFormat::JsonObject),
        Some(ResponseFormat::JsonSchema(s)) => Some(WireFormat::JsonSchema {
            json_schema: WireSchema {
                name: &s.name,
                strict: s.strict,
                schema: RawValue::from_string(s.schema.clone())
                    .map_err(|e| LlmError::InvalidRequest(format!("the JSON schema is not valid JSON: {e}")))?,
            },
        }),
    };
    let (max_tokens, max_completion_tokens) = match options.token_field {
        TokenField::MaxTokens => (request.max_tokens, None),
        TokenField::MaxCompletionTokens => (None, request.max_tokens),
    };
    let wire = WireRequest {
        model: &endpoint.model,
        messages,
        temperature: if options.send_temperature { request.temperature } else { None },
        max_tokens,
        max_completion_tokens,
        response_format,
        stream,
    };
    let body = serde_json::to_vec(&wire).map_err(|e| LlmError::InvalidRequest(e.to_string()))?;
    let mut headers = vec![
        ("Content-Type".to_owned(), "application/json".to_owned()),
        ("Accept".to_owned(), if stream { "text/event-stream" } else { "application/json" }.to_owned()),
    ];
    if let Some(key) = &endpoint.api_key {
        headers.push(("Authorization".to_owned(), format!("Bearer {}", key.expose())));
    }
    Ok(HttpRequest { method: Method::Post, url: endpoint.chat_url(), headers, body, stream })
}

/// `GET {base}/models`, to list what the server offers.
pub fn models_request(endpoint: &Endpoint) -> HttpRequest {
    let mut headers = vec![("Accept".to_owned(), "application/json".to_owned())];
    if let Some(key) = &endpoint.api_key {
        headers.push(("Authorization".to_owned(), format!("Bearer {}", key.expose())));
    }
    HttpRequest { method: Method::Get, url: endpoint.models_url(), headers, body: Vec::new(), stream: false }
}

/// The model ids in a `/models` response (`{"data": [{"id": ...}]}`, or
/// Ollama's `{"models": [{"name": ...}]}`).
pub fn parse_models(body: &[u8]) -> Vec<String> {
    let Ok(value) = serde_json::from_slice::<Value>(body) else { return Vec::new() };
    let list = value.get("data").or_else(|| value.get("models")).and_then(Value::as_array);
    list.into_iter()
        .flatten()
        .filter_map(|m| m.get("id").or_else(|| m.get("name")).and_then(Value::as_str))
        .map(str::to_owned)
        .collect()
}

/// Message text: a string, or an array of `{"type": "text", "text": ...}`
/// parts (some servers answer that way).
fn content_text(value: Option<&Value>) -> Option<String> {
    match value? {
        Value::String(s) => Some(s.clone()),
        Value::Array(parts) => Some(
            parts
                .iter()
                .filter_map(|p| p.get("text").and_then(Value::as_str).or_else(|| p.as_str()))
                .collect::<String>(),
        ),
        _ => None,
    }
}

/// Parses a non-streamed chat completion.
pub fn parse_chat_response(body: &[u8]) -> Result<ChatResponse, LlmError> {
    parse_chat_response_keyed(body, None)
}

/// [`parse_chat_response`], with `key` masked in what the server's words
/// are quoted in an error.
pub(crate) fn parse_chat_response_keyed(body: &[u8], key: Option<&ApiKey>) -> Result<ChatResponse, LlmError> {
    let value: Value = serde_json::from_slice(body)
        .map_err(|e| LlmError::InvalidResponse(format!("not JSON ({e}): {}", snippet(body, key))))?;
    if let Some(error) = value.get("error").filter(|e| !e.is_null()) {
        return Err(LlmError::InvalidResponse(format!(
            "the server returned an error: {}",
            quote(&message_of(error), key, MESSAGE_CHARS)
        )));
    }
    let choice = value
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .ok_or_else(|| LlmError::InvalidResponse(format!("no choices in the response: {}", snippet(body, key))))?;
    let message = choice.get("message");
    let content = content_text(message.and_then(|m| m.get("content"))).unwrap_or_default();
    let refusal = message.and_then(|m| m.get("refusal")).and_then(Value::as_str).filter(|r| !r.is_empty());
    if let (true, Some(refusal)) = (content.is_empty(), refusal) {
        return Err(LlmError::Refusal(refusal.to_owned()));
    }
    let reasoning = message
        .and_then(|m| m.get("reasoning_content").or_else(|| m.get("reasoning")))
        .and_then(Value::as_str)
        .filter(|r| !r.is_empty())
        .map(str::to_owned);
    let usage = value.get("usage").map(|u| Usage {
        prompt_tokens: u.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0),
        completion_tokens: u.get("completion_tokens").and_then(Value::as_u64).unwrap_or(0),
    });
    Ok(ChatResponse {
        content,
        reasoning,
        finish_reason: choice.get("finish_reason").and_then(Value::as_str).map(str::to_owned),
        model: value.get("model").and_then(Value::as_str).map(str::to_owned),
        usage,
    })
}

/// One parsed `data:` event of a streamed completion.
#[derive(Debug, Clone, PartialEq)]
pub enum StreamEvent {
    /// Answer text.
    Delta(String),
    /// Reasoning text some servers stream beside the answer.
    Reasoning(String),
    /// The reply ended: `stop`, `length`, ...
    Finish(String),
    /// A piece of a refusal (OpenAI's `delta.refusal`). [`StreamDecoder`]
    /// gathers the pieces into one [`LlmError::Refusal`] at the end of a
    /// reply that has no answer text.
    ///
    /// [`StreamDecoder`]: super::StreamDecoder
    Refusal(String),
    /// `data: [DONE]`.
    Done,
}

/// Parses one SSE `data` payload of a streamed completion. An event may
/// carry several things (text and a finish reason), so this returns a list.
pub fn parse_stream_data(data: &str) -> Result<Vec<StreamEvent>, LlmError> {
    parse_stream_data_keyed(data, None)
}

/// [`parse_stream_data`], with `key` masked in quoted server messages.
pub(crate) fn parse_stream_data_keyed(data: &str, key: Option<&ApiKey>) -> Result<Vec<StreamEvent>, LlmError> {
    let data = data.trim();
    if data == "[DONE]" {
        return Ok(vec![StreamEvent::Done]);
    }
    let value: Value = serde_json::from_str(data)
        .map_err(|e| LlmError::InvalidResponse(format!("bad stream event ({e}): {}", snippet(data.as_bytes(), key))))?;
    if let Some(error) = value.get("error").filter(|e| !e.is_null()) {
        return Err(LlmError::Stream(quote(&message_of(error), key, MESSAGE_CHARS)));
    }
    let mut out = Vec::new();
    let Some(choice) = value.get("choices").and_then(Value::as_array).and_then(|c| c.first()) else {
        return Ok(out); // e.g. a final usage-only chunk
    };
    if let Some(delta) = choice.get("delta") {
        if let Some(r) = delta.get("reasoning_content").or_else(|| delta.get("reasoning")).and_then(Value::as_str)
            && !r.is_empty()
        {
            out.push(StreamEvent::Reasoning(r.to_owned()));
        }
        if let Some(text) = content_text(delta.get("content"))
            && !text.is_empty()
        {
            out.push(StreamEvent::Delta(text));
        }
        if let Some(refusal) = delta.get("refusal").and_then(Value::as_str)
            && !refusal.is_empty()
        {
            out.push(StreamEvent::Refusal(refusal.to_owned()));
        }
    }
    if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
        out.push(StreamEvent::Finish(reason.to_owned()));
    }
    Ok(out)
}

/// What the client knew when a request failed, to name the cause.
#[derive(Debug, Clone, Copy)]
pub struct ErrorContext<'a> {
    pub model: &'a str,
    pub url: &'a str,
    pub had_image: bool,
    pub had_response_format: bool,
    pub api_key: Option<&'a ApiKey>,
}

/// Names the cause of a failed request from its status and body. The
/// message is the server's own, with the API key masked.
pub fn classify_error(status: u16, body: &[u8], ctx: &ErrorContext<'_>) -> LlmError {
    let key = ctx.api_key;
    let (message, code) = match serde_json::from_slice::<Value>(body) {
        Ok(value) => {
            let error = match &value {
                Value::Array(items) => items.first().and_then(|i| i.get("error")).unwrap_or(&value),
                _ => value.get("error").unwrap_or(&value),
            };
            let code = error.get("code").and_then(|c| c.as_str().map(str::to_owned).or_else(|| Some(c.to_string())));
            (quote(&message_of(error), key, MESSAGE_CHARS), code.filter(|c| c != "null"))
        }
        Err(_) => (snippet(body, key), None),
    };
    let m = message.to_lowercase();
    let code = code.unwrap_or_default().to_lowercase();
    let has = |words: &[&str]| words.iter().any(|w| m.contains(w));
    // 429 and 502-504 are a busy or unreachable server whatever the words
    // say: they are retried, never read as a missing model or no vision.
    let transient = matches!(status, 429 | 502..=504);

    if status == 401 || status == 403 {
        return LlmError::Auth { status, message };
    }
    // llama.cpp without its mmproj answers 500, so any status but a
    // transient one counts; a 5xx must say outright that images are not
    // supported (a busy server "unable to process image" is retried).
    let no_vision = if status >= 500 {
        has(&["mmproj", "not supported", "does not support", "doesn't support", "not a multimodal", "not multimodal"])
    } else {
        has(&["support", "not ", "cannot", "can't", "unable", "invalid content", "only"])
    };
    if ctx.had_image && !transient && has(&["image", "vision", "multimodal", "multi-modal", "mmproj"]) && no_vision {
        return LlmError::NoVision { model: ctx.model.to_owned(), message };
    }
    // Before the model check: "json_schema is not supported for this model"
    // is about the format, not the model.
    if ctx.had_response_format && has(&["response_format", "json_schema", "json schema", "grammar", "schema"]) {
        return LlmError::ResponseFormatRejected { status, message };
    }
    let model_named = !ctx.model.is_empty() && m.contains(&ctx.model.to_lowercase());
    // Only a client error: a 503 "the model is not available right now" is
    // a busy server, retried.
    let client_error = (400..500).contains(&status) && status != 429;
    if client_error
        && (code.contains("model_not_found")
            || (m.contains("model")
                && has(&[
                    "not found",
                    "does not exist",
                    "doesn't exist",
                    "not exist",
                    "unknown model",
                    "invalid model",
                    "no such",
                    "not a valid model",
                    "is not available",
                    "try pulling",
                ]))
            || (status == 404 && model_named))
    {
        return LlmError::ModelNotFound { model: ctx.model.to_owned(), message, available: Vec::new() };
    }
    if status == 404 {
        return LlmError::EndpointNotFound { url: ctx.url.to_owned(), message };
    }
    if code.contains("context_length")
        || has(&["context length", "context_length", "maximum context", "context window", "too many tokens"])
    {
        return LlmError::ContextTooLong { message };
    }
    if status == 429 {
        return LlmError::RateLimited { attempts: 1, message };
    }
    if (500..600).contains(&status) {
        return LlmError::Server { status, attempts: 1, message };
    }
    LlmError::BadRequest { status, message }
}

/// Whether a rejected request names a parameter the model does not take,
/// and which: `temperature` or `max_tokens`.
pub(crate) fn unsupported_param(error: &LlmError) -> Option<&'static str> {
    let LlmError::BadRequest { message, .. } = error else { return None };
    let m = message.to_lowercase();
    let unsupported = ["unsupported", "not supported", "does not support", "is not allowed", "use 'max_completion"]
        .iter()
        .any(|w| m.contains(w));
    if !unsupported {
        return None;
    }
    if m.contains("max_tokens") {
        Some("max_tokens")
    } else if m.contains("temperature") {
        Some("temperature")
    } else {
        None
    }
}

/// How long the server asks the client to wait (`Retry-After` in seconds,
/// or `retry-after-ms`). A value that is not a finite number (`NaN`, an
/// HTTP date) is ignored.
pub fn retry_after(headers: &[(String, String)]) -> Option<Duration> {
    let number = |name: &str| header(headers, name)?.trim().parse::<f64>().ok().filter(|v| v.is_finite());
    let secs = match number("retry-after-ms") {
        Some(ms) => ms / 1000.0,
        None => number("retry-after")?,
    };
    Some(Duration::from_secs_f64(secs.clamp(0.0, 3600.0)))
}

/// How much of a server's message an error quotes.
const MESSAGE_CHARS: usize = 500;

/// The human-readable message in an error object or string, whole (a
/// caller masks the key, then cuts it with [`quote`]).
pub(crate) fn message_of(error: &Value) -> String {
    let mut message = match error {
        Value::String(s) => s.clone(),
        Value::Object(_) => error
            .get("message")
            .or_else(|| error.get("msg"))
            .or_else(|| error.get("detail"))
            .or_else(|| error.get("error"))
            .map(|m| match m {
                Value::String(s) => s.clone(),
                other => message_of(other),
            })
            .unwrap_or_else(|| error.to_string()),
        Value::Array(items) => items.iter().map(message_of).collect::<Vec<_>>().join("; "),
        other => other.to_string(),
    };
    // OpenRouter puts the upstream provider's own words in metadata.raw.
    if let Some(raw) = error.get("metadata").and_then(|m| m.get("raw")).and_then(Value::as_str) {
        message = format!("{message} ({raw})");
    }
    message
}

/// A server's words as an error quotes them: the key masked first, then
/// cut to `max` characters (cut first, a key across the cut would leak its
/// start).
pub(crate) fn quote(text: &str, key: Option<&ApiKey>, max: usize) -> String {
    match key {
        Some(key) => truncate(&key.redact(text), max),
        None => truncate(text, max),
    }
}

fn snippet(body: &[u8], key: Option<&ApiKey>) -> String {
    let text = String::from_utf8_lossy(body);
    let text = text.trim();
    if text.is_empty() { "(empty body)".to_owned() } else { quote(text, key, 300) }
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_owned()
    } else {
        let mut out: String = s.chars().take(max).collect();
        out.push('…');
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::types::{ImageInput, JsonSchema, Message};

    fn endpoint() -> Endpoint {
        Endpoint::new("http://localhost:11434/v1", "qwen2.5vl:7b").with_api_key(Some(ApiKey::new("sk-test-key")))
    }

    fn body(req: &HttpRequest) -> Value {
        serde_json::from_slice(&req.body).unwrap()
    }

    #[test]
    fn text_request() {
        let req =
            ChatRequest::new(vec![Message::system("be nice"), Message::user("hi")]).temperature(0.7).max_tokens(64);
        let http = chat_request(&endpoint(), &req, false).unwrap();
        assert_eq!(http.method, Method::Post);
        assert_eq!(http.url, "http://localhost:11434/v1/chat/completions");
        assert_eq!(http.header("authorization"), Some("Bearer sk-test-key"));
        assert_eq!(http.header("accept"), Some("application/json"));
        assert_eq!(
            body(&http),
            serde_json::json!({
                "model": "qwen2.5vl:7b",
                "messages": [{"role": "system", "content": "be nice"}, {"role": "user", "content": "hi"}],
                "temperature": 0.7,
                "max_tokens": 64
            })
        );
        let debug = format!("{http:?}");
        assert!(!debug.contains("sk-test-key") && debug.contains("***"), "{debug}");
    }

    #[test]
    fn image_and_schema_request() {
        let image = ImageInput::from_bytes(b"\x89PNG\r\n\x1a\n").unwrap();
        let schema =
            JsonSchema::new("card", r#"{"type":"object","properties":{"b":{"type":"string"},"a":{"type":"string"}}}"#);
        let mut req = ChatRequest::new(vec![Message::user_with_image(image.clone(), "describe")]);
        req.response_format = Some(ResponseFormat::JsonSchema(schema));
        let http = chat_request(&endpoint(), &req, true).unwrap();
        assert_eq!(http.header("accept"), Some("text/event-stream"));
        assert!(http.stream);
        let text = String::from_utf8(http.body.clone()).unwrap();
        // The schema keeps its property order on the wire.
        assert!(text.contains(r#""properties":{"b":{"type":"string"},"a":{"type":"string"}}"#), "{text}");
        let v = body(&http);
        assert_eq!(v["stream"], true);
        assert_eq!(
            v["messages"][0]["content"][0],
            serde_json::json!({"type": "image_url", "image_url": {"url": image.url()}})
        );
        assert_eq!(v["messages"][0]["content"][1], serde_json::json!({"type": "text", "text": "describe"}));
        assert_eq!(v["response_format"]["type"], "json_schema");
        assert_eq!(v["response_format"]["json_schema"]["name"], "card");
        assert_eq!(v["response_format"]["json_schema"]["strict"], true);

        req.response_format = Some(ResponseFormat::JsonObject);
        let v = body(&chat_request(&endpoint(), &req, false).unwrap());
        assert_eq!(v["response_format"], serde_json::json!({"type": "json_object"}));
        assert!(v.get("stream").is_none());

        req.response_format = Some(ResponseFormat::JsonSchema(JsonSchema::new("x", "{not json")));
        assert!(matches!(chat_request(&endpoint(), &req, false), Err(LlmError::InvalidRequest(_))));
    }

    #[test]
    fn openai_takes_max_completion_tokens() {
        let e = Endpoint::new("https://api.openai.com/v1", "gpt-4o-mini");
        let req = ChatRequest::new(vec![Message::user("hi")]).max_tokens(10).temperature(0.5);
        let v = body(&chat_request(&e, &req, false).unwrap());
        assert_eq!(v["max_completion_tokens"], 10);
        assert!(v.get("max_tokens").is_none());
        assert!(chat_request(&e, &req, false).unwrap().header("authorization").is_none());
        let options = WireOptions { token_field: TokenField::MaxTokens, send_temperature: false };
        let v = body(&chat_request_with(&e, &req, false, options).unwrap());
        assert_eq!(v["max_tokens"], 10);
        assert!(v.get("temperature").is_none());
    }

    #[test]
    fn models() {
        let http = models_request(&endpoint());
        assert_eq!((http.method, http.url.as_str()), (Method::Get, "http://localhost:11434/v1/models"));
        assert_eq!(parse_models(br#"{"object":"list","data":[{"id":"a"},{"id":"b"}]}"#), ["a", "b"]);
        assert_eq!(parse_models(br#"{"models":[{"name":"llava:7b"}]}"#), ["llava:7b"]);
        assert!(parse_models(b"nope").is_empty());
    }

    #[test]
    fn responses() {
        let r = parse_chat_response(
            br#"{"model":"m","choices":[{"message":{"role":"assistant","content":"hello","reasoning_content":"hmm"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":2}}"#,
        )
        .unwrap();
        assert_eq!(r.content, "hello");
        assert_eq!(r.reasoning.as_deref(), Some("hmm"));
        assert_eq!(r.finish_reason.as_deref(), Some("stop"));
        assert_eq!(r.usage, Some(Usage { prompt_tokens: 5, completion_tokens: 2 }));

        let parts = parse_chat_response(
            br#"{"choices":[{"message":{"content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}}]}"#,
        );
        assert_eq!(parts.unwrap().content, "ab");
        let refusal = parse_chat_response(br#"{"choices":[{"message":{"content":null,"refusal":"no"}}]}"#);
        assert!(matches!(refusal, Err(LlmError::Refusal(r)) if r == "no"));
        assert!(matches!(parse_chat_response(b"<html>"), Err(LlmError::InvalidResponse(_))));
        assert!(matches!(parse_chat_response(br#"{"choices":[]}"#), Err(LlmError::InvalidResponse(_))));
    }

    #[test]
    fn stream_events() {
        assert_eq!(parse_stream_data("[DONE]").unwrap(), [StreamEvent::Done]);
        assert_eq!(
            parse_stream_data(r#"{"choices":[{"delta":{"content":"안녕"},"finish_reason":null}]}"#).unwrap(),
            [StreamEvent::Delta("안녕".into())]
        );
        assert_eq!(
            parse_stream_data(
                r#"{"choices":[{"delta":{"reasoning_content":"r","content":""},"finish_reason":"stop"}]}"#
            )
            .unwrap(),
            [StreamEvent::Reasoning("r".into()), StreamEvent::Finish("stop".into())]
        );
        assert_eq!(parse_stream_data(r#"{"choices":[],"usage":{}}"#).unwrap(), []);
        let err = parse_stream_data(r#"{"error":{"message":"overloaded"}}"#).unwrap_err();
        assert!(matches!(err, LlmError::Stream(m) if m == "overloaded"));
    }

    fn classify(status: u16, body: &str, image: bool) -> LlmError {
        let key = ApiKey::new("sk-test-key");
        let ctx = ErrorContext {
            model: "qwen2.5vl:7b",
            url: "http://h/v1/chat/completions",
            had_image: image,
            had_response_format: true,
            api_key: Some(&key),
        };
        classify_error(status, body.as_bytes(), &ctx)
    }

    #[test]
    fn errors_are_named() {
        let auth = classify(401, r#"{"error":{"message":"Incorrect API key provided: sk-test-key"}}"#, false);
        assert!(
            matches!(&auth, LlmError::Auth { status: 401, message } if message == "Incorrect API key provided: ***")
        );
        assert!(!auth.to_string().contains("sk-test-key"));

        // Ollama, OpenAI, OpenRouter and Gemini spellings of an unknown model.
        for (status, body) in [
            (404, r#"{"error":"model \"qwen2.5vl:7b\" not found, try pulling it first"}"#),
            (404, r#"{"error":{"message":"The model `x` does not exist","code":"model_not_found"}}"#),
            (400, r#"{"error":{"message":"foo/bar is not a valid model ID","code":400}}"#),
            (
                404,
                r#"[{"error":{"code":404,"message":"models/x is not found for API version v1beta","status":"NOT_FOUND"}}]"#,
            ),
        ] {
            assert!(matches!(classify(status, body, false), LlmError::ModelNotFound { .. }), "{body}");
        }
        assert!(matches!(classify(404, "404 page not found", false), LlmError::EndpointNotFound { .. }));

        // llama.cpp, vLLM, OpenAI and LM Studio without vision.
        for (status, body) in [
            (
                500,
                r#"{"error":{"code":500,"message":"image input is not supported - hint: if this is unexpected, you may need to provide the mmproj","type":"server_error"}}"#,
            ),
            (400, r#"{"object":"error","message":"qwen2.5:7b is not a multimodal model"}"#),
            (400, r#"{"error":{"message":"Invalid content type. image_url is only supported by certain models."}}"#),
            (400, r#"{"error":"Model does not support images. Please use a model that does."}"#),
        ] {
            assert!(matches!(classify(status, body, true), LlmError::NoVision { .. }), "{body}");
            assert!(!matches!(classify(status, body, false), LlmError::NoVision { .. }), "{body}");
        }

        let ctx = classify(400, r#"{"error":{"message":"This model's maximum context length is 8192 tokens"}}"#, false);
        assert!(matches!(ctx, LlmError::ContextTooLong { .. }));
        assert!(matches!(classify(429, r#"{"error":{"message":"slow down"}}"#, false), LlmError::RateLimited { .. }));
        assert!(matches!(classify(503, "upstream down", false), LlmError::Server { status: 503, .. }));
        assert!(matches!(
            classify(
                400,
                r#"{"error":{"message":"'response_format.type' : value is not one of the allowed values ['text','json_object']"}}"#,
                false
            ),
            LlmError::ResponseFormatRejected { status: 400, .. }
        ));
        assert!(
            matches!(classify(422, r#"{"detail":[{"msg":"field required"}]}"#, false), LlmError::BadRequest { status: 422, message } if message == "field required")
        );
    }

    #[test]
    fn busy_servers_are_retried_whatever_they_say() {
        // A missing model or no vision only from a client error: these are retried.
        let busy = classify(503, r#"{"error":{"message":"The model is not available right now"}}"#, true);
        assert!(matches!(busy, LlmError::Server { status: 503, .. }), "{busy:?}");
        let slow = classify(429, r#"{"error":{"message":"cannot process vision request right now"}}"#, true);
        assert!(matches!(slow, LlmError::RateLimited { .. }), "{slow:?}");
        let flaky = classify(500, r#"{"error":{"message":"unable to process image"}}"#, true);
        assert!(matches!(flaky, LlmError::Server { status: 500, .. }), "{flaky:?}");
        let gateway = classify(502, r#"{"error":{"message":"image input is not supported"}}"#, true);
        assert!(matches!(gateway, LlmError::Server { status: 502, .. }), "{gateway:?}");
    }

    #[test]
    fn the_key_is_masked_before_a_message_is_cut() {
        let long = format!(r#"{{"error":{{"message":"{} sk-test-key"}}}}"#, "x".repeat(495));
        let e = classify(400, &long, false);
        assert!(!e.to_string().contains("sk-te"), "{e}");
        let raw = format!("{} sk-test-key", "y".repeat(295));
        let e = classify(400, &raw, false);
        assert!(!e.to_string().contains("sk-te"), "{e}");
    }

    #[test]
    fn streamed_refusals_are_read() {
        assert_eq!(
            parse_stream_data(r#"{"choices":[{"delta":{"content":null,"refusal":"I can't"}}]}"#).unwrap(),
            [StreamEvent::Refusal("I can't".into())]
        );
    }

    #[test]
    fn unsupported_params() {
        let e = LlmError::BadRequest {
            status: 400,
            message: "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead.".into(),
        };
        assert_eq!(unsupported_param(&e), Some("max_tokens"));
        let e = LlmError::BadRequest {
            status: 400,
            message: "Unsupported value: 'temperature' does not support 0.7 with this model.".into(),
        };
        assert_eq!(unsupported_param(&e), Some("temperature"));
        assert_eq!(unsupported_param(&LlmError::BadRequest { status: 400, message: "bad".into() }), None);
    }

    #[test]
    fn retry_after_headers() {
        let h = |k: &str, v: &str| vec![(k.to_owned(), v.to_owned())];
        assert_eq!(retry_after(&h("Retry-After", "2")), Some(Duration::from_secs(2)));
        assert_eq!(retry_after(&h("retry-after-ms", "250")), Some(Duration::from_millis(250)));
        assert_eq!(retry_after(&h("Retry-After", "Wed, 21 Oct 2015 07:28:00 GMT")), None);
        // Not finite: ignored rather than a panic in Duration::from_secs_f64.
        for (name, value) in [("Retry-After", "NaN"), ("retry-after-ms", "nan"), ("Retry-After", "inf")] {
            assert_eq!(retry_after(&h(name, value)), None, "{name}: {value}");
        }
        assert_eq!(retry_after(&h("Retry-After", "1e9")), Some(Duration::from_secs(3600)));
        assert_eq!(retry_after(&[]), None);
    }
}

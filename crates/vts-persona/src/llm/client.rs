//! A blocking client over any [`Transport`]: retries, streaming, and
//! structured output with fallbacks. The pure parts it uses are in
//! [`super::wire`], [`super::sse`] and [`super::extract`]; a host with its
//! own async IO (the web app's fetch) can use those directly.

use std::collections::VecDeque;
use std::io::Read;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Duration;

use serde_json::Value;

use super::error::LlmError;
use super::extract::{extract_json_object, strip_think};
use super::retry::RetryPolicy;
use super::sse::StreamDecoder;
use super::types::{ChatRequest, ChatResponse, Endpoint, JsonSchema, Message, ResponseFormat, TokenField};
use super::wire::{
    self, ErrorContext, HttpRequest, StreamEvent, WireOptions, classify_error, header, parse_chat_response, retry_after,
};

/// A response as a transport hands it over: status, headers and a body to
/// read (all at once, or incrementally for a stream).
pub struct HttpResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Box<dyn Read + Send>,
}

/// Why a transport could not complete an exchange.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TransportError {
    #[error("timed out: {0}")]
    Timeout(String),
    #[error("cannot connect: {0}")]
    Connect(String),
    #[error("{0}")]
    Other(String),
}

/// Sends HTTP requests. The crate's `native` feature provides
/// [`super::UreqTransport`]; tests and other hosts bring their own.
pub trait Transport {
    fn send(&self, request: &HttpRequest) -> Result<HttpResponse, TransportError>;

    /// Waits before a retry. A host that cannot block (wasm) overrides it.
    fn sleep(&self, duration: Duration) {
        std::thread::sleep(duration);
    }
}

/// How a structured call asked for JSON.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StructuredMode {
    /// `response_format: json_schema`, constrained to the schema.
    JsonSchema,
    /// `response_format: json_object`, with the schema in the prompt.
    JsonObject,
    /// No response format: the schema in the prompt, JSON found in the text.
    Prompt,
}

impl StructuredMode {
    const ORDER: [StructuredMode; 3] = [StructuredMode::JsonSchema, StructuredMode::JsonObject, StructuredMode::Prompt];

    fn index(self) -> u8 {
        match self {
            StructuredMode::JsonSchema => 0,
            StructuredMode::JsonObject => 1,
            StructuredMode::Prompt => 2,
        }
    }
}

/// A structured reply: the JSON object, how it was obtained, and the raw
/// text.
#[derive(Debug, Clone, PartialEq)]
pub struct Structured {
    pub value: Value,
    pub mode: StructuredMode,
    pub text: String,
}

/// A chat completion client for one [`Endpoint`].
///
/// It remembers what the server turned down (a response format, `max_tokens`
/// or `temperature`) so later calls skip it; that state is atomic, so a
/// client can be shared between threads when its transport can.
pub struct Client<T: Transport> {
    endpoint: Endpoint,
    transport: T,
    retry: RetryPolicy,
    /// The first [`StructuredMode`] worth trying (its index).
    structured_from: AtomicU8,
    /// Bit 0: send `max_completion_tokens`; bit 1: drop `temperature`.
    learned: AtomicU8,
}

const LEARNED_COMPLETION_TOKENS: u8 = 1;
const LEARNED_NO_TEMPERATURE: u8 = 2;

impl<T: Transport> Client<T> {
    pub fn with_transport(endpoint: Endpoint, transport: T) -> Self {
        let learned = match endpoint.default_token_field() {
            TokenField::MaxCompletionTokens => LEARNED_COMPLETION_TOKENS,
            TokenField::MaxTokens => 0,
        };
        Self {
            endpoint,
            transport,
            retry: RetryPolicy::default(),
            structured_from: AtomicU8::new(0),
            learned: AtomicU8::new(learned),
        }
    }

    pub fn with_retry(mut self, retry: RetryPolicy) -> Self {
        self.retry = retry;
        self
    }

    pub fn endpoint(&self) -> &Endpoint {
        &self.endpoint
    }

    pub fn transport(&self) -> &T {
        &self.transport
    }

    fn options(&self) -> WireOptions {
        let learned = self.learned.load(Ordering::Relaxed);
        WireOptions {
            token_field: if learned & LEARNED_COMPLETION_TOKENS != 0 {
                TokenField::MaxCompletionTokens
            } else {
                TokenField::MaxTokens
            },
            send_temperature: learned & LEARNED_NO_TEMPERATURE == 0,
        }
    }

    /// A finished reply.
    pub fn chat(&self, request: &ChatRequest) -> Result<ChatResponse, LlmError> {
        let mut response = self.send(request, false)?;
        let body = read_all(&mut response.body)?;
        parse_chat_response(&body)
    }

    /// A streamed reply: an iterator of text deltas (and the finish reason).
    pub fn chat_stream(&self, request: &ChatRequest) -> Result<ChatStream, LlmError> {
        let response = self.send(request, true)?;
        let is_json = header(&response.headers, "content-type").is_some_and(|t| t.contains("application/json"));
        Ok(ChatStream {
            body: response.body,
            decoder: StreamDecoder::new(),
            pending: VecDeque::new(),
            whole_json: is_json.then(Vec::new),
            ended: false,
        })
    }

    /// The models the server offers (`GET /models`); empty if it does not
    /// say.
    pub fn list_models(&self) -> Result<Vec<String>, LlmError> {
        let http = wire::models_request(&self.endpoint);
        let mut response = self.transport.send(&http).map_err(|e| self.transport_error(e))?;
        let body = read_all(&mut response.body)?;
        if !(200..300).contains(&response.status) {
            return Err(classify_error(response.status, &body, &self.context(&http.url, false, false)));
        }
        Ok(wire::parse_models(&body))
    }

    /// A JSON object that follows `schema`. Tries `json_schema`, then
    /// `json_object`, then plain text, skipping formats the server already
    /// turned down, and takes the first reply that holds a JSON object.
    /// The schema is checked by the caller: servers enforce it unevenly.
    pub fn structured(&self, request: &ChatRequest, schema: &JsonSchema) -> Result<Structured, LlmError> {
        let start = usize::from(self.structured_from.load(Ordering::Relaxed)).min(2);
        let mut last_error = None;
        for mode in &StructuredMode::ORDER[start..] {
            let mode = *mode;
            let req = structured_request(request, schema, mode);
            match self.chat(&req) {
                Ok(response) => {
                    if let Some(value) = parse_structured(&response.content) {
                        return Ok(Structured { value, mode, text: response.content });
                    }
                    let cut = if response.finish_reason.as_deref() == Some("length") {
                        "the reply was cut off at the token limit; "
                    } else {
                        ""
                    };
                    last_error = Some(LlmError::NoJson {
                        message: format!("{cut}{} reply: {}", mode_name(mode), preview(&response.content)),
                        text: response.content,
                    });
                }
                Err(e @ (LlmError::ResponseFormatRejected { .. } | LlmError::BadRequest { .. }))
                    if mode != StructuredMode::Prompt =>
                {
                    // Remember, so the next call starts at the next format.
                    self.structured_from.fetch_max(mode.index() + 1, Ordering::Relaxed);
                    last_error = Some(e);
                }
                Err(e) => return Err(e),
            }
        }
        Err(last_error.unwrap_or_else(|| LlmError::NoJson { message: "no reply".into(), text: String::new() }))
    }

    /// Sends with retries; returns a 2xx response.
    fn send(&self, request: &ChatRequest, stream: bool) -> Result<HttpResponse, LlmError> {
        let mut attempt = 0u32;
        let mut adjusted = false;
        loop {
            let http = wire::chat_request_with(&self.endpoint, request, stream, self.options())?;
            let mut response = self.transport.send(&http).map_err(|e| self.transport_error(e))?;
            if (200..300).contains(&response.status) {
                return Ok(response);
            }
            let body = read_all(&mut response.body).unwrap_or_default();
            let error = classify_error(
                response.status,
                &body,
                &self.context(&http.url, request.has_image(), request.response_format.is_some()),
            );
            // A parameter this model does not take: drop or rename it once.
            if !adjusted && let Some(param) = wire::unsupported_param(&error) {
                adjusted = true;
                let bit = if param == "temperature" { LEARNED_NO_TEMPERATURE } else { LEARNED_COMPLETION_TOKENS };
                if self.learned.fetch_or(bit, Ordering::Relaxed) & bit == 0 {
                    continue;
                }
            }
            if error.is_retryable() && attempt < self.retry.max_retries {
                self.transport.sleep(self.retry.delay(attempt, retry_after(&response.headers)));
                attempt += 1;
                continue;
            }
            return Err(self.enrich(error.with_attempts(attempt + 1)));
        }
    }

    fn context<'a>(&'a self, url: &'a str, had_image: bool, had_response_format: bool) -> ErrorContext<'a> {
        ErrorContext {
            model: &self.endpoint.model,
            url,
            had_image,
            had_response_format,
            api_key: self.endpoint.api_key.as_ref(),
        }
    }

    fn transport_error(&self, e: TransportError) -> LlmError {
        let redact = |s: String| match &self.endpoint.api_key {
            Some(key) => key.redact(&s),
            None => s,
        };
        match e {
            TransportError::Timeout(m) => LlmError::Timeout(redact(m)),
            TransportError::Connect(m) => LlmError::Connect { url: self.endpoint.chat_url(), message: redact(m) },
            TransportError::Other(m) => LlmError::Connect { url: self.endpoint.chat_url(), message: redact(m) },
        }
    }

    /// Adds the models the server offers to an unknown-model error.
    fn enrich(&self, error: LlmError) -> LlmError {
        match error {
            LlmError::ModelNotFound { model, message, .. } => {
                let available = self.list_models().unwrap_or_default();
                LlmError::ModelNotFound { model, message, available }
            }
            other => other,
        }
    }
}

/// The request for one structured mode: the response format, and for the
/// looser modes the schema spelled out in a last user message.
fn structured_request(request: &ChatRequest, schema: &JsonSchema, mode: StructuredMode) -> ChatRequest {
    let mut req = request.clone();
    match mode {
        StructuredMode::JsonSchema => {
            req.response_format = Some(ResponseFormat::JsonSchema(schema.clone()));
            req.messages.push(Message::user("Reply with one JSON object that follows the given schema."));
        }
        StructuredMode::JsonObject | StructuredMode::Prompt => {
            req.response_format = (mode == StructuredMode::JsonObject).then_some(ResponseFormat::JsonObject);
            req.messages.push(Message::user(format!(
                "Reply with only one JSON object, no other text, that follows this JSON Schema \
                 (fill in every property, in this order):\n{}",
                schema.schema
            )));
        }
    }
    req
}

fn parse_structured(content: &str) -> Option<Value> {
    let text = strip_think(content);
    match serde_json::from_str::<Value>(text.trim()) {
        Ok(v) if v.is_object() => Some(v),
        _ => extract_json_object(&text),
    }
}

fn mode_name(mode: StructuredMode) -> &'static str {
    match mode {
        StructuredMode::JsonSchema => "json_schema",
        StructuredMode::JsonObject => "json_object",
        StructuredMode::Prompt => "plain-text",
    }
}

fn preview(text: &str) -> String {
    let t = text.trim();
    if t.is_empty() {
        return "(empty)".into();
    }
    let short: String = t.chars().take(200).collect();
    if short.len() < t.len() { format!("{short}…") } else { short }
}

fn read_all(body: &mut Box<dyn Read + Send>) -> Result<Vec<u8>, LlmError> {
    let mut out = Vec::new();
    body.read_to_end(&mut out).map_err(read_error)?;
    Ok(out)
}

fn read_error(e: std::io::Error) -> LlmError {
    match e.kind() {
        std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock => {
            LlmError::Timeout(format!("while reading the reply: {e}"))
        }
        _ => LlmError::Stream(format!("while reading the reply: {e}")),
    }
}

/// A streamed reply. Yields text deltas as they arrive; the iterator ends
/// at `[DONE]` or when the server closes the stream.
pub struct ChatStream {
    body: Box<dyn Read + Send>,
    decoder: StreamDecoder,
    pending: VecDeque<Result<StreamEvent, LlmError>>,
    /// Some servers ignore `stream: true` and answer with one JSON body.
    whole_json: Option<Vec<u8>>,
    ended: bool,
}

impl ChatStream {
    /// Reads the whole stream and returns the answer text.
    pub fn collect_text(self) -> Result<String, LlmError> {
        let mut out = String::new();
        for event in self {
            if let StreamEvent::Delta(t) = event? {
                out.push_str(&t);
            }
        }
        Ok(out)
    }

    fn fill(&mut self) -> Result<(), LlmError> {
        let mut buf = [0u8; 4096];
        while self.pending.is_empty() && !self.ended {
            let n = self.body.read(&mut buf).map_err(read_error)?;
            if let Some(whole) = &mut self.whole_json {
                if n == 0 {
                    let response = parse_chat_response(whole)?;
                    if !response.content.is_empty() {
                        self.pending.push_back(Ok(StreamEvent::Delta(response.content)));
                    }
                    if let Some(reason) = response.finish_reason {
                        self.pending.push_back(Ok(StreamEvent::Finish(reason)));
                    }
                    self.ended = true;
                } else {
                    whole.extend_from_slice(&buf[..n]);
                }
                continue;
            }
            let events = if n == 0 {
                self.ended = true;
                self.decoder.finish()
            } else {
                self.decoder.push(&buf[..n])
            };
            for event in events {
                match event {
                    Ok(StreamEvent::Done) => self.ended = true,
                    Err(e) => {
                        self.ended = true;
                        self.pending.push_back(Err(e));
                    }
                    Ok(event) => self.pending.push_back(Ok(event)),
                }
            }
        }
        Ok(())
    }
}

impl Iterator for ChatStream {
    type Item = Result<StreamEvent, LlmError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.pending.is_empty()
            && !self.ended
            && let Err(e) = self.fill()
        {
            self.ended = true;
            self.pending.clear();
            return Some(Err(e));
        }
        self.pending.pop_front()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::cell::RefCell;
    use std::io::Cursor;

    use super::*;
    use crate::llm::types::ApiKey;

    /// A scripted reply: status, headers, body.
    type Reply = (u16, Vec<(String, String)>, Vec<u8>);

    /// A transport that answers from a script and records what it was sent.
    pub(crate) struct Scripted {
        pub replies: RefCell<VecDeque<Reply>>,
        pub sent: RefCell<Vec<HttpRequest>>,
        pub slept: RefCell<Vec<Duration>>,
    }

    impl Scripted {
        pub(crate) fn new() -> Self {
            Self { replies: RefCell::default(), sent: RefCell::default(), slept: RefCell::default() }
        }

        pub(crate) fn reply(self, status: u16, body: impl Into<Vec<u8>>) -> Self {
            self.replies.borrow_mut().push_back((status, Vec::new(), body.into()));
            self
        }

        pub(crate) fn reply_with(self, status: u16, headers: &[(&str, &str)], body: impl Into<Vec<u8>>) -> Self {
            let headers = headers.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect();
            self.replies.borrow_mut().push_back((status, headers, body.into()));
            self
        }

        /// A chat completion whose message content is `content`.
        pub(crate) fn content(self, content: &str) -> Self {
            let body = serde_json::json!({"choices": [{"message": {"content": content}, "finish_reason": "stop"}]});
            self.reply(200, body.to_string())
        }

        pub(crate) fn bodies(&self) -> Vec<Value> {
            self.sent.borrow().iter().map(|r| serde_json::from_slice(&r.body).unwrap_or(Value::Null)).collect()
        }
    }

    impl Transport for Scripted {
        fn send(&self, request: &HttpRequest) -> Result<HttpResponse, TransportError> {
            self.sent.borrow_mut().push(request.clone());
            let (status, headers, body) = self.replies.borrow_mut().pop_front().expect("no scripted reply left");
            Ok(HttpResponse { status, headers, body: Box::new(Cursor::new(body)) })
        }

        fn sleep(&self, duration: Duration) {
            self.slept.borrow_mut().push(duration);
        }
    }

    fn client(t: Scripted) -> Client<Scripted> {
        Client::with_transport(Endpoint::new("http://h/v1", "m").with_api_key(Some(ApiKey::new("sk-abcdef"))), t)
    }

    fn schema() -> JsonSchema {
        JsonSchema::new("t", r#"{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}"#)
    }

    #[test]
    fn retries_rate_limits_and_server_errors() {
        let t = Scripted::new()
            .reply_with(429, &[("Retry-After", "1")], r#"{"error":{"message":"slow"}}"#)
            .reply(503, "busy")
            .content("ok");
        let c = client(t);
        let r = c.chat(&ChatRequest::new(vec![Message::user("hi")])).unwrap();
        assert_eq!(r.content, "ok");
        assert_eq!(*c.transport.slept.borrow(), [Duration::from_secs(1), Duration::from_millis(1600)]);

        let t = Scripted::new().reply(500, "a").reply(500, "b").reply(500, "c").reply(500, "d");
        let c = client(t);
        let e = c.chat(&ChatRequest::new(vec![Message::user("hi")])).unwrap_err();
        assert_eq!(e, LlmError::Server { status: 500, attempts: 4, message: "d".into() });
    }

    #[test]
    fn no_retry_on_client_errors() {
        let c = client(Scripted::new().reply(401, r#"{"error":{"message":"bad key sk-abcdef"}}"#));
        let e = c.chat(&ChatRequest::new(vec![Message::user("hi")])).unwrap_err();
        assert_eq!(e, LlmError::Auth { status: 401, message: "bad key ***".into() });
        assert!(c.transport.slept.borrow().is_empty());
    }

    #[test]
    fn unknown_model_lists_what_the_server_has() {
        let t = Scripted::new()
            .reply(404, r#"{"error":"model \"m\" not found, try pulling it first"}"#)
            .reply(200, r#"{"data":[{"id":"llava:7b"},{"id":"qwen2.5vl:7b"}]}"#);
        let c = client(t);
        let e = c.chat(&ChatRequest::new(vec![Message::user("hi")])).unwrap_err();
        assert!(matches!(&e, LlmError::ModelNotFound { available, .. } if available == &["llava:7b", "qwen2.5vl:7b"]));
        assert!(e.to_string().ends_with("the server offers: llava:7b, qwen2.5vl:7b"), "{e}");
    }

    #[test]
    fn learns_unsupported_parameters() {
        let t = Scripted::new()
            .reply(
                400,
                r#"{"error":{"message":"Unsupported value: 'temperature' does not support 0.2 with this model."}}"#,
            )
            .content("ok")
            .content("again");
        let c = client(t);
        let req = ChatRequest::new(vec![Message::user("hi")]).temperature(0.2);
        assert_eq!(c.chat(&req).unwrap().content, "ok");
        assert_eq!(c.chat(&req).unwrap().content, "again");
        let bodies = c.transport.bodies();
        assert_eq!(bodies[0]["temperature"], 0.2);
        assert!(bodies[1].get("temperature").is_none() && bodies[2].get("temperature").is_none());
    }

    #[test]
    fn structured_prefers_json_schema() {
        let c = client(Scripted::new().content(r#"{"a": 1}"#));
        let s = c.structured(&ChatRequest::new(vec![Message::user("go")]), &schema()).unwrap();
        assert_eq!((s.value, s.mode), (serde_json::json!({"a": 1}), StructuredMode::JsonSchema));
        assert_eq!(c.transport.bodies()[0]["response_format"]["type"], "json_schema");
    }

    #[test]
    fn structured_falls_back_and_remembers() {
        let t = Scripted::new()
            .reply(400, r#"{"error":{"message":"response_format json_schema is not supported"}}"#)
            .reply(400, r#"{"error":{"message":"Invalid value for response_format"}}"#)
            .content("Sure!\n```json\n{\"a\": 2}\n```")
            .content("{\"a\": 3}");
        let c = client(t);
        let req = ChatRequest::new(vec![Message::user("go")]);
        let s = c.structured(&req, &schema()).unwrap();
        assert_eq!((s.value, s.mode), (serde_json::json!({"a": 2}), StructuredMode::Prompt));
        // The next call goes straight to the format that worked.
        let s = c.structured(&req, &schema()).unwrap();
        assert_eq!(s.mode, StructuredMode::Prompt);
        let bodies = c.transport.bodies();
        assert_eq!(bodies[1]["response_format"]["type"], "json_object");
        assert!(bodies[2].get("response_format").is_none() && bodies[3].get("response_format").is_none());
        let prompt = bodies[2]["messages"].as_array().unwrap().last().unwrap()["content"].as_str().unwrap().to_owned();
        assert!(prompt.contains(r#""required":["a"]"#), "{prompt}");
    }

    #[test]
    fn structured_reports_text_without_json() {
        let t = Scripted::new().content("I cannot do JSON.").content("still no").content("nope");
        let c = client(t);
        let e = c.structured(&ChatRequest::new(vec![Message::user("go")]), &schema()).unwrap_err();
        assert!(matches!(&e, LlmError::NoJson { text, .. } if text == "nope"), "{e}");
        // A model that ignored the format is not the server turning it down.
        assert_eq!(c.structured_from.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn structured_stops_on_real_errors() {
        let c = client(Scripted::new().reply(401, "{}"));
        let e = c.structured(&ChatRequest::new(vec![Message::user("go")]), &schema()).unwrap_err();
        assert!(matches!(e, LlmError::Auth { .. }));
    }

    #[test]
    fn streams_deltas() {
        let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"안녕\"}}]}\n\n\
                   data: {\"choices\":[{\"delta\":{\"content\":\"하세요\"},\"finish_reason\":\"stop\"}]}\n\n\
                   data: [DONE]\n\n";
        let c = client(Scripted::new().reply_with(200, &[("content-type", "text/event-stream")], sse));
        let events: Vec<StreamEvent> =
            c.chat_stream(&ChatRequest::new(vec![Message::user("hi")])).unwrap().map(Result::unwrap).collect();
        assert_eq!(
            events,
            [
                StreamEvent::Delta("안녕".into()),
                StreamEvent::Delta("하세요".into()),
                StreamEvent::Finish("stop".into())
            ]
        );
        assert_eq!(c.transport.bodies()[0]["stream"], true);
    }

    #[test]
    fn stream_answered_with_plain_json() {
        let body = r#"{"choices":[{"message":{"content":"whole"},"finish_reason":"stop"}]}"#;
        let c = client(Scripted::new().reply_with(200, &[("Content-Type", "application/json")], body));
        let text = c.chat_stream(&ChatRequest::new(vec![Message::user("hi")])).unwrap().collect_text().unwrap();
        assert_eq!(text, "whole");
    }

    #[test]
    fn stream_error_ends_the_stream() {
        let sse =
            "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\ndata: {\"error\":{\"message\":\"boom\"}}\n\n";
        let c = client(Scripted::new().reply(200, sse));
        let mut s = c.chat_stream(&ChatRequest::new(vec![Message::user("hi")])).unwrap();
        assert_eq!(s.next(), Some(Ok(StreamEvent::Delta("a".into()))));
        assert_eq!(s.next(), Some(Err(LlmError::Stream("boom".into()))));
        assert!(s.next().is_none());
    }
}

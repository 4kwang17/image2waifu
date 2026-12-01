//! The native client against a local mock OpenAI server (a std
//! `TcpListener` on a background thread): structured output and its
//! fallbacks, SSE streaming, errors, retries and timeouts, and a draft,
//! a refine and a chat turn end to end.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use vts_persona::chat::{ChatOptions, ChatSession, ReplyEvent};
use vts_persona::llm::{
    ApiKey, ChatRequest, Client, Endpoint, ImageInput, JsonSchema, LlmError, Message, RetryPolicy, StreamEvent,
    StructuredMode, Timeouts, UreqTransport,
};
use vts_persona::{Card, DraftHints, DraftOptions, Emotion, Refine};

const KEY: &str = "sk-mock-secret-key";

/// One request as the server saw it.
#[derive(Debug, Clone)]
struct Seen {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Value,
}

impl Seen {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }
}

/// What the server answers.
enum Reply {
    Json {
        status: u16,
        headers: Vec<(&'static str, String)>,
        body: String,
    },
    /// SSE events written one by one with a pause between them.
    Sse {
        events: Vec<String>,
        gap: Duration,
    },
    /// Wait before answering 200 (to trip a timeout).
    Slow(Duration),
}

fn json(status: u16, body: Value) -> Reply {
    Reply::Json { status, headers: Vec::new(), body: body.to_string() }
}

/// A completion whose message content is `content`.
fn completion(content: &str) -> Reply {
    json(200, json!({"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}]}))
}

fn error(status: u16, message: &str) -> Reply {
    json(status, json!({"error": {"message": message}}))
}

fn delta(text: &str) -> String {
    json!({"choices": [{"delta": {"content": text}, "finish_reason": null}]}).to_string()
}

struct Server {
    base_url: String,
    thread: JoinHandle<Vec<Seen>>,
}

impl Server {
    /// Answers one connection per reply, in order, then stops (or stops
    /// after 10 s without a connection).
    fn start(replies: Vec<Reply>) -> Server {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let base_url = format!("http://{}/v1", listener.local_addr().unwrap());
        let thread = std::thread::spawn(move || {
            let mut replies: VecDeque<Reply> = replies.into();
            let mut seen = Vec::new();
            let deadline = Instant::now() + Duration::from_secs(10);
            while let Some(reply) = replies.pop_front() {
                let stream = loop {
                    match listener.accept() {
                        Ok((s, _)) => break Some(s),
                        Err(_) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(5)),
                        Err(_) => break None,
                    }
                };
                let Some(stream) = stream else { break };
                stream.set_nonblocking(false).unwrap();
                seen.push(serve(stream, reply));
            }
            seen
        });
        Server { base_url, thread }
    }

    fn endpoint(&self) -> Endpoint {
        Endpoint::new(&self.base_url, "mock-vl").with_api_key(Some(ApiKey::new(KEY)))
    }

    fn client(&self) -> Client<UreqTransport> {
        Client::new(self.endpoint()).with_retry(RetryPolicy {
            max_retries: 3,
            initial: Duration::from_millis(10),
            max_wait: Duration::from_millis(50),
        })
    }

    fn finish(self) -> Vec<Seen> {
        self.thread.join().unwrap()
    }
}

fn serve(stream: TcpStream, reply: Reply) -> Seen {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut request_line = String::new();
    reader.read_line(&mut request_line).unwrap();
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or_default().to_owned();
    let path = parts.next().unwrap_or_default().to_owned();
    let mut headers = Vec::new();
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        let line = line.trim_end();
        if line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_owned(), v.trim().to_owned()));
        }
    }
    let length: usize =
        headers.iter().find(|(k, _)| k.eq_ignore_ascii_case("content-length")).map_or(0, |(_, v)| v.parse().unwrap());
    let mut body = vec![0; length];
    reader.read_exact(&mut body).unwrap();
    let body = serde_json::from_slice(&body).unwrap_or(Value::Null);

    let mut out = stream;
    match reply {
        Reply::Json { status, headers, body } => {
            let mut head = format!(
                "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
                body.len()
            );
            for (k, v) in headers {
                head.push_str(&format!("{k}: {v}\r\n"));
            }
            head.push_str("\r\n");
            let _ = out.write_all(head.as_bytes());
            let _ = out.write_all(body.as_bytes());
        }
        Reply::Sse { events, gap } => {
            let _ = out.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n");
            for event in events {
                let _ = out.write_all(format!("data: {event}\n\n").as_bytes());
                let _ = out.flush();
                std::thread::sleep(gap);
            }
        }
        Reply::Slow(wait) => {
            std::thread::sleep(wait);
            let body = r#"{"choices":[{"message":{"content":"late"}}]}"#;
            let _ = out.write_all(
                format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())
                    .as_bytes(),
            );
        }
    }
    let _ = out.flush();
    Seen { method, path, headers, body }
}

fn schema() -> JsonSchema {
    JsonSchema::new(
        "answer",
        r#"{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"],"additionalProperties":false}"#,
    )
}

fn ask() -> ChatRequest {
    ChatRequest::new(vec![Message::system("You answer in JSON."), Message::user("Say hi.")])
}

#[test]
fn json_schema_is_tried_first() {
    let server = Server::start(vec![completion(r#"{"answer": "hi"}"#)]);
    let s = server.client().structured(&ask(), &schema()).unwrap();
    assert_eq!((s.value, s.mode), (json!({"answer": "hi"}), StructuredMode::JsonSchema));
    let seen = server.finish();
    assert_eq!((seen[0].method.as_str(), seen[0].path.as_str()), ("POST", "/v1/chat/completions"));
    assert_eq!(seen[0].header("authorization"), Some(format!("Bearer {KEY}").as_str()));
    let format = &seen[0].body["response_format"];
    assert_eq!(format["type"], "json_schema");
    assert_eq!(format["json_schema"]["schema"]["required"], json!(["answer"]));
    assert_eq!(seen[0].body["model"], "mock-vl");
}

#[test]
fn falls_back_to_json_object() {
    let server = Server::start(vec![
        error(400, "response_format.type json_schema is not supported by this server"),
        completion(r#"{"answer": "hi"}"#),
    ]);
    let s = server.client().structured(&ask(), &schema()).unwrap();
    assert_eq!(s.mode, StructuredMode::JsonObject);
    let seen = server.finish();
    assert_eq!(seen[1].body["response_format"], json!({"type": "json_object"}));
    let last = seen[1].body["messages"].as_array().unwrap().last().unwrap()["content"].as_str().unwrap().to_owned();
    assert!(last.contains(r#""answer":{"type":"string"}"#), "the schema is in the prompt: {last}");
}

#[test]
fn falls_back_to_text_and_extracts_json() {
    let server = Server::start(vec![
        error(400, "Unknown response_format json_schema"),
        error(400, "response_format is not supported"),
        completion("<think>they want JSON</think>Sure!\n```json\n{\"answer\": \"hi\",}\n```"),
    ]);
    let s = server.client().structured(&ask(), &schema()).unwrap();
    assert_eq!((s.value, s.mode), (json!({"answer": "hi"}), StructuredMode::Prompt));
    let seen = server.finish();
    assert!(seen[2].body.get("response_format").is_none());
}

#[test]
fn a_server_that_ignores_the_format_still_works() {
    let server = Server::start(vec![completion(r#"Here it is: {"answer": "hi"} Enjoy."#)]);
    let s = server.client().structured(&ask(), &schema()).unwrap();
    assert_eq!((s.value, s.mode), (json!({"answer": "hi"}), StructuredMode::JsonSchema));
    server.finish();
}

#[test]
fn streams_as_it_arrives() {
    let events = vec![delta("[smile] 어서 와!"), delta(" 오늘도"), delta(" 와 줬구나."), "[DONE]".to_owned()];
    let gap = Duration::from_millis(150);
    let server = Server::start(vec![Reply::Sse { events, gap }]);
    let start = Instant::now();
    let mut stream = server.client().chat_stream(&ask()).unwrap();
    let first = stream.next().unwrap().unwrap();
    let first_at = start.elapsed();
    let mut text = match first {
        StreamEvent::Delta(t) => t,
        other => panic!("{other:?}"),
    };
    for event in stream {
        if let StreamEvent::Delta(t) = event.unwrap() {
            text.push_str(&t);
        }
    }
    let total = start.elapsed();
    assert_eq!(text, "[smile] 어서 와! 오늘도 와 줬구나.");
    assert!(first_at + Duration::from_millis(250) < total, "first delta at {first_at:?}, all at {total:?}");
    let seen = server.finish();
    assert_eq!(seen[0].body["stream"], true);
    assert_eq!(seen[0].header("accept"), Some("text/event-stream"));
}

#[test]
fn an_error_inside_the_stream_ends_it() {
    let events = vec![delta("안녕"), json!({"error": {"message": "model crashed"}}).to_string()];
    let server = Server::start(vec![Reply::Sse { events, gap: Duration::ZERO }]);
    let items: Vec<Result<StreamEvent, LlmError>> = server.client().chat_stream(&ask()).unwrap().collect();
    assert_eq!(items, [Ok(StreamEvent::Delta("안녕".into())), Err(LlmError::Stream("model crashed".into()))]);
    server.finish();
}

#[test]
fn auth_failure_hides_the_key() {
    let server = Server::start(vec![error(401, &format!("Incorrect API key provided: {KEY}"))]);
    let e = server.client().chat(&ask()).unwrap_err();
    assert!(matches!(e, LlmError::Auth { status: 401, .. }), "{e}");
    let text = format!("{e} {e:?}");
    assert!(!text.contains(KEY) && text.contains("***"), "{text}");
    server.finish();
}

#[test]
fn unknown_model_names_what_the_server_has() {
    let server = Server::start(vec![
        json(404, json!({"error": "model \"mock-vl\" not found, try pulling it first"})),
        json(200, json!({"object": "list", "data": [{"id": "qwen2.5vl:7b"}, {"id": "gemma3:4b"}]})),
    ]);
    let e = server.client().chat(&ask()).unwrap_err();
    assert!(
        matches!(&e, LlmError::ModelNotFound { model, available, .. } if model == "mock-vl" && available.len() == 2),
        "{e}"
    );
    assert!(e.to_string().contains("the server offers: qwen2.5vl:7b, gemma3:4b"), "{e}");
    let seen = server.finish();
    assert_eq!((seen[1].method.as_str(), seen[1].path.as_str()), ("GET", "/v1/models"));
}

#[test]
fn a_text_model_given_a_picture() {
    let server = Server::start(vec![error(
        500,
        "image input is not supported - hint: if this is unexpected, you may need to provide the mmproj",
    )]);
    let image = ImageInput::from_bytes(b"\x89PNG\r\n\x1a\n....").unwrap();
    let req = ChatRequest::new(vec![Message::user_with_image(image, "What is this?")]);
    let e = server.client().chat(&req).unwrap_err();
    assert!(matches!(e, LlmError::NoVision { .. }), "{e}");
    // Not retried, though it is a 500.
    assert_eq!(server.finish().len(), 1);
}

#[test]
fn retries_429_and_5xx_with_backoff() {
    let server = Server::start(vec![
        Reply::Json { status: 429, headers: vec![("Retry-After", "0".into())], body: "{}".into() },
        error(502, "bad gateway"),
        completion("finally"),
    ]);
    assert_eq!(server.client().chat(&ask()).unwrap().content, "finally");
    assert_eq!(server.finish().len(), 3);

    let server = Server::start((0..4).map(|_| error(503, "overloaded")).collect());
    let e = server.client().chat(&ask()).unwrap_err();
    assert_eq!(e, LlmError::Server { status: 503, attempts: 4, message: "overloaded".into() });
    assert_eq!(server.finish().len(), 4);
}

#[test]
fn timeouts_and_refused_connections() {
    let server = Server::start(vec![Reply::Slow(Duration::from_millis(1500))]);
    let transport = UreqTransport::new(Timeouts {
        connect: Duration::from_secs(2),
        request: Duration::from_millis(300),
        stream_idle: Duration::from_millis(300),
    });
    let client = Client::with_transport(server.endpoint(), transport);
    let started = Instant::now();
    let e = client.chat(&ask()).unwrap_err();
    assert!(matches!(e, LlmError::Timeout(_)), "{e}");
    assert!(started.elapsed() < Duration::from_millis(1400));
    server.finish();

    let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let client = Client::new(Endpoint::new(format!("http://127.0.0.1:{port}/v1"), "m"));
    let e = client.chat(&ask()).unwrap_err();
    assert!(matches!(e, LlmError::Connect { .. }), "{e}");
}

fn sample_card() -> Card {
    Card::from_json(include_str!("data/card_ko.json")).unwrap()
}

#[test]
fn draft_and_refine_end_to_end() {
    let mut body = serde_json::to_value(sample_card()).unwrap();
    for header in ["format", "version", "default_language"] {
        body.as_object_mut().unwrap().remove(header);
    }
    let mut broken = body.clone();
    broken["speech_ja"]["examples"] = json!(["おはよう！"]);
    let repair = json!({"speech_ja": body["speech_ja"]});
    let new_voice = json!({"value": {
        "gender": "Female", "age": "sounds about 15 years old", "pitch": "high, bright pitch",
        "timbre": "clear, sweet timbre", "pace": "quick, bouncy pace", "emotion": "playful and energetic", "extra": ""
    }});
    let server = Server::start(vec![
        completion(&broken.to_string()),
        completion(&repair.to_string()),
        completion(&new_voice.to_string()),
    ]);
    let client = server.client();
    let image = ImageInput::from_bytes(b"\x89PNG\r\n\x1a\n....").unwrap();
    let hints = DraftHints { name: Some("루미".into()), ..DraftHints::default() };
    let draft = vts_persona::draft(&client, &image, &hints, &DraftOptions::default()).unwrap();
    assert_eq!(draft.card, sample_card());
    assert_eq!(draft.repairs, 1);

    let request = Refine { path: "voice".parse().unwrap(), feedback: "더 어리고 발랄하게".into(), image: None };
    let refined = vts_persona::refine(&client, &draft.card, &request, &DraftOptions::default()).unwrap();
    assert_eq!(refined.card.voice.pace, "quick, bouncy pace");
    assert_eq!(
        refined.card.voice.instruction(),
        "Female, sounds about 15 years old, high, bright pitch, clear, sweet timbre, quick, bouncy pace, playful and energetic."
    );
    let mut rest = refined.card.clone();
    rest.voice = draft.card.voice.clone();
    assert_eq!(rest, draft.card, "refine leaves the rest untouched");

    let seen = server.finish();
    assert_eq!(seen[0].body["messages"][1]["content"][0]["type"], "image_url");
    assert_eq!(seen[1].body["response_format"]["json_schema"]["schema"]["required"], json!(["speech_ja"]));
    assert_eq!(seen[2].body["response_format"]["json_schema"]["name"], "card_field");
}

#[test]
fn a_chat_turn_streams_into_speech_and_expressions() {
    let events = vec![
        delta("[smile] 어서"),
        delta(" 와! 오늘도 와 줬구나."),
        delta(" [surprised] 어, 그거"),
        delta(" 정말이야?"),
        "[DONE]".to_owned(),
    ];
    let server = Server::start(vec![Reply::Sse { events, gap: Duration::from_millis(20) }]);
    let client = server.client();
    let mut session = ChatSession::new(&sample_card(), ChatOptions::default());
    let request = session.user_turn("안녕!");
    let mut parser = session.parser();
    let mut out = Vec::new();
    for event in client.chat_stream(&request).unwrap() {
        if let StreamEvent::Delta(t) = event.unwrap() {
            out.extend(parser.push(&t));
        }
    }
    out.extend(parser.finish());
    session.assistant_turn(parser.raw_text());
    assert_eq!(
        out,
        [
            ReplyEvent::Expression(Emotion::Smile),
            ReplyEvent::Speech("어서 와!".into()),
            ReplyEvent::Speech("오늘도 와 줬구나.".into()),
            ReplyEvent::Expression(Emotion::Surprised),
            ReplyEvent::Speech("어, 그거 정말이야?".into()),
        ]
    );
    assert_eq!(parser.display_text(), "어서 와! 오늘도 와 줬구나. 어, 그거 정말이야?");
    assert_eq!(session.history().len(), 2);
    let seen = server.finish();
    let messages = seen[0].body["messages"].as_array().unwrap();
    assert!(messages[0]["content"].as_str().unwrap().contains("# 표정"));
    assert_eq!(messages[1]["content"], "안녕!");
}

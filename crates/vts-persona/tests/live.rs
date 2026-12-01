//! Against a real OpenAI-compatible server, when one is configured:
//!
//! ```sh
//! VTS_LLM_BASE_URL=http://localhost:11434/v1 VTS_LLM_MODEL=qwen2.5vl:7b \
//!   cargo test -p vts-persona --test live -- --nocapture
//! ```
//!
//! `VTS_LLM_API_KEY` is read for cloud servers; `VTS_LLM_IMAGE` names a
//! picture to draft from (a small drawn face otherwise). Without
//! `VTS_LLM_BASE_URL` and `VTS_LLM_MODEL` every test passes as skipped.

use std::time::Duration;

use image::{Rgba, RgbaImage};
use vts_persona::chat::{ChatOptions, ChatSession, ReplyEvent};
use vts_persona::llm::{
    ApiKey, ChatRequest, Client, Endpoint, JsonSchema, Message, StreamEvent, Timeouts, UreqTransport,
};
use vts_persona::{DraftHints, DraftOptions, Language, PersonaError, prepare_image};

fn client() -> Option<Client<UreqTransport>> {
    let (Ok(base), Ok(model)) = (std::env::var("VTS_LLM_BASE_URL"), std::env::var("VTS_LLM_MODEL")) else {
        eprintln!("skipped: set VTS_LLM_BASE_URL and VTS_LLM_MODEL to run the live tests");
        return None;
    };
    let endpoint = Endpoint::new(base, model).with_api_key(ApiKey::from_env("VTS_LLM_API_KEY"));
    let timeouts =
        Timeouts { request: Duration::from_secs(900), stream_idle: Duration::from_secs(300), ..Timeouts::default() };
    Some(Client::with_transport(endpoint, UreqTransport::new(timeouts)))
}

/// `VTS_LLM_IMAGE`, or a drawn face: a peach circle, two eyes, dark hair.
fn picture() -> Vec<u8> {
    if let Ok(path) = std::env::var("VTS_LLM_IMAGE") {
        return std::fs::read(path).expect("VTS_LLM_IMAGE");
    }
    let mut img = RgbaImage::from_pixel(256, 256, Rgba([255, 255, 255, 255]));
    for (x, y, p) in img.enumerate_pixels_mut() {
        let (dx, dy) = (x as f32 - 128.0, y as f32 - 140.0);
        let d = (dx * dx + dy * dy).sqrt();
        if d < 80.0 {
            *p = if y < 110 { Rgba([40, 30, 60, 255]) } else { Rgba([255, 220, 200, 255]) };
        }
        let eye = |cx: f32| ((x as f32 - cx).powi(2) + (y as f32 - 150.0).powi(2)).sqrt() < 9.0;
        if eye(100.0) || eye(156.0) {
            *p = Rgba([60, 90, 200, 255]);
        }
    }
    let mut png = std::io::Cursor::new(Vec::new());
    img.write_to(&mut png, image::ImageFormat::Png).unwrap();
    png.into_inner()
}

#[test]
fn live_chat_stream_and_structured() {
    let Some(client) = client() else { return };
    let request = ChatRequest::new(vec![Message::user("Reply with one word: pong")]).max_tokens(32);
    let reply = client.chat(&request).unwrap();
    eprintln!("chat: {:?}", reply.content);
    assert!(!reply.content.trim().is_empty());

    let text = client.chat_stream(&request).unwrap().collect_text().unwrap();
    eprintln!("stream: {text:?}");
    assert!(!text.trim().is_empty());

    let schema = JsonSchema::new(
        "colour",
        r#"{"type":"object","properties":{"colour":{"type":"string"}},"required":["colour"],"additionalProperties":false}"#,
    );
    let request = ChatRequest::new(vec![Message::user("What colour is the sky on a clear day? Answer in JSON.")]);
    let s = client.structured(&request, &schema).unwrap();
    eprintln!("structured ({:?}): {}", s.mode, s.value);
    assert!(s.value["colour"].is_string());
}

#[test]
fn live_draft_and_chat() {
    let Some(client) = client() else { return };
    let image = prepare_image(&picture(), vts_persona::DEFAULT_MAX_SIDE).unwrap();
    let hints = DraftHints { language: Some(Language::Korean), ..DraftHints::default() };
    let card = match vts_persona::draft(&client, &image, &hints, &DraftOptions::default()) {
        Ok(draft) => {
            eprintln!("draft ({:?}, {} repairs):\n{}", draft.mode, draft.repairs, draft.card.to_json().unwrap());
            draft.card
        }
        Err(PersonaError::Invalid { issues, value, .. }) => {
            panic!("the model's card breaks {} rules: {issues:?}\n{value:#}", issues.len())
        }
        Err(e) => panic!("{e}"),
    };

    let mut session = ChatSession::new(&card, ChatOptions::default());
    let request = session.user_turn("안녕! 자기소개 해 줄래?");
    let mut parser = session.parser();
    let mut events = Vec::new();
    for event in client.chat_stream(&request).unwrap() {
        if let StreamEvent::Delta(t) = event.unwrap() {
            events.extend(parser.push(&t));
        }
    }
    events.extend(parser.finish());
    eprintln!("reply: {}\nevents: {events:?}", parser.raw_text());
    assert!(events.iter().any(|e| matches!(e, ReplyEvent::Speech(_))));
}

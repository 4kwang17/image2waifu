//! An incremental server-sent events parser (the subset chat completion
//! streams use): `data:` and `event:` fields, `:` comments, events ended by
//! a blank line, lines ended by `\n` or `\r\n`, a byte order mark before
//! the first line. Bytes may arrive split anywhere, even inside a UTF-8
//! character.

use serde_json::Value;

use super::error::LlmError;
use super::types::ApiKey;
use super::wire::{StreamEvent, message_of, parse_stream_data_keyed, quote};

/// One dispatched event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
}

/// Feed it bytes as they arrive; it returns the events they complete.
#[derive(Debug, Default)]
pub struct SseParser {
    line: Vec<u8>,
    data: String,
    has_data: bool,
    event: Option<String>,
    /// A line has been read (a byte order mark can only precede the first).
    started: bool,
}

impl SseParser {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, bytes: &[u8]) -> Vec<SseEvent> {
        let mut out = Vec::new();
        for &b in bytes {
            if b == b'\n' {
                let mut line = std::mem::take(&mut self.line);
                if line.last() == Some(&b'\r') {
                    line.pop();
                }
                self.line_done(&String::from_utf8_lossy(&line), &mut out);
            } else {
                self.line.push(b);
            }
        }
        out
    }

    /// The end of the body: a last event without its blank line still
    /// counts (some servers close right after the final `data:` line).
    pub fn finish(&mut self) -> Vec<SseEvent> {
        let mut out = Vec::new();
        if !self.line.is_empty() {
            let line = std::mem::take(&mut self.line);
            self.line_done(String::from_utf8_lossy(&line).trim_end_matches('\r'), &mut out);
        }
        self.dispatch(&mut out);
        out
    }

    fn line_done(&mut self, line: &str, out: &mut Vec<SseEvent>) {
        let line = if self.started { line } else { line.strip_prefix('\u{FEFF}').unwrap_or(line) };
        self.started = true;
        if line.is_empty() {
            self.dispatch(out);
            return;
        }
        if line.starts_with(':') {
            return; // comment / keep-alive
        }
        let (field, value) = match line.split_once(':') {
            Some((f, v)) => (f, v.strip_prefix(' ').unwrap_or(v)),
            None => (line, ""),
        };
        match field {
            "data" => {
                if self.has_data {
                    self.data.push('\n');
                }
                self.data.push_str(value);
                self.has_data = true;
            }
            "event" => self.event = Some(value.to_owned()),
            _ => {}
        }
    }

    fn dispatch(&mut self, out: &mut Vec<SseEvent>) {
        if self.has_data {
            out.push(SseEvent { event: self.event.take(), data: std::mem::take(&mut self.data) });
        }
        self.has_data = false;
        self.event = None;
    }
}

/// SSE parsing plus the chat completion payloads: bytes in, text deltas
/// out. Nothing is decoded after `[DONE]` or after an error. Events with
/// no data (keep-alives) and named events other than `message` and
/// `error` (`event: ping`) are skipped. A refusal (OpenAI's
/// `delta.refusal`) in a reply with no answer text ends it as
/// [`LlmError::Refusal`].
#[derive(Debug, Default)]
pub struct StreamDecoder {
    sse: SseParser,
    done: bool,
    /// Masked in the server's words quoted in errors.
    key: Option<ApiKey>,
    refusal: String,
    answered: bool,
}

impl StreamDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Masks `key` in every server message an error quotes.
    pub fn with_api_key(mut self, key: Option<ApiKey>) -> Self {
        self.key = key;
        self
    }

    /// Whether `data: [DONE]` (or an error) ended the stream.
    pub fn is_done(&self) -> bool {
        self.done
    }

    /// The events `bytes` complete, in order; an error is the last item.
    pub fn push(&mut self, bytes: &[u8]) -> Vec<Result<StreamEvent, LlmError>> {
        let events = self.sse.push(bytes);
        self.decode(events)
    }

    /// The end of the body.
    pub fn finish(&mut self) -> Vec<Result<StreamEvent, LlmError>> {
        let events = self.sse.finish();
        let mut out = self.decode(events);
        if !self.done {
            self.done = true;
            self.refused(&mut out);
        }
        out
    }

    fn decode(&mut self, events: Vec<SseEvent>) -> Vec<Result<StreamEvent, LlmError>> {
        let mut out = Vec::new();
        for event in events {
            if self.done {
                break;
            }
            match event.event.as_deref() {
                None | Some("message") => {}
                Some("error") => {
                    self.done = true;
                    out.push(Err(LlmError::Stream(self.error_text(&event.data))));
                    break;
                }
                Some(_) => continue, // `ping` and the like
            }
            if event.data.trim().is_empty() {
                continue;
            }
            match parse_stream_data_keyed(&event.data, self.key.as_ref()) {
                Ok(parsed) => {
                    for e in parsed {
                        match e {
                            StreamEvent::Refusal(text) => self.refusal.push_str(&text),
                            StreamEvent::Done => {
                                self.done = true;
                                if !self.refused(&mut out) {
                                    out.push(Ok(StreamEvent::Done));
                                }
                            }
                            e => {
                                self.answered |= matches!(e, StreamEvent::Delta(_));
                                out.push(Ok(e));
                            }
                        }
                    }
                }
                Err(e) => {
                    self.done = true;
                    out.push(Err(e));
                }
            }
        }
        out
    }

    /// At the end of the reply: the refusal, if that is all it said.
    fn refused(&mut self, out: &mut Vec<Result<StreamEvent, LlmError>>) -> bool {
        let refused = !self.answered && !self.refusal.trim().is_empty();
        if refused {
            out.push(Err(LlmError::Refusal(std::mem::take(&mut self.refusal))));
        }
        refused
    }

    /// The message of an `event: error`: its JSON message if it is JSON,
    /// else the text, with the key masked.
    fn error_text(&self, data: &str) -> String {
        let message = match serde_json::from_str::<Value>(data) {
            Ok(value) => message_of(value.get("error").filter(|e| !e.is_null()).unwrap_or(&value)),
            Err(_) => data.trim().to_owned(),
        };
        quote(&message, self.key.as_ref(), 500)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(events: Vec<SseEvent>) -> Vec<String> {
        events.into_iter().map(|e| e.data).collect()
    }

    #[test]
    fn events_split_anywhere() {
        let stream = "data: a\n\n: keep-alive\n\nevent: x\ndata: b1\ndata: b2\r\n\r\ndata:c\n\n";
        let whole = data(SseParser::new().push(stream.as_bytes()));
        assert_eq!(whole, ["a", "b1\nb2", "c"]);
        for split in 0..stream.len() {
            let mut p = SseParser::new();
            let mut got = data(p.push(&stream.as_bytes()[..split]));
            got.extend(data(p.push(&stream.as_bytes()[split..])));
            got.extend(data(p.finish()));
            assert_eq!(got, whole, "split at {split}");
        }
    }

    #[test]
    fn utf8_split_inside_a_character() {
        let bytes = "data: 안녕하세요\n\n".as_bytes();
        let mut p = SseParser::new();
        let mut got = Vec::new();
        for b in bytes {
            got.extend(data(p.push(std::slice::from_ref(b))));
        }
        assert_eq!(got, ["안녕하세요"]);
    }

    #[test]
    fn event_names_and_unterminated_last_event() {
        let mut p = SseParser::new();
        let events = p.push(b"event: error\ndata: boom\n\ndata: tail");
        assert_eq!(events, [SseEvent { event: Some("error".into()), data: "boom".into() }]);
        assert_eq!(data(p.finish()), ["tail"]);
        assert!(p.finish().is_empty());
    }

    #[test]
    fn decoder() {
        let mut d = StreamDecoder::new();
        let chunk = |t: &str| format!("data: {{\"choices\":[{{\"delta\":{{\"content\":\"{t}\"}}}}]}}\n\n");
        let mut events = d.push(chunk("[smile] 안").as_bytes());
        events.extend(d.push(chunk("녕!").as_bytes()));
        events.extend(d.push(b"data: [DONE]\n\ndata: {\"ignored\": true}\n\n"));
        assert!(d.is_done());
        assert_eq!(
            events,
            [Ok(StreamEvent::Delta("[smile] 안".into())), Ok(StreamEvent::Delta("녕!".into())), Ok(StreamEvent::Done)]
        );
        let mut d = StreamDecoder::new();
        let events = d.push(b"data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\nevent: error\ndata: overloaded\n\ndata: [DONE]\n\n");
        assert_eq!(events, [Ok(StreamEvent::Delta("a".into())), Err(LlmError::Stream("overloaded".into()))]);
        assert!(d.is_done());
        let mut d = StreamDecoder::new();
        assert!(matches!(d.push(b"data: {oops\n\n").as_slice(), [Err(LlmError::InvalidResponse(_))]));
    }

    #[test]
    fn keep_alives_and_other_events_are_skipped() {
        let delta = |t: &str| Ok(StreamEvent::Delta(t.into()));
        let mut d = StreamDecoder::new();
        let events = d.push(
            "\u{FEFF}data:\n\nevent: ping\ndata: ok\n\ndata: \n\nevent: message\ndata: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n"
                .as_bytes(),
        );
        assert_eq!(events, [delta("a")]);
        // A byte order mark before the first field.
        let mut d = StreamDecoder::new();
        let mut events = d.push(&"\u{FEFF}data: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\n".as_bytes()[..2]);
        events.extend(d.push(&"\u{FEFF}data: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\n".as_bytes()[2..]));
        assert_eq!(events, [delta("b")]);
    }

    #[test]
    fn a_refusal_with_no_answer_is_an_error() {
        let refusal = |t: &str| format!("data: {{\"choices\":[{{\"delta\":{{\"refusal\":\"{t}\"}}}}]}}\n\n");
        let mut d = StreamDecoder::new();
        let mut events = d.push(refusal("I can't ").as_bytes());
        events.extend(d.push(refusal("help with that.").as_bytes()));
        events.extend(d.push(b"data: [DONE]\n\n"));
        assert_eq!(events, [Err(LlmError::Refusal("I can't help with that.".into()))]);
        // Without [DONE], at the end of the body.
        let mut d = StreamDecoder::new();
        let mut events = d.push(refusal("no").as_bytes());
        events.extend(d.finish());
        assert_eq!(events, [Err(LlmError::Refusal("no".into()))]);
    }

    #[test]
    fn error_events_quote_the_message_with_the_key_masked() {
        let mut d = StreamDecoder::new().with_api_key(Some(ApiKey::new("sk-secret-1")));
        let events = d.push(b"event: error\ndata: {\"error\":{\"message\":\"bad key sk-secret-1\"}}\n\n");
        assert_eq!(events, [Err(LlmError::Stream("bad key ***".into()))]);
    }
}

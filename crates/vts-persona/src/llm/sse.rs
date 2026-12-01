//! An incremental server-sent events parser (the subset chat completion
//! streams use): `data:` and `event:` fields, `:` comments, events ended by
//! a blank line, lines ended by `\n` or `\r\n`. Bytes may arrive split
//! anywhere, even inside a UTF-8 character.

use super::error::LlmError;
use super::wire::{StreamEvent, parse_stream_data};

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
/// out. Nothing is decoded after `[DONE]` or after an error.
#[derive(Debug, Default)]
pub struct StreamDecoder {
    sse: SseParser,
    done: bool,
}

impl StreamDecoder {
    pub fn new() -> Self {
        Self::default()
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
        self.decode(events)
    }

    fn decode(&mut self, events: Vec<SseEvent>) -> Vec<Result<StreamEvent, LlmError>> {
        let mut out = Vec::new();
        for event in events {
            if self.done {
                break;
            }
            if event.event.as_deref() == Some("error") {
                self.done = true;
                out.push(Err(LlmError::Stream(event.data)));
                break;
            }
            match parse_stream_data(&event.data) {
                Ok(parsed) => {
                    for e in parsed {
                        self.done |= e == StreamEvent::Done;
                        out.push(Ok(e));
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
}

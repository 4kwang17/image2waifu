//! A small HTTP/1.1 server for the app's own pages, on this machine only.
//!
//! It listens on the loopback address, takes `GET`, `HEAD` and `POST` with
//! a `Content-Length` body, and answers each connection on a thread of its
//! own: a few browser tabs are all it ever serves. A response is either
//! bytes or a stream written as it is produced (server-sent events: the
//! voice and the mouth of a talking character), which the common small
//! servers buffer. Everything a request may be is bounded here: the head
//! ([`MAX_HEAD`]), the body ([`MAX_BODY`]), the connections at once, and
//! how long a read or a write may stall. Who may ask is `guard`'s job.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::panic::{self, AssertUnwindSafe};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

/// The longest request line and headers together.
pub const MAX_HEAD: usize = 32 * 1024;

/// The largest body: a picture is a few MB, a spoken turn of a minute at
/// 48 kHz is 6 MB.
pub const MAX_BODY: usize = 64 << 20;

/// Connections served at once; more are told to come back.
const MAX_CONNECTIONS: usize = 64;

/// How long a read (the next request on a kept connection, the rest of a
/// body) or a write may stall before the connection is dropped.
const STALL: Duration = Duration::from_secs(30);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    Get,
    Head,
    Post,
}

/// A request, read whole.
#[derive(Debug, Clone, PartialEq)]
pub struct Request {
    pub method: Method,
    /// The path's segments, percent-decoded: `/c/ab12/layers` is
    /// `["c", "ab12", "layers"]`. None is empty, `.` or `..`, and none
    /// holds a slash, a backslash or a control character.
    pub path: Vec<String>,
    /// The query's pairs, decoded, in order.
    pub query: Vec<(String, String)>,
    /// Names in lower case.
    headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Request {
    /// A request made in code (tests, and the pages' own checks).
    pub fn new(method: Method, target: &str) -> Self {
        let (path, query) = parse_target(target).unwrap_or_default();
        Self { method, path, query, headers: Vec::new(), body: Vec::new() }
    }

    pub fn with_header(mut self, name: &str, value: &str) -> Self {
        self.headers.push((name.to_ascii_lowercase(), value.to_owned()));
        self
    }

    pub fn with_body(mut self, body: impl Into<Vec<u8>>) -> Self {
        self.body = body.into();
        self
    }

    /// The header `name` (lower case), when it was sent.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str())
    }

    /// The path's segments as string slices, for matching.
    pub fn segments(&self) -> Vec<&str> {
        self.path.iter().map(String::as_str).collect()
    }

    /// The query's value for `name`.
    pub fn query(&self, name: &str) -> Option<&str> {
        self.query.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str())
    }

    /// The body as a submitted form (`a=1&b=two+words`).
    pub fn form(&self) -> Form {
        Form(parse_pairs(&String::from_utf8_lossy(&self.body)))
    }

    /// The body as a form with files (`multipart/form-data`), when it is
    /// one and well formed.
    pub fn multipart(&self) -> Option<Vec<Part>> {
        let content_type = self.header("content-type")?;
        let (kind, parameters) = content_type.split_once(';')?;
        if !kind.trim().eq_ignore_ascii_case("multipart/form-data") {
            return None;
        }
        let boundary = parameters.split(';').find_map(|p| p.trim().strip_prefix("boundary="))?.trim_matches('"');
        if boundary.is_empty() || boundary.len() > 200 {
            return None;
        }
        parse_multipart(&self.body, boundary.as_bytes())
    }
}

/// One field of a form with files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Part {
    pub name: String,
    /// The file's name on the user's machine, for a file field. It is
    /// text from outside: never a path to open.
    pub file_name: Option<String>,
    pub bytes: Vec<u8>,
}

impl Part {
    /// The field's value as text, trimmed.
    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.bytes).trim().to_owned()
    }
}

/// The first field named `name`.
pub fn part<'a>(parts: &'a [Part], name: &str) -> Option<&'a Part> {
    parts.iter().find(|p| p.name == name)
}

fn find(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    haystack.get(from..)?.windows(needle.len()).position(|w| w == needle).map(|i| i + from)
}

fn parse_multipart(body: &[u8], boundary: &[u8]) -> Option<Vec<Part>> {
    let delimiter = [b"--", boundary].concat();
    let closing = [b"\r\n".as_slice(), &delimiter].concat();
    let mut parts = Vec::new();
    let mut at = find(body, &delimiter, 0)? + delimiter.len();
    loop {
        // After a delimiter: `--` ends the form, a line break starts a part.
        if body.get(at..at + 2)? == b"--" {
            return Some(parts);
        }
        at = find(body, b"\r\n", at)? + 2;
        let head_end = find(body, b"\r\n\r\n", at)?;
        let head = std::str::from_utf8(&body[at..head_end]).ok()?;
        let content = head_end + 4;
        let end = find(body, &closing, content)?;
        let disposition = head
            .split("\r\n")
            .find_map(|line| {
                line.split_once(':').filter(|(n, _)| n.trim().eq_ignore_ascii_case("content-disposition"))
            })?
            .1;
        let parameter = |key: &str| {
            disposition.split(';').find_map(|p| {
                let value = p.trim().strip_prefix(key)?.strip_prefix('=')?;
                Some(value.trim_matches('"').to_owned())
            })
        };
        if parts.len() >= 200 {
            return None;
        }
        parts.push(Part {
            name: parameter("name")?,
            file_name: parameter("filename"),
            bytes: body[content..end].to_vec(),
        });
        at = end + closing.len();
    }
}

/// A submitted form's fields, in order.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Form(pub Vec<(String, String)>);

impl Form {
    /// The first value of `name`.
    pub fn get(&self, name: &str) -> Option<&str> {
        self.0.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str())
    }

    /// The first value of `name`, trimmed; empty when it was not sent.
    pub fn text(&self, name: &str) -> &str {
        self.get(name).unwrap_or_default().trim()
    }

    /// Every value of `name`, in order.
    pub fn all(&self, name: &str) -> Vec<&str> {
        self.0.iter().filter(|(n, _)| n == name).map(|(_, v)| v.as_str()).collect()
    }
}

/// What a stream writes to: each write goes out at once.
pub type StreamFn = Box<dyn FnOnce(&mut dyn Write) -> io::Result<()> + Send>;

pub enum Body {
    Bytes(Vec<u8>),
    /// Written as it is produced; the connection closes when it returns.
    Stream(StreamFn),
}

pub struct Response {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Body,
}

impl std::fmt::Debug for Response {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let body = match &self.body {
            Body::Bytes(bytes) => format!("{} bytes", bytes.len()),
            Body::Stream(_) => "a stream".to_owned(),
        };
        f.debug_struct("Response")
            .field("status", &self.status)
            .field("headers", &self.headers)
            .field("body", &body)
            .finish()
    }
}

impl Response {
    pub fn new(status: u16, content_type: &str, body: impl Into<Vec<u8>>) -> Self {
        Self {
            status,
            headers: vec![("content-type".to_owned(), content_type.to_owned())],
            body: Body::Bytes(body.into()),
        }
    }

    pub fn html(body: impl Into<String>) -> Self {
        Self::new(200, "text/html; charset=utf-8", body.into())
    }

    pub fn text(status: u16, body: impl Into<String>) -> Self {
        Self::new(status, "text/plain; charset=utf-8", body.into())
    }

    pub fn json(value: &serde_json::Value) -> Self {
        Self::new(200, "application/json", value.to_string())
    }

    /// "See other": after a form is taken, the page to show.
    pub fn see(location: &str) -> Self {
        Self::new(303, "text/plain; charset=utf-8", "").header("location", location)
    }

    pub fn stream(content_type: &str, write: StreamFn) -> Self {
        Self {
            status: 200,
            headers: vec![("content-type".to_owned(), content_type.to_owned())],
            body: Body::Stream(write),
        }
    }

    /// Adds a header (replacing one of the same name).
    pub fn header(mut self, name: &str, value: &str) -> Self {
        let name = name.to_ascii_lowercase();
        self.headers.retain(|(n, _)| *n != name);
        self.headers.push((name, value.to_owned()));
        self
    }

    /// The header `name` (lower case).
    pub fn get_header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str())
    }

    /// The body, when it is bytes.
    pub fn bytes(&self) -> &[u8] {
        match &self.body {
            Body::Bytes(bytes) => bytes,
            Body::Stream(_) => &[],
        }
    }

    /// The body as text, when it is bytes (for tests and logs).
    pub fn body_text(&self) -> String {
        String::from_utf8_lossy(self.bytes()).into_owned()
    }
}

/// Why a request was not read: the status to answer with, and why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refused {
    pub status: u16,
    pub reason: &'static str,
}

fn refuse(status: u16, reason: &'static str) -> Refused {
    Refused { status, reason }
}

/// Reads one request. `Ok(None)`: the connection ended (or stalled) before
/// a request began. The flag is whether the client keeps the connection.
/// `interim` gets "100 Continue" when the client waits for it before
/// sending its body.
pub fn read_request(
    reader: &mut impl BufRead,
    interim: &mut impl Write,
    max_body: usize,
) -> Result<Option<(Request, bool)>, Refused> {
    let mut head = 0usize;
    let mut line = Vec::new();
    // Blank lines before the request line are allowed (RFC 9112 2.2).
    let request_line = loop {
        match read_line(reader, &mut line, &mut head) {
            Ok(false) | Err(LineError::Io) => return Ok(None),
            Err(LineError::TooLong) => return Err(refuse(431, "the request's head is too long")),
            Ok(true) if line.is_empty() => {}
            Ok(true) => {
                break String::from_utf8(line.clone()).map_err(|_| refuse(400, "the request line is not text"))?;
            }
        }
    };
    let mut parts = request_line.split(' ');
    let (Some(method), Some(target), Some(version), None) = (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(refuse(400, "the request line is not `METHOD /path HTTP/1.1`"));
    };
    let keeps_by_default = match version {
        "HTTP/1.1" => true,
        "HTTP/1.0" => false,
        _ => return Err(refuse(505, "only HTTP/1.x is spoken here")),
    };
    let method = match method {
        "GET" => Method::Get,
        "HEAD" => Method::Head,
        "POST" => Method::Post,
        _ => return Err(refuse(405, "only GET, HEAD and POST are taken")),
    };
    let (path, query) = parse_target(target).ok_or(refuse(400, "the path is not one this server reads"))?;

    let mut headers: Vec<(String, String)> = Vec::new();
    loop {
        match read_line(reader, &mut line, &mut head) {
            Ok(true) if line.is_empty() => break,
            Ok(true) => {}
            Ok(false) | Err(LineError::Io) => return Err(refuse(400, "the request ended inside its head")),
            Err(LineError::TooLong) => return Err(refuse(431, "the request's head is too long")),
        }
        let text = std::str::from_utf8(&line).map_err(|_| refuse(400, "a header is not text"))?;
        let (name, value) = text.split_once(':').ok_or(refuse(400, "a header has no colon"))?;
        // A name with spaces, or a line folded onto the last, is how one
        // server and another come to read different requests.
        if name.is_empty() || name.bytes().any(|b| b.is_ascii_whitespace() || b.is_ascii_control()) {
            return Err(refuse(400, "a header's name is malformed"));
        }
        let name = name.to_ascii_lowercase();
        let once = matches!(name.as_str(), "host" | "content-length" | "origin" | "transfer-encoding");
        if once && headers.iter().any(|(n, _)| *n == name) {
            return Err(refuse(400, "a header that must come once came twice"));
        }
        headers.push((name, value.trim().to_owned()));
        if headers.len() > 100 {
            return Err(refuse(431, "too many headers"));
        }
    }
    let header = |name: &str| headers.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str());
    if header("transfer-encoding").is_some() {
        return Err(refuse(501, "send the body with a Content-Length"));
    }
    let length = match header("content-length") {
        None => 0,
        Some(text) if !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit()) => {
            text.parse::<usize>().map_err(|_| refuse(413, "the body is too large"))?
        }
        Some(_) => return Err(refuse(400, "the Content-Length is not a number")),
    };
    if length > max_body {
        return Err(refuse(413, "the body is too large"));
    }
    let keep = match header("connection").map(str::to_ascii_lowercase).as_deref() {
        Some("close") => false,
        Some("keep-alive") => true,
        _ => keeps_by_default,
    };
    let mut body = vec![0u8; length];
    if length > 0 {
        if header("expect").is_some_and(|e| e.eq_ignore_ascii_case("100-continue")) {
            let _ = interim.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").and_then(|()| interim.flush());
        }
        reader.read_exact(&mut body).map_err(|_| refuse(400, "the body ended early"))?;
    }
    Ok(Some((Request { method, path, query, headers, body }, keep)))
}

enum LineError {
    Io,
    TooLong,
}

/// Reads a line into `line` without its end (`\r\n` or `\n`); `Ok(false)`
/// at the end of the stream. `head` counts the head's bytes so far.
fn read_line(reader: &mut impl BufRead, line: &mut Vec<u8>, head: &mut usize) -> Result<bool, LineError> {
    line.clear();
    let room = (MAX_HEAD + 1).saturating_sub(*head) as u64;
    let read = reader.by_ref().take(room).read_until(b'\n', line).map_err(|_| LineError::Io)?;
    *head += read;
    if read == 0 {
        return Ok(false);
    }
    if line.last() != Some(&b'\n') {
        // Cut by the limit, or the stream ended inside a line.
        return if *head > MAX_HEAD { Err(LineError::TooLong) } else { Ok(false) };
    }
    line.pop();
    if line.last() == Some(&b'\r') {
        line.pop();
    }
    Ok(true)
}

/// A target's path segments and its query's pairs, decoded.
type Target = (Vec<String>, Vec<(String, String)>);

/// A request target in origin form (`/path?query`), as segments and pairs.
fn parse_target(target: &str) -> Option<Target> {
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let rest = path.strip_prefix('/')?;
    let mut segments = Vec::new();
    if !rest.is_empty() {
        let rest = rest.strip_suffix('/').unwrap_or(rest);
        for raw in rest.split('/') {
            let segment = String::from_utf8(percent_decode(raw, false)?).ok()?;
            let unsafe_char = |c: char| c == '/' || c == '\\' || c.is_control();
            if segment.is_empty() || segment == "." || segment == ".." || segment.contains(unsafe_char) {
                return None;
            }
            segments.push(segment);
        }
    }
    Some((segments, parse_pairs(query)))
}

/// `a=1&b=two+words` as pairs; text that is not UTF-8 is replaced, not
/// refused (a form field is shown back, never trusted).
fn parse_pairs(text: &str) -> Vec<(String, String)> {
    let decode = |part: &str| {
        let bytes = percent_decode(part, true).unwrap_or_else(|| part.as_bytes().to_vec());
        String::from_utf8_lossy(&bytes).into_owned()
    };
    text.split('&')
        .filter(|pair| !pair.is_empty())
        .map(|pair| {
            let (name, value) = pair.split_once('=').unwrap_or((pair, ""));
            (decode(name), decode(value))
        })
        .collect()
}

/// `%41` → `A`; with `plus`, `+` → a space (forms). `None` for a `%` that
/// is not followed by two hex digits.
fn percent_decode(text: &str, plus: bool) -> Option<Vec<u8>> {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' => {
                let hex = bytes.get(i + 1..i + 3)?;
                let digit = |b: u8| (b as char).to_digit(16);
                out.push((digit(hex[0])? * 16 + digit(hex[1])?) as u8);
                i += 3;
            }
            b'+' if plus => {
                out.push(b' ');
                i += 1;
            }
            byte => {
                out.push(byte);
                i += 1;
            }
        }
    }
    Some(out)
}

/// Text for a URL's path segment or query value: everything but letters,
/// digits and `-._~` percent-encoded.
pub fn encode(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        303 => "See Other",
        304 => "Not Modified",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        413 => "Content Too Large",
        422 => "Unprocessable Content",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        505 => "HTTP Version Not Supported",
        _ => "",
    }
}

/// Writes `response`; returns whether the connection can take another
/// request.
pub fn write_response(out: &mut impl Write, response: Response, keep: bool, head_only: bool) -> io::Result<bool> {
    let mut head = format!("HTTP/1.1 {} {}\r\n", response.status, reason(response.status));
    for (name, value) in &response.headers {
        // A line break in a value would start a header of the writer's own.
        let value: String = value.chars().filter(|c| !c.is_control()).collect();
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    match response.body {
        Body::Bytes(bytes) => {
            head.push_str(&format!(
                "content-length: {}\r\nconnection: {}\r\n\r\n",
                bytes.len(),
                if keep { "keep-alive" } else { "close" }
            ));
            out.write_all(head.as_bytes())?;
            if !head_only {
                out.write_all(&bytes)?;
            }
            out.flush()?;
            Ok(keep)
        }
        Body::Stream(write) => {
            head.push_str("connection: close\r\n\r\n");
            out.write_all(head.as_bytes())?;
            out.flush()?;
            if !head_only {
                write(out)?;
                out.flush()?;
            }
            Ok(false)
        }
    }
}

/// What answers requests.
pub type Handler = Arc<dyn Fn(Request) -> Response + Send + Sync>;

/// The listening server.
pub struct Server {
    listener: TcpListener,
    stop: Arc<AtomicBool>,
}

/// Stops a running [`Server`] from another thread.
#[derive(Clone)]
pub struct Stopper {
    stop: Arc<AtomicBool>,
    address: SocketAddr,
}

impl Stopper {
    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        // Wakes the accept loop so it sees the flag.
        let _ = TcpStream::connect_timeout(&self.address, Duration::from_secs(1));
    }
}

impl Server {
    /// Listens on this machine's loopback address only (`127.0.0.1`), on
    /// `port` (0: any free one).
    pub fn bind(port: u16) -> io::Result<Self> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port))?;
        Ok(Self { listener, stop: Arc::new(AtomicBool::new(false)) })
    }

    pub fn address(&self) -> io::Result<SocketAddr> {
        self.listener.local_addr()
    }

    pub fn stopper(&self) -> io::Result<Stopper> {
        Ok(Stopper { stop: self.stop.clone(), address: self.address()? })
    }

    /// Serves until stopped: each connection on a thread of its own.
    pub fn run(self, handler: Handler) {
        let open = Arc::new(AtomicUsize::new(0));
        for stream in self.listener.incoming() {
            if self.stop.load(Ordering::SeqCst) {
                break;
            }
            let Ok(stream) = stream else { continue };
            if open.load(Ordering::SeqCst) >= MAX_CONNECTIONS {
                let mut stream = stream;
                let _ = stream.set_write_timeout(Some(Duration::from_secs(1)));
                let _ = write_response(&mut stream, Response::text(503, "busy: try again"), false, false);
                continue;
            }
            open.fetch_add(1, Ordering::SeqCst);
            let (handler, counter) = (handler.clone(), open.clone());
            let spawned = std::thread::Builder::new().name("vts-web connection".into()).spawn(move || {
                serve_connection(stream, &handler);
                counter.fetch_sub(1, Ordering::SeqCst);
            });
            if spawned.is_err() {
                open.fetch_sub(1, Ordering::SeqCst);
            }
        }
    }
}

fn serve_connection(stream: TcpStream, handler: &Handler) {
    let _ = stream.set_read_timeout(Some(STALL));
    let _ = stream.set_write_timeout(Some(STALL));
    let _ = stream.set_nodelay(true);
    let Ok(read_half) = stream.try_clone() else { return };
    let mut reader = BufReader::new(read_half);
    let mut writer = stream;
    loop {
        match read_request(&mut reader, &mut writer, MAX_BODY) {
            Ok(None) => break,
            Ok(Some((request, keep))) => {
                let head_only = request.method == Method::Head;
                // A page that panics is that request's error, not the app's end.
                let response = panic::catch_unwind(AssertUnwindSafe(|| handler(request)))
                    .unwrap_or_else(|_| Response::text(500, "this page failed: see the terminal the app runs in"));
                match write_response(&mut writer, response, keep, head_only) {
                    Ok(true) => {}
                    Ok(false) | Err(_) => break,
                }
            }
            Err(refused) => {
                let _ = write_response(&mut writer, Response::text(refused.status, refused.reason), false, false);
                break;
            }
        }
    }
    let _ = writer.shutdown(Shutdown::Both);
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn a_form_with_a_file_is_read_part_by_part() {
        let body = b"--XyZ\r\nContent-Disposition: form-data; name=\"name\"\r\n\r\n \xeb\xa3\xa8\xeb\x82\x98 \r\n--XyZ\r\n\
            Content-Disposition: form-data; name=\"picture\"; filename=\"../a b.png\"\r\nContent-Type: image/png\r\n\r\n\
            \x89PNG\r\n--Xy\r\n\x00\r\n--XyZ--\r\n";
        let request = Request::new(Method::Post, "/characters")
            .with_header("Content-Type", "multipart/form-data; boundary=XyZ")
            .with_body(body.to_vec());
        let parts = request.multipart().unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(part(&parts, "name").unwrap().text(), "루나");
        let picture = part(&parts, "picture").unwrap();
        assert_eq!(picture.file_name.as_deref(), Some("../a b.png"));
        assert_eq!(picture.bytes, b"\x89PNG\r\n--Xy\r\n\x00", "bytes that only look like a boundary stay");
        assert!(part(&parts, "other").is_none());
        // Not a form with files, and one cut short.
        assert!(Request::new(Method::Post, "/x").with_body(body.to_vec()).multipart().is_none());
        let cut = Request::new(Method::Post, "/x")
            .with_header("content-type", "multipart/form-data; boundary=XyZ")
            .with_body(body[..body.len() - 9].to_vec());
        assert!(cut.multipart().is_none());
    }

    fn read(text: &str) -> Result<Option<(Request, bool)>, Refused> {
        read_request(&mut Cursor::new(text.as_bytes().to_vec()), &mut Vec::new(), 1024)
    }

    #[test]
    fn a_request_is_read_with_its_path_query_headers_and_body() {
        let text = "POST /c/ab12/persona/save?step=2&note=a%20b+c HTTP/1.1\r\nHost: 127.0.0.1:3939\r\nContent-Length: 14\r\n\r\nname=%EB%A3%A8";
        let (request, keep) = read(text).unwrap().unwrap();
        assert!(keep);
        assert_eq!(request.method, Method::Post);
        assert_eq!(request.segments(), ["c", "ab12", "persona", "save"]);
        assert_eq!(request.query("note"), Some("a b c"));
        assert_eq!(request.header("host"), Some("127.0.0.1:3939"));
        assert_eq!(request.form().get("name"), Some("\u{b8e8}"), "a Korean name, percent-encoded as UTF-8");
        assert_eq!(read("GET / HTTP/1.1\r\nConnection: close\r\n\r\n").unwrap().unwrap().0.segments(), [""; 0]);
        assert!(!read("GET / HTTP/1.0\r\n\r\n").unwrap().unwrap().1, "HTTP/1.0 closes");
        assert_eq!(read("").unwrap(), None, "a connection that ends before a request is not an error");
    }

    #[test]
    fn a_path_cannot_climb_or_hide_a_separator() {
        for target in ["/c/../etc", "/c/%2e%2e/x", "/c/a%2Fb", "/c/a%5Cb", "/c//x", "/c/%00", "/c/%zz", "c/x", "/./x"] {
            let refused = read(&format!("GET {target} HTTP/1.1\r\n\r\n")).unwrap_err();
            assert_eq!(refused.status, 400, "{target}");
        }
        let (request, _) = read("GET /c/%EB%A3%A8%EB%82%98/ HTTP/1.1\r\n\r\n").unwrap().unwrap();
        assert_eq!(request.segments(), ["c", "\u{b8e8}\u{b098}"], "decoded, the trailing slash dropped");
    }

    #[test]
    fn what_a_request_may_be_is_bounded() {
        assert_eq!(read("DELETE / HTTP/1.1\r\n\r\n").unwrap_err().status, 405);
        assert_eq!(read("GET / HTTP/2\r\n\r\n").unwrap_err().status, 505);
        assert_eq!(read("POST / HTTP/1.1\r\nContent-Length: 1025\r\n\r\n").unwrap_err().status, 413);
        assert_eq!(read("POST / HTTP/1.1\r\nContent-Length: 99999999999999999999999\r\n\r\n").unwrap_err().status, 413);
        assert_eq!(read("POST / HTTP/1.1\r\nContent-Length: -1\r\n\r\n").unwrap_err().status, 400);
        assert_eq!(read("POST / HTTP/1.1\r\nContent-Length: 5\r\n\r\nabc").unwrap_err().status, 400);
        assert_eq!(read("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n").unwrap_err().status, 501);
        assert_eq!(read("GET / HTTP/1.1\r\nHost: a\r\nHost: b\r\n\r\n").unwrap_err().status, 400);
        assert_eq!(read("GET / HTTP/1.1\r\nHost : a\r\n\r\n").unwrap_err().status, 400);
        assert_eq!(read("GET / HTTP/1.1\r\n folded\r\n\r\n").unwrap_err().status, 400);
        let long = format!("GET / HTTP/1.1\r\nX: {}\r\n\r\n", "a".repeat(MAX_HEAD));
        assert_eq!(read(&long).unwrap_err().status, 431);
        let many: String = (0..101).map(|i| format!("X-{i}: 1\r\n")).collect();
        assert_eq!(read(&format!("GET / HTTP/1.1\r\n{many}\r\n")).unwrap_err().status, 431);
    }

    #[test]
    fn a_client_that_waits_is_told_to_send_its_body() {
        let text = "POST /x HTTP/1.1\r\nContent-Length: 2\r\nExpect: 100-continue\r\n\r\nhi";
        let mut interim = Vec::new();
        let (request, _) =
            read_request(&mut Cursor::new(text.as_bytes().to_vec()), &mut interim, 1024).unwrap().unwrap();
        assert_eq!(request.body, b"hi");
        assert_eq!(interim, b"HTTP/1.1 100 Continue\r\n\r\n");
    }

    #[test]
    fn a_response_is_written_with_its_length_and_no_smuggled_header() {
        let mut out = Vec::new();
        let response = Response::html("<p>hi</p>").header("X-Note", "a\r\nSet-Cookie: x");
        assert!(write_response(&mut out, response, true, false).unwrap());
        let text = String::from_utf8(out).unwrap();
        assert!(text.starts_with("HTTP/1.1 200 OK\r\ncontent-type: text/html; charset=utf-8\r\n"), "{text}");
        assert!(text.contains("x-note: aSet-Cookie: x\r\n"), "{text}");
        assert!(text.ends_with("content-length: 9\r\nconnection: keep-alive\r\n\r\n<p>hi</p>"), "{text}");

        let mut out = Vec::new();
        assert!(!write_response(&mut out, Response::see("/c/ab12"), false, true).unwrap());
        let text = String::from_utf8(out).unwrap();
        assert!(text.starts_with("HTTP/1.1 303 See Other\r\n") && text.contains("location: /c/ab12\r\n"), "{text}");

        let mut out = Vec::new();
        let stream = Response::stream("text/event-stream", Box::new(|out| out.write_all(b"data: 1\n\n")));
        assert!(!write_response(&mut out, stream, true, false).unwrap(), "a stream ends its connection");
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("connection: close\r\n\r\ndata: 1\n\n") && !text.contains("content-length"), "{text}");
    }

    #[test]
    fn urls_are_encoded_and_decoded() {
        assert_eq!(encode("a b/\u{b8e8}.png"), "a%20b%2F%EB%A3%A8.png");
        assert_eq!(percent_decode(&encode("a b/\u{b8e8}.png"), false).unwrap(), "a b/\u{b8e8}.png".as_bytes());
        let form = Request::new(Method::Post, "/").with_body("a=1&a=2&b=x%26y&c").form();
        assert_eq!(
            (form.all("a"), form.text("b"), form.get("c"), form.get("d")),
            (vec!["1", "2"], "x&y", Some(""), None)
        );
    }

    /// The whole server over a real socket: two requests on one
    /// connection, a page that panics, and a stream.
    #[test]
    fn the_server_answers_over_a_socket() {
        let server = Server::bind(0).unwrap();
        let (address, stopper) = (server.address().unwrap(), server.stopper().unwrap());
        assert!(address.ip().is_loopback());
        let handler: Handler = Arc::new(|request: Request| match request.segments().as_slice() {
            ["hello"] => Response::text(200, format!("hello {}", String::from_utf8_lossy(&request.body))),
            ["panic"] => panic!("a page that fails"),
            ["events"] => Response::stream(
                "text/event-stream",
                Box::new(|out| {
                    for i in 0..3 {
                        out.write_all(format!("data: {i}\n\n").as_bytes())?;
                    }
                    Ok(())
                }),
            ),
            _ => Response::text(404, "no such page"),
        });
        let thread = std::thread::spawn(move || server.run(handler));

        let mut stream = TcpStream::connect(address).unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        stream.write_all(b"POST /hello HTTP/1.1\r\nContent-Length: 5\r\n\r\nworldGET /nope HTTP/1.1\r\nConnection: close\r\n\r\n").unwrap();
        let mut answer = String::new();
        stream.read_to_string(&mut answer).unwrap();
        assert!(answer.contains("HTTP/1.1 200 OK") && answer.contains("\r\n\r\nhello world"), "{answer}");
        assert!(answer.contains("HTTP/1.1 404 Not Found") && answer.ends_with("no such page"), "{answer}");

        let ask = |path: &str| {
            let mut stream = TcpStream::connect(address).unwrap();
            stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            stream.write_all(format!("GET {path} HTTP/1.1\r\nConnection: close\r\n\r\n").as_bytes()).unwrap();
            let mut answer = String::new();
            let _ = stream.read_to_string(&mut answer);
            answer
        };
        // The panic's message goes to stderr; the next request is served.
        let hook = panic::take_hook();
        panic::set_hook(Box::new(|_| {}));
        let failed = ask("/panic");
        panic::set_hook(hook);
        assert!(failed.starts_with("HTTP/1.1 500 "), "{failed}");
        assert!(ask("/events").ends_with("data: 0\n\ndata: 1\n\ndata: 2\n\n"));
        assert!(ask("/c/../x").starts_with("HTTP/1.1 400 "));

        stopper.stop();
        thread.join().unwrap();
    }
}

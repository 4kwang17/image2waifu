//! The blocking native transport (ureq with rustls).

use std::time::Duration;

use super::client::{Client, HttpResponse, Transport, TransportError};
use super::types::Endpoint;
use super::wire::{HttpRequest, Method};

/// How long the transport waits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Timeouts {
    /// Opening the connection.
    pub connect: Duration,
    /// A whole non-streamed exchange. A local model reading a picture on a
    /// CPU can take minutes.
    pub request: Duration,
    /// Silence between two reads of a stream, including the wait for the
    /// first token.
    pub stream_idle: Duration,
}

impl Default for Timeouts {
    fn default() -> Self {
        Self {
            connect: Duration::from_secs(10),
            request: Duration::from_secs(600),
            stream_idle: Duration::from_secs(120),
        }
    }
}

/// Sends requests with ureq. Plain HTTP for local servers, HTTPS (rustls,
/// Mozilla's roots) for cloud ones.
pub struct UreqTransport {
    plain: ureq::Agent,
    stream: ureq::Agent,
}

impl UreqTransport {
    pub fn new(timeouts: Timeouts) -> Self {
        let agent = |global: Option<Duration>, per_read: Option<Duration>| {
            ureq::Agent::config_builder()
                .http_status_as_error(false)
                .user_agent("vtuber-studio")
                .timeout_connect(Some(timeouts.connect))
                .timeout_global(global)
                .timeout_per_read(per_read)
                .build()
                .new_agent()
        };
        Self { plain: agent(Some(timeouts.request), None), stream: agent(None, Some(timeouts.stream_idle)) }
    }
}

impl Default for UreqTransport {
    fn default() -> Self {
        Self::new(Timeouts::default())
    }
}

impl Transport for UreqTransport {
    fn send(&self, request: &HttpRequest) -> Result<HttpResponse, TransportError> {
        let agent = if request.stream { &self.stream } else { &self.plain };
        let result = match request.method {
            Method::Get => {
                let mut builder = agent.get(&request.url);
                for (k, v) in &request.headers {
                    builder = builder.header(k, v);
                }
                builder.call()
            }
            Method::Post => {
                let mut builder = agent.post(&request.url);
                for (k, v) in &request.headers {
                    builder = builder.header(k, v);
                }
                builder.send(&request.body[..])
            }
        };
        let response = result.map_err(transport_error)?;
        let status = response.status().as_u16();
        let headers = response
            .headers()
            .iter()
            .filter_map(|(k, v)| Some((k.as_str().to_owned(), v.to_str().ok()?.to_owned())))
            .collect();
        let body = response.into_body().into_reader();
        Ok(HttpResponse { status, headers, body: Box::new(body) })
    }
}

fn transport_error(e: ureq::Error) -> TransportError {
    match e {
        ureq::Error::Timeout(t) => TransportError::Timeout(t.to_string()),
        ureq::Error::HostNotFound | ureq::Error::ConnectionFailed => TransportError::Connect(e.to_string()),
        ureq::Error::Io(io) => match io.kind() {
            std::io::ErrorKind::TimedOut => TransportError::Timeout(io.to_string()),
            std::io::ErrorKind::ConnectionRefused | std::io::ErrorKind::ConnectionReset => {
                TransportError::Connect(io.to_string())
            }
            _ => TransportError::Other(io.to_string()),
        },
        other => TransportError::Other(other.to_string()),
    }
}

impl Client<UreqTransport> {
    /// A client with the native transport and default timeouts.
    pub fn new(endpoint: Endpoint) -> Self {
        Self::with_transport(endpoint, UreqTransport::default())
    }
}

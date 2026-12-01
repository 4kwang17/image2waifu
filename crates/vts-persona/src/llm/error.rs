//! Why an LLM call failed, in words a user can act on.

/// An LLM call failure. Messages quoted from the server have the API key
/// masked.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum LlmError {
    #[error("authentication failed (HTTP {status}): {message}; check the API key")]
    Auth { status: u16, message: String },
    #[error("unknown model {model:?}: {message}{}", available_hint(available))]
    ModelNotFound { model: String, message: String, available: Vec<String> },
    #[error("nothing answers at {url} ({message}); check the base URL, which usually ends in /v1")]
    EndpointNotFound { url: String, message: String },
    #[error(
        "model {model:?} cannot read images ({message}); pick a vision model such as Qwen2.5-VL, Gemma 3 or GPT-4o"
    )]
    NoVision { model: String, message: String },
    #[error("the conversation is longer than the model's context: {message}")]
    ContextTooLong { message: String },
    #[error("rate limited (HTTP 429) after {attempts} attempts: {message}")]
    RateLimited { attempts: u32, message: String },
    #[error("server error (HTTP {status}) after {attempts} attempts: {message}")]
    Server { status: u16, attempts: u32, message: String },
    /// The server does not take the requested `response_format`; structured
    /// calls fall back to a looser format.
    #[error("the server rejected the response format (HTTP {status}): {message}")]
    ResponseFormatRejected { status: u16, message: String },
    #[error("the server rejected the request (HTTP {status}): {message}")]
    BadRequest { status: u16, message: String },
    #[error("cannot connect to {url}: {message}")]
    Connect { url: String, message: String },
    #[error("timed out: {0}")]
    Timeout(String),
    #[error("cannot build the request: {0}")]
    InvalidRequest(String),
    #[error("invalid response: {0}")]
    InvalidResponse(String),
    #[error("the stream failed: {0}")]
    Stream(String),
    #[error("the model refused: {0}")]
    Refusal(String),
    /// A structured call got text with no JSON object in it, in every
    /// format the server takes. `text` is the last reply.
    #[error("the model did not return a JSON object: {message}")]
    NoJson { message: String, text: String },
}

fn available_hint(available: &[String]) -> String {
    if available.is_empty() {
        return String::new();
    }
    let shown: Vec<&str> = available.iter().take(12).map(String::as_str).collect();
    let more = if available.len() > shown.len() {
        format!(" and {} more", available.len() - shown.len())
    } else {
        String::new()
    };
    format!("; the server offers: {}{more}", shown.join(", "))
}

impl LlmError {
    /// Worth sending again after a pause: rate limits and server errors.
    pub fn is_retryable(&self) -> bool {
        match self {
            LlmError::RateLimited { .. } => true,
            LlmError::Server { status, .. } => !matches!(status, 501 | 505),
            _ => false,
        }
    }

    pub(crate) fn with_attempts(self, n: u32) -> Self {
        match self {
            LlmError::RateLimited { message, .. } => LlmError::RateLimited { attempts: n, message },
            LlmError::Server { status, message, .. } => LlmError::Server { status, attempts: n, message },
            other => other,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages() {
        let e = LlmError::ModelNotFound {
            model: "llava".into(),
            message: "not found".into(),
            available: vec!["a".into(), "b".into()],
        };
        assert_eq!(e.to_string(), "unknown model \"llava\": not found; the server offers: a, b");
        let many = LlmError::ModelNotFound {
            model: "x".into(),
            message: "m".into(),
            available: (0..15).map(|i| i.to_string()).collect(),
        };
        assert!(many.to_string().ends_with("10, 11 and 3 more"), "{many}");
        assert!(LlmError::Server { status: 503, attempts: 1, message: String::new() }.is_retryable());
        assert!(!LlmError::Server { status: 501, attempts: 1, message: String::new() }.is_retryable());
        assert!(!LlmError::Auth { status: 401, message: String::new() }.is_retryable());
        let e = LlmError::RateLimited { attempts: 1, message: "m".into() }.with_attempts(4);
        assert_eq!(e.to_string(), "rate limited (HTTP 429) after 4 attempts: m");
    }
}

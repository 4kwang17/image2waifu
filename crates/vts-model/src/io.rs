use std::fs;
use std::path::Path;

use serde::Deserialize;
use serde_json::Value;

use crate::{FORMAT, Issue, Model, ModelError, VERSION, ValidationError};

impl Model {
    /// Parses and validates a model from JSON text.
    pub fn from_json(text: &str) -> Result<Self, ModelError> {
        Self::parse(&mut serde_json::Deserializer::from_str(text), text.as_bytes())
    }

    /// Parses and validates a model from JSON bytes, e.g. a fetched file.
    pub fn from_slice(bytes: &[u8]) -> Result<Self, ModelError> {
        Self::parse(&mut serde_json::Deserializer::from_slice(bytes), bytes)
    }

    /// `de` reads `bytes`.
    fn parse<'de, R: serde_json::de::Read<'de>>(
        de: &mut serde_json::Deserializer<R>,
        bytes: &[u8],
    ) -> Result<Self, ModelError> {
        let model: Model = serde_path_to_error::deserialize(&mut *de).map_err(|e| {
            header_error(bytes).unwrap_or_else(|| {
                let path = e.path().to_string();
                ModelError::Parse(if path == "." { e.inner().to_string() } else { format!("{path}: {}", e.inner()) })
            })
        })?;
        de.end().map_err(|e| ModelError::Parse(e.to_string()))?;
        model.validate()?;
        Ok(model)
    }

    /// Validates the model and writes it as compact JSON.
    pub fn to_json(&self) -> Result<String, ModelError> {
        self.validate()?;
        serde_json::to_string(self).map_err(ModelError::Serialize)
    }

    /// Reads and validates a model file.
    pub fn load(path: &Path) -> Result<Self, ModelError> {
        let bytes = fs::read(path).map_err(|source| ModelError::Io { path: path.to_owned(), source })?;
        Self::from_slice(&bytes)
    }

    /// Validates the model and writes it to `path`.
    pub fn save(&self, path: &Path) -> Result<(), ModelError> {
        let json = self.to_json()?;
        fs::write(path, json).map_err(|source| ModelError::Io { path: path.to_owned(), source })
    }
}

/// For a document that failed the strict parse: the format or version error,
/// when it says it is another format or a version this build does not read.
///
/// The strict parse rejects unknown fields, so without this a newer version's
/// new fields, or a foreign file's whole schema, would surface as a
/// confusing unknown-field error. Only the two header fields are read here
/// (everything else is skipped); a version that is not an unsigned integer
/// is left to the strict parse's type error.
fn header_error(bytes: &[u8]) -> Option<ModelError> {
    #[derive(Deserialize)]
    struct Header {
        format: Option<Value>,
        version: Option<Value>,
    }
    let header: Header = serde_json::from_slice(bytes).ok()?;
    let issue = |path: &str, message: String| {
        let issues = vec![Issue { path: path.to_owned(), message }];
        Some(ModelError::Invalid(ValidationError::from_issues(issues)?))
    };
    match header.format {
        Some(Value::String(format)) if format == FORMAT => {}
        Some(other) => return issue("format", format!("expected {FORMAT:?}, found {other}")),
        None => return issue("format", format!("missing; expected {FORMAT:?} (not a vts-model file)")),
    }
    match header.version.as_ref().and_then(Value::as_u64) {
        Some(version) if version != u64::from(VERSION) => {
            issue("version", format!("unsupported version {version} (this build reads version {VERSION})"))
        }
        _ => None,
    }
}

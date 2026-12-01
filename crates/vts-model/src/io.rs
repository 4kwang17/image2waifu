use std::fs;
use std::path::Path;

use crate::{Model, ModelError};

impl Model {
    /// Parses and validates a model from JSON text.
    pub fn from_json(text: &str) -> Result<Self, ModelError> {
        Self::parse(&mut serde_json::Deserializer::from_str(text))
    }

    /// Parses and validates a model from JSON bytes, e.g. a fetched file.
    pub fn from_slice(bytes: &[u8]) -> Result<Self, ModelError> {
        Self::parse(&mut serde_json::Deserializer::from_slice(bytes))
    }

    fn parse<'de, R: serde_json::de::Read<'de>>(de: &mut serde_json::Deserializer<R>) -> Result<Self, ModelError> {
        let model: Model = serde_path_to_error::deserialize(&mut *de).map_err(|e| {
            let path = e.path().to_string();
            ModelError::Parse(if path == "." { e.inner().to_string() } else { format!("{path}: {}", e.inner()) })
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

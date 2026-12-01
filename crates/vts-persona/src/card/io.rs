//! Reading and writing cards as JSON.

use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::Value;

use super::validate::{Issue, ValidationError};
use super::{Card, FORMAT, VERSION};

/// Why a card cannot be read or written.
#[derive(Debug, thiserror::Error)]
pub enum CardError {
    #[error("cannot access {}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    /// The JSON does not match the schema; the message starts with the path
    /// of the offending value, e.g. `speech_ko.level: unknown variant ...`.
    #[error("{0}")]
    Parse(String),
    #[error("cannot serialize the card")]
    Serialize(#[source] serde_json::Error),
    #[error(transparent)]
    Invalid(#[from] ValidationError),
}

impl Card {
    /// Parses and validates a card.
    pub fn from_json(text: &str) -> Result<Self, CardError> {
        Self::from_slice(text.as_bytes())
    }

    /// Parses and validates a card from JSON bytes, e.g. a fetched file.
    pub fn from_slice(bytes: &[u8]) -> Result<Self, CardError> {
        let card =
            parse(&mut serde_json::Deserializer::from_slice(bytes)).map_err(|e| header_error(bytes).unwrap_or(e))?;
        card.validate()?;
        Ok(card)
    }

    /// Parses a card from a JSON value without validating it.
    pub fn from_value_unchecked(value: Value) -> Result<Self, CardError> {
        let card: Card = serde_path_to_error::deserialize(value).map_err(path_error)?;
        Ok(card)
    }

    /// Parses a card that may break the card's rules (a draft that stayed
    /// invalid, to finish by hand or refine): the format, the version and
    /// the shape are checked, the rules are not ([`Card::issues`] lists
    /// them).
    pub fn from_slice_unchecked(bytes: &[u8]) -> Result<Self, CardError> {
        let card =
            parse(&mut serde_json::Deserializer::from_slice(bytes)).map_err(|e| header_error(bytes).unwrap_or(e))?;
        if let Some(e) = ValidationError::from_issues(
            card.issues().into_iter().filter(|i| i.path == "format" || i.path == "version").collect(),
        ) {
            return Err(e.into());
        }
        Ok(card)
    }

    /// Reads a card file without checking the card's rules
    /// ([`Card::from_slice_unchecked`]).
    pub fn load_unchecked(path: &Path) -> Result<Self, CardError> {
        let bytes = fs::read(path).map_err(|source| CardError::Io { path: path.to_owned(), source })?;
        Self::from_slice_unchecked(&bytes)
    }

    /// Writes the card to `path` as indented JSON whether or not it keeps
    /// the card's rules (an unfinished card being fixed). [`Card::save`]
    /// is the one for finished cards.
    pub fn save_unchecked(&self, path: &Path) -> Result<(), CardError> {
        let mut json = serde_json::to_string_pretty(self).map_err(CardError::Serialize)?;
        json.push('\n');
        fs::write(path, json).map_err(|source| CardError::Io { path: path.to_owned(), source })
    }

    /// Validates the card and writes it as indented JSON (cards are meant to
    /// be read and edited by people).
    pub fn to_json(&self) -> Result<String, CardError> {
        self.validate()?;
        serde_json::to_string_pretty(self).map_err(CardError::Serialize)
    }

    /// Reads and validates a card file.
    pub fn load(path: &Path) -> Result<Self, CardError> {
        let bytes = fs::read(path).map_err(|source| CardError::Io { path: path.to_owned(), source })?;
        Self::from_slice(&bytes)
    }

    /// Validates the card and writes it to `path`.
    pub fn save(&self, path: &Path) -> Result<(), CardError> {
        let mut json = self.to_json()?;
        json.push('\n');
        fs::write(path, json).map_err(|source| CardError::Io { path: path.to_owned(), source })
    }
}

fn parse<'de, R: serde_json::de::Read<'de>>(de: &mut serde_json::Deserializer<R>) -> Result<Card, CardError> {
    let card: Card = serde_path_to_error::deserialize(&mut *de).map_err(path_error)?;
    de.end().map_err(|e| CardError::Parse(e.to_string()))?;
    Ok(card)
}

fn path_error<E: std::fmt::Display>(e: serde_path_to_error::Error<E>) -> CardError {
    let path = e.path().to_string();
    CardError::Parse(if path == "." { e.inner().to_string() } else { format!("{path}: {}", e.inner()) })
}

/// For a document that failed the strict parse: the format or version error,
/// when it says it is another format or a version this build does not read,
/// so a newer card's new fields do not surface as unknown-field errors.
fn header_error(bytes: &[u8]) -> Option<CardError> {
    #[derive(Deserialize)]
    struct Header {
        format: Option<Value>,
        version: Option<Value>,
    }
    let header: Header = serde_json::from_slice(bytes).ok()?;
    let issue = |path: &str, message: String| {
        Some(CardError::Invalid(ValidationError::from_issues(vec![Issue::new(path, message)])?))
    };
    match header.format {
        Some(Value::String(format)) if format == FORMAT => {}
        Some(other) => return issue("format", format!("expected {FORMAT:?}, found {other}")),
        None => return issue("format", format!("missing; expected {FORMAT:?} (not a character card)")),
    }
    match header.version.as_ref().and_then(Value::as_u64) {
        Some(version) if version != u64::from(VERSION) => {
            issue("version", format!("unsupported version {version} (this build reads version {VERSION})"))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::tests::sample;

    #[test]
    fn round_trip() {
        let card = sample();
        let json = card.to_json().unwrap();
        assert_eq!(Card::from_json(&json).unwrap(), card);
    }

    #[test]
    fn schema_errors_name_the_path() {
        let mut value = serde_json::to_value(sample()).unwrap();
        value["speech_ko"]["level"] = "formal".into();
        let err = Card::from_json(&value.to_string()).unwrap_err().to_string();
        assert!(err.starts_with("speech_ko.level: unknown variant `formal`"), "{err}");

        let mut value = serde_json::to_value(sample()).unwrap();
        value["voice"]["accent"] = "none".into();
        let err = Card::from_json(&value.to_string()).unwrap_err().to_string();
        assert!(err.starts_with("voice.accent: unknown field `accent`"), "{err}");
    }

    #[test]
    fn cards_written_before_laugh_still_read() {
        let mut value = serde_json::to_value(sample()).unwrap();
        value["expressions"].as_object_mut().unwrap().remove("laugh");
        assert_eq!(Card::from_json(&value.to_string()).unwrap().expressions.laugh, "");
    }

    #[test]
    fn header_errors_come_first() {
        let mut value = serde_json::to_value(sample()).unwrap();
        value["version"] = 2.into();
        value["new_field"] = true.into();
        let err = Card::from_json(&value.to_string()).unwrap_err().to_string();
        assert_eq!(err, "version: unsupported version 2 (this build reads version 1)");

        let err = Card::from_json(r#"{"format": "vts-model", "version": 1}"#).unwrap_err().to_string();
        assert_eq!(err, r#"format: expected "vts-persona", found "vts-model""#);
        let err = Card::from_json(r#"{"name": "x"}"#).unwrap_err().to_string();
        assert!(err.starts_with("format: missing"), "{err}");
    }

    #[test]
    fn unfinished_cards_read_and_write_unchecked() {
        let dir = std::env::temp_dir().join(format!("vts-persona-io-unchecked-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("card.invalid.json");
        let mut card = sample();
        card.name.ko = "Lumi".into();
        assert!(card.save(&path).is_err());
        card.save_unchecked(&path).unwrap();
        assert!(Card::load(&path).is_err());
        let back = Card::load_unchecked(&path).unwrap();
        assert_eq!(back, card);
        assert_eq!(back.issues()[0].path, "name.ko");
        // The header still counts.
        let mut value = serde_json::to_value(&card).unwrap();
        value["version"] = 2.into();
        let err = Card::from_slice_unchecked(value.to_string().as_bytes()).unwrap_err().to_string();
        assert!(err.starts_with("version: unsupported version 2"), "{err}");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn save_and_load() {
        let dir = std::env::temp_dir().join(format!("vts-persona-io-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("card.persona.json");
        let card = sample();
        card.save(&path).unwrap();
        assert_eq!(Card::load(&path).unwrap(), card);
        let missing = Card::load(&dir.join("missing.json")).unwrap_err();
        assert!(matches!(missing, CardError::Io { .. }));
        fs::remove_dir_all(&dir).unwrap();
    }
}

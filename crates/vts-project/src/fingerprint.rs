//! Fingerprints: SHA-256 digests of a stage's files, which tell whether
//! what a stage was built from has changed since.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};

/// A SHA-256 digest, written as 64 lowercase hex digits.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Fingerprint([u8; 32]);

/// A stage's fingerprints by output name ([`crate::output`]).
pub type Fingerprints = BTreeMap<String, Fingerprint>;

impl Fingerprint {
    /// The digest of `bytes`.
    pub fn of(bytes: &[u8]) -> Self {
        Self(Sha256::digest(bytes).into())
    }

    /// The digest of named parts (several files as one output), in the order
    /// given. Each name and part is length-prefixed, so moving bytes from one
    /// part to the next, or renaming a part, changes the digest.
    pub fn of_parts<'a>(parts: impl IntoIterator<Item = (&'a str, &'a [u8])>) -> Self {
        let mut hasher = Sha256::new();
        for (name, bytes) in parts {
            for field in [name.as_bytes(), bytes] {
                hasher.update((field.len() as u64).to_le_bytes());
                hasher.update(field);
            }
        }
        Self(hasher.finalize().into())
    }

    /// The first `n` hex digits (at most 64), for display.
    pub fn short(&self, n: usize) -> String {
        let mut hex = self.to_string();
        hex.truncate(n.min(64));
        hex
    }
}

impl fmt::Display for Fingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in self.0 {
            write!(f, "{byte:02x}")?;
        }
        Ok(())
    }
}

impl fmt::Debug for Fingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Fingerprint({})", self.short(12))
    }
}

impl std::str::FromStr for Fingerprint {
    type Err = String;

    /// 64 hex digits, either case.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let bytes = s.as_bytes();
        if bytes.len() != 64 {
            return Err(format!("a fingerprint has 64 hex digits, not {}", bytes.len()));
        }
        let digit = |c: u8| match c {
            b'0'..=b'9' => Ok(c - b'0'),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            b'A'..=b'F' => Ok(c - b'A' + 10),
            _ => Err(format!("{:?} is not a hex digit", char::from(c))),
        };
        let mut out = [0; 32];
        for (i, [high, low]) in bytes.as_chunks::<2>().0.iter().enumerate() {
            out[i] = (digit(*high)? << 4) | digit(*low)?;
        }
        Ok(Self(out))
    }
}

impl Serialize for Fingerprint {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for Fingerprint {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        text.parse().map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digests_match_sha256() {
        assert_eq!(
            Fingerprint::of(b"abc").to_string(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(Fingerprint::of(b"abc").short(8), "ba7816bf");
    }

    #[test]
    fn parts_are_framed() {
        let ab_c = Fingerprint::of_parts([("x", b"ab".as_slice()), ("y", b"c".as_slice())]);
        let a_bc = Fingerprint::of_parts([("x", b"a".as_slice()), ("y", b"bc".as_slice())]);
        let renamed = Fingerprint::of_parts([("x", b"ab".as_slice()), ("z", b"c".as_slice())]);
        assert_ne!(ab_c, a_bc);
        assert_ne!(ab_c, renamed);
        assert_eq!(ab_c, Fingerprint::of_parts([("x", b"ab".as_slice()), ("y", b"c".as_slice())]));
    }

    #[test]
    fn round_trips_through_text_and_json() {
        let fp = Fingerprint::of(b"layers");
        assert_eq!(fp.to_string().parse::<Fingerprint>(), Ok(fp));
        assert_eq!(fp.to_string().to_uppercase().parse::<Fingerprint>(), Ok(fp));
        let json = serde_json::to_string(&fp).unwrap();
        assert_eq!(json, format!("\"{fp}\""));
        assert_eq!(serde_json::from_str::<Fingerprint>(&json).unwrap(), fp);
        assert!("abc".parse::<Fingerprint>().is_err());
        assert!("g".repeat(64).parse::<Fingerprint>().unwrap_err().contains("not a hex digit"));
        assert!(serde_json::from_str::<Fingerprint>("\"12\"").is_err());
    }
}

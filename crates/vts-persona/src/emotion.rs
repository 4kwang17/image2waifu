//! The emotions a character shows, named after the rig's expression ids
//! (docs/design/rig.md, section 3.8).

use std::fmt;

use serde::{Deserialize, Serialize};

/// What the face shows. Every emotion but [`Emotion::Neutral`] is an
/// expression the auto-rigger builds; neutral means "no expression".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Emotion {
    Neutral,
    Smile,
    Laugh,
    Sad,
    Angry,
    Surprised,
    Shy,
    EyesClosed,
}

impl Emotion {
    /// Every emotion, neutral first.
    pub const ALL: [Emotion; 8] = [
        Emotion::Neutral,
        Emotion::Smile,
        Emotion::Laugh,
        Emotion::Sad,
        Emotion::Angry,
        Emotion::Surprised,
        Emotion::Shy,
        Emotion::EyesClosed,
    ];

    /// The tag and JSON name: `neutral`, `smile`, `eyes_closed`, ...
    pub fn as_str(self) -> &'static str {
        match self {
            Emotion::Neutral => "neutral",
            Emotion::Smile => "smile",
            Emotion::Laugh => "laugh",
            Emotion::Sad => "sad",
            Emotion::Angry => "angry",
            Emotion::Surprised => "surprised",
            Emotion::Shy => "shy",
            Emotion::EyesClosed => "eyes_closed",
        }
    }

    /// The rig expression to play (`Puppet::play_expression`), or `None` for
    /// neutral, which stops the expression (`Puppet::stop_expression`).
    pub fn expression_id(self) -> Option<&'static str> {
        match self {
            Emotion::Neutral => None,
            other => Some(other.as_str()),
        }
    }

    /// The emotion a rig expression id stands for.
    pub fn from_expression_id(id: &str) -> Option<Emotion> {
        Emotion::ALL.into_iter().find(|e| e.expression_id() == Some(id))
    }

    /// What to show instead when a model lacks this expression: a
    /// See-through model has no blush layer, so no `shy` (rig.md 3.8), and
    /// may lack the brows `sad` and `angry` rest on.
    pub fn fallback(self) -> Emotion {
        match self {
            Emotion::Shy | Emotion::Laugh => Emotion::Smile,
            _ => Emotion::Neutral,
        }
    }

    /// Reads a tag name as models write it: any case, spaces or hyphens for
    /// underscores, and common synonyms (`happy`, `blush`, `surprise`, ...).
    pub fn from_tag(name: &str) -> Option<Emotion> {
        let key: String =
            name.trim().chars().map(|c| if c == '-' || c == ' ' { '_' } else { c.to_ascii_lowercase() }).collect();
        Some(match key.as_str() {
            "neutral" | "normal" | "calm" | "default" | "idle" | "none" => Emotion::Neutral,
            "smile" | "smiling" | "happy" | "joy" | "glad" | "grin" | "pleased" => Emotion::Smile,
            "laugh" | "laughing" | "laughter" | "haha" | "giggle" | "excited" | "delighted" => Emotion::Laugh,
            "sad" | "sadness" | "cry" | "crying" | "upset" | "lonely" | "disappointed" => Emotion::Sad,
            "angry" | "anger" | "mad" | "annoyed" | "pout" | "pouting" | "irritated" => Emotion::Angry,
            "surprised" | "surprise" | "shocked" | "shock" | "astonished" | "wow" => Emotion::Surprised,
            "shy" | "blush" | "blushing" | "embarrassed" | "flustered" | "bashful" => Emotion::Shy,
            "eyes_closed" | "eyesclosed" | "closed_eyes" | "close_eyes" | "relaxed" | "sleepy" | "content" => {
                Emotion::EyesClosed
            }
            _ => return None,
        })
    }
}

impl fmt::Display for Emotion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_round_trip() {
        for e in Emotion::ALL {
            assert_eq!(Emotion::from_tag(e.as_str()), Some(e));
            let json = serde_json::to_string(&e).unwrap();
            assert_eq!(json, format!("\"{e}\""));
            assert_eq!(serde_json::from_str::<Emotion>(&json).unwrap(), e);
        }
    }

    #[test]
    fn aliases_and_case() {
        assert_eq!(Emotion::from_tag("Happy"), Some(Emotion::Smile));
        assert_eq!(Emotion::from_tag("Laughing"), Some(Emotion::Laugh));
        assert_eq!(Emotion::Laugh.fallback(), Emotion::Smile);
        assert_eq!(Emotion::from_tag(" BLUSH "), Some(Emotion::Shy));
        assert_eq!(Emotion::from_tag("eyes-closed"), Some(Emotion::EyesClosed));
        assert_eq!(Emotion::from_tag("eyes closed"), Some(Emotion::EyesClosed));
        assert_eq!(Emotion::from_tag("dance"), None);
    }

    /// The tags name exactly the expressions the auto-rigger builds: the
    /// ids in the table of docs/design/rig.md, section 3.8, the contract
    /// `vts_rig::profile::EXPRESSIONS` follows. (Read from the document so
    /// this crate's tests do not build the rigger.)
    #[test]
    fn expression_ids_are_the_rigs() {
        let rig_md = include_str!("../../../docs/design/rig.md");
        let section = rig_md.split("### 3.8 Expressions").nth(1).expect("rig.md 3.8");
        let section = section.split("\n### ").next().unwrap();
        let rig: Vec<&str> =
            section.lines().filter_map(|l| l.strip_prefix("| `")).filter_map(|l| l.split('`').next()).collect();
        let ours: Vec<&str> = Emotion::ALL.iter().filter_map(|e| e.expression_id()).collect();
        assert_eq!(ours, rig);
        for id in rig {
            assert_eq!(Emotion::from_expression_id(id).and_then(Emotion::expression_id), Some(id));
        }
        assert_eq!(Emotion::from_expression_id("wink"), None);
    }
}

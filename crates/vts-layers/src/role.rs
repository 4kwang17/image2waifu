use std::fmt;
use std::str::FromStr;

/// The side of the character a part belongs to.
///
/// `Left` is the character's own left, which appears on the viewer's RIGHT
/// (larger x on the canvas).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Side {
    Left,
    Right,
}

impl Side {
    pub const BOTH: [Side; 2] = [Side::Left, Side::Right];

    fn suffix(self) -> &'static str {
        match self {
            Side::Left => "L",
            Side::Right => "R",
        }
    }
}

/// What a layer is.
///
/// The variant order is the paint order, back to front, so a
/// `BTreeMap<Role, _>` iterates in the order the parts are drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Role {
    /// Hair behind the head.
    HairBack,
    /// Torso, neck and clothing.
    Body,
    /// A hanging arm, drawn over the body.
    Arm(Side),
    /// The head's skin, drawn without eyes, brows, nose or mouth.
    Face,
    /// A cheek blush.
    Blush(Side),
    /// The nose, drawn apart from the face so it can lead the head turn.
    Nose,
    /// A closed mouth.
    Mouth,
    /// The eye white (sclera). The iris is clipped to it.
    Eye(Side),
    /// The iris and pupil, which follow the gaze.
    Iris(Side),
    /// The lower lash line, which folds onto the lid's crease with the eye
    /// white on a blink.
    LashLower(Side),
    /// The upper lash line, which folds down on a blink.
    Lash(Side),
    /// An eyebrow.
    Brow(Side),
    /// Glasses: drawn over the eyes and the brows and under the hair, they
    /// ride the head's turn in front of the eyes and ignore blinks.
    Eyewear,
    /// A lock of hair hanging beside the face, rooted under the bangs.
    HairSide(Side),
    /// Bangs and the hair over the forehead.
    HairFront,
}

impl Role {
    /// Roles a layer set needs before it can be rigged.
    pub const REQUIRED: [Role; 4] = [Role::Face, Role::Eye(Side::Left), Role::Eye(Side::Right), Role::Mouth];

    /// The side this role belongs to, if it is one of a pair.
    pub fn side(self) -> Option<Side> {
        match self {
            Role::Arm(s)
            | Role::Blush(s)
            | Role::Eye(s)
            | Role::Iris(s)
            | Role::LashLower(s)
            | Role::Lash(s)
            | Role::Brow(s)
            | Role::HairSide(s) => Some(s),
            _ => None,
        }
    }

    fn base(self) -> &'static str {
        match self {
            Role::HairBack => "hair_back",
            Role::Body => "body",
            Role::Arm(_) => "arm",
            Role::Face => "face",
            Role::Blush(_) => "blush",
            Role::Nose => "nose",
            Role::Mouth => "mouth",
            Role::Eye(_) => "eye",
            Role::Iris(_) => "iris",
            Role::LashLower(_) => "lash_lower",
            Role::Lash(_) => "lash",
            Role::Brow(_) => "brow",
            Role::Eyewear => "eyewear",
            Role::HairSide(_) => "hair_side",
            Role::HairFront => "hair_front",
        }
    }
}

impl fmt::Display for Role {
    /// The file stem: `face`, `eye_L`, `hair_side_R`, ...
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.side() {
            Some(side) => write!(f, "{}_{}", self.base(), side.suffix()),
            None => f.write_str(self.base()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unknown layer role {0:?}")]
pub struct ParseRoleError(pub String);

impl FromStr for Role {
    type Err = ParseRoleError;

    /// Accepts the file stem, ignoring case and treating `-` and spaces as `_`:
    /// `eye_L`, `Eye-L` and `eye l` all parse as `Role::Eye(Side::Left)`.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let norm: String =
            s.trim().chars().map(|c| if c == '-' || c == ' ' { '_' } else { c.to_ascii_lowercase() }).collect();
        let (base, side) = match norm.rsplit_once('_') {
            Some((b, "l")) => (b, Some(Side::Left)),
            Some((b, "r")) => (b, Some(Side::Right)),
            _ => (norm.as_str(), None),
        };
        let role = match (base, side) {
            ("hair_back", None) => Role::HairBack,
            ("body", None) => Role::Body,
            ("face", None) => Role::Face,
            ("nose", None) => Role::Nose,
            ("mouth", None) => Role::Mouth,
            ("hair_front", None) => Role::HairFront,
            ("eyewear", None) => Role::Eyewear,
            ("arm", Some(s)) => Role::Arm(s),
            ("blush", Some(s)) => Role::Blush(s),
            ("eye", Some(s)) => Role::Eye(s),
            ("iris", Some(s)) => Role::Iris(s),
            ("lash_lower", Some(s)) => Role::LashLower(s),
            ("lash", Some(s)) => Role::Lash(s),
            ("brow", Some(s)) => Role::Brow(s),
            ("hair_side", Some(s)) => Role::HairSide(s),
            _ => return Err(ParseRoleError(s.to_owned())),
        };
        Ok(role)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_round_trip() {
        let all = [
            Role::HairBack,
            Role::Body,
            Role::Arm(Side::Left),
            Role::Face,
            Role::Blush(Side::Right),
            Role::Nose,
            Role::Mouth,
            Role::Eye(Side::Left),
            Role::Iris(Side::Right),
            Role::LashLower(Side::Left),
            Role::Lash(Side::Right),
            Role::Brow(Side::Left),
            Role::Eyewear,
            Role::HairSide(Side::Right),
            Role::HairFront,
        ];
        for role in all {
            assert_eq!(role.to_string().parse::<Role>(), Ok(role), "{role}");
        }
    }

    #[test]
    fn parsing_is_lenient_about_case_and_separators() {
        assert_eq!("Eye-L".parse(), Ok(Role::Eye(Side::Left)));
        assert_eq!("lash lower r".parse(), Ok(Role::LashLower(Side::Right)));
        assert_eq!("HAIR_FRONT".parse(), Ok(Role::HairFront));
    }

    #[test]
    fn rejects_unknown_and_unpaired_names() {
        assert!("eye".parse::<Role>().is_err());
        assert!("face_L".parse::<Role>().is_err());
        assert!("eyewear_L".parse::<Role>().is_err());
        assert!("preview".parse::<Role>().is_err());
    }

    #[test]
    fn variant_order_is_paint_order() {
        assert!(Role::HairBack < Role::Face);
        assert!(Role::Eye(Side::Left) < Role::Iris(Side::Left));
        assert!(Role::Iris(Side::Right) < Role::Lash(Side::Left));
        assert!(Role::Brow(Side::Right) < Role::HairFront);
        // Glasses over the eyes and the brows, under every hair layer.
        assert!(Role::Brow(Side::Right) < Role::Eyewear && Role::Lash(Side::Left) < Role::Eyewear);
        assert!(Role::Eyewear < Role::HairSide(Side::Left) && Role::Eyewear < Role::HairFront);
    }
}

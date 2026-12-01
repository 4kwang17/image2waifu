use std::fmt;
use std::path::PathBuf;

/// Why a model could not be read, written or used.
#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error("cannot access {}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    /// The JSON does not match the schema; the message starts with the path
    /// of the offending value, e.g. `parts[2].mesh.indices[5]: invalid type`.
    #[error("{0}")]
    Parse(String),
    #[error("cannot serialize the model")]
    Serialize(#[source] serde_json::Error),
    #[error("cannot encode or decode a PNG texture")]
    Png(#[source] image::ImageError),
    #[error(transparent)]
    Invalid(#[from] ValidationError),
}

/// One rule a model breaks, at a path such as `parts[3].mesh.indices[12]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Issue {
    pub path: String,
    pub message: String,
}

impl fmt::Display for Issue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.path, self.message)
    }
}

/// Every rule a model breaks, in document order. Never empty.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub struct ValidationError {
    issues: Vec<Issue>,
}

impl ValidationError {
    /// `None` when there are no issues.
    pub(crate) fn from_issues(issues: Vec<Issue>) -> Option<Self> {
        (!issues.is_empty()).then_some(Self { issues })
    }

    pub fn issues(&self) -> &[Issue] {
        &self.issues
    }

    /// The first issue.
    pub fn first(&self) -> &Issue {
        &self.issues[0]
    }
}

impl fmt::Display for ValidationError {
    /// The first issue, and how many more there are.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid model: {}", self.first())?;
        match self.issues.len() {
            1 => Ok(()),
            2 => write!(f, " (and 1 more issue)"),
            n => write!(f, " (and {} more issues)", n - 1),
        }
    }
}

use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fmt};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum RemeErrorCode {
    InvalidConfig,
    UnsupportedKind,
    InvalidState,
    LimitExceeded,
    Cancelled,
    EngineClosed,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemeError {
    pub code: RemeErrorCode,
    pub message: String,
    pub details: BTreeMap<String, String>,
}
impl RemeError {
    pub fn new(code: RemeErrorCode, message: impl Into<String>) -> Self {
        let message: String = message.into().chars().take(2048).collect();
        Self {
            code,
            message,
            details: BTreeMap::new(),
        }
    }
    pub fn config(message: impl Into<String>) -> Self {
        Self::new(RemeErrorCode::InvalidConfig, message)
    }
    pub fn state(message: impl Into<String>) -> Self {
        Self::new(RemeErrorCode::InvalidState, message)
    }
    pub fn limit(resource: &str) -> Self {
        let mut error = Self::new(
            RemeErrorCode::LimitExceeded,
            format!("ReMe {resource} limit exceeded"),
        );
        error.details.insert("resource".into(), resource.into());
        error
    }
}
impl fmt::Display for RemeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.code, self.message)
    }
}
impl std::error::Error for RemeError {}
pub type RemeResult<T> = Result<T, RemeError>;

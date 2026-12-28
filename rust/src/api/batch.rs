use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RemeStopScope {
    Input,
    Operation,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RemeEvent {
    Match {
        path: String,
        line_number: u64,
        text: String,
    },
    Context {
        path: String,
        line_number: u64,
        text: String,
    },
    Counts {
        lines: u64,
        words: u64,
        bytes: u64,
    },
    SearchFile {
        path: String,
        selected_lines: u64,
        matched_parts: u64,
    },
}
impl RemeEvent {
    pub fn byte_size(&self) -> usize {
        match self {
            Self::Match { path, text, .. } | Self::Context { path, text, .. } => {
                64 + path.len() + text.len()
            }
            Self::Counts { .. } => 64,
            Self::SearchFile { path, .. } => 56 + path.len(),
        }
    }
}
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemeBatch {
    pub consumed: usize,
    pub output: Vec<u8>,
    pub events: Vec<RemeEvent>,
    pub status: Option<i32>,
    pub busy: bool,
    pub done: bool,
    pub stop_scope: Option<RemeStopScope>,
}

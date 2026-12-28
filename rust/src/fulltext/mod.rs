//! Document-level full-text search. The caller owns storage, authorization and write ordering.
mod config;
mod index;
mod search;
mod snapshot;
mod tokenizer;

pub use config::{RemeIndexConfig, RemeIndexLimits, RemeTokenizer};
pub use index::{IndexUpdate, RemeIndex, RemeIndexStats};
pub use search::RemeIndexHit;

// The Python boundary checks the same byte limits before copying strings.
pub(crate) const MAX_KEY_BYTES: usize = 4128;
pub(crate) const MAX_STOPWORDS: usize = 32_768;
pub(crate) const MAX_STOPWORD_BYTES: usize = 4096;
pub(crate) const MAX_STOPWORD_LIST_BYTES: usize = 1024 * 1024;

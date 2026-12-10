//! Document-level full-text search. The caller owns storage, authorization and write ordering.
mod config;
mod index;
mod search;
mod snapshot;
mod tokenizer;

pub use config::{RemeIndexConfig, RemeIndexLimits, RemeTokenizer};
pub use index::{RemeIndex, RemeIndexStats};
pub use search::RemeIndexHit;

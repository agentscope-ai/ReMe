//! ReMe's in-memory computation engine. Storage and workflow ownership stay with the caller.
pub mod api;
#[cfg(feature = "python")]
mod bindings;
pub mod fulltext;
pub mod ops;
pub mod runtime;

pub use api::*;
pub use fulltext::{
    RemeIndex, RemeIndexConfig, RemeIndexHit, RemeIndexLimits, RemeIndexStats, RemeTokenizer,
};
pub use runtime::{RemeEngine, RemeStream};

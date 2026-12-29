//! ReMe's computation engine and workspace file tools.
pub mod api;
#[cfg(feature = "python")]
mod bindings;
pub mod fulltext;
pub mod ops;
pub mod runtime;
pub mod tools;
pub mod watcher;

pub use api::*;
pub use fulltext::{
    RemeIndex, RemeIndexConfig, RemeIndexHit, RemeIndexLimits, RemeIndexStats, RemeTokenizer,
};
pub use runtime::{RemeEngine, RemeStream};
pub use watcher::{RemeFileWatcher, RemeJsonlWatcher};

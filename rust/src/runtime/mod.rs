//! Stream lifecycle, shared accounting and bounded input/output infrastructure.

mod budget;
mod engine;
pub(crate) mod inputs;
pub(crate) mod line_buffer;
pub(crate) mod operation;
pub(crate) mod output;
mod stream;
pub(crate) use budget::*;
pub use engine::RemeEngine;
pub use stream::RemeStream;

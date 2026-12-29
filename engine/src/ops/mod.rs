//! In-memory operators; no file access, subprocesses or host callbacks.
mod awk;
mod codec;
mod diff;
mod digest;
pub(crate) mod filters;
pub(crate) mod format;
mod jq;
mod lines;
mod merge;
mod record_stream;
mod search;
mod sed;
mod sequence;
mod sort;
pub(crate) mod syntax;
use crate::{
    api::*,
    runtime::operation::{OperationContext, Operator},
};
macro_rules! define_dispatch {
    ($($variant:ident($config:ty) = $name:literal => $factory:expr),+ $(,)?) => {
        pub(crate) fn create(
            configuration: RemeOperationConfig,
            context: &mut OperationContext,
        ) -> RemeResult<Box<dyn Operator>> {
            match configuration { $(RemeOperationConfig::$variant(c) => ($factory)(c, context)),+ }
        }
    };
}
crate::api::config::operations!(define_dispatch);

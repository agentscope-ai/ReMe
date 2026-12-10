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
mod records;
mod search;
mod sed;
mod sequence;
mod sort;
pub(crate) mod syntax;
use crate::{
    api::*,
    runtime::operation::{OperationContext, Operator},
};
pub(crate) fn create(
    configuration: RemeOperationConfig,
    context: &mut OperationContext,
) -> RemeResult<Box<dyn Operator>> {
    use RemeOperationConfig as C;
    match configuration {
        C::Search(c) => search::create(c, context),
        C::LineSelect(c) => lines::range(c, context),
        C::Head(c) => lines::select(c, false, context),
        C::Tail(c) => lines::select(c, true, context),
        C::Wc(_) => Ok(Box::new(filters::Wc::default())),
        C::Cut(c) => filters::cut(c, context),
        C::Uniq(c) => filters::uniq(c, context),
        C::Tr(c) => filters::tr(c, context),
        C::Nl(c) => filters::nl(c, context),
        C::Digest(c) => Ok(digest::create(c)),
        C::Sort(c) => sort::create(c, context),
        C::Diff(c) => diff::create(c, context),
        C::Paste(c) => merge::paste(c, context),
        C::Comm(c) => merge::comm(c, context),
        C::Base64(c) => codec::base64(c, context),
        C::Hex(c) => codec::hex(c, context),
        C::Format(c) => format::create(c, context),
        C::Sequence(c) => sequence::create(c, context),
        C::Sed(c) => sed::create(c, context),
        C::Jq(c) => jq::create(c, context),
        C::Awk(c) => awk::create(c, context),
    }
}

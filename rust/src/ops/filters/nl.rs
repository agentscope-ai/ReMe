use super::super::record_stream::{RecordProcessor, RecordStream};
use crate::{
    api::{config::*, *},
    runtime::{
        OwnedBytes,
        line_buffer::content,
        operation::{OperationContext, Operator},
    },
};
struct NumberLines {
    configuration: RemeNlConfig,
    next: i64,
}
pub(crate) fn create(
    configuration: RemeNlConfig,
    context: &mut OperationContext,
) -> RemeResult<Box<dyn Operator>> {
    if configuration.width > context.limits.max_format_width
        || configuration.separator.0.len() > context.limits.max_record_bytes
    {
        return Err(RemeError::limit("nl format"));
    }
    let next = configuration.start;
    RecordStream::boxed(
        NumberLines {
            configuration,
            next,
        },
        context,
    )
}
impl RecordProcessor for NumberLines {
    fn record(&mut self, record: OwnedBytes, context: &mut OperationContext) -> RemeResult<()> {
        if matches!(self.configuration.number_mode, RemeNumberMode::All)
            || !content(&record.bytes).is_empty()
        {
            context.emit(
                format!("{:>width$}", self.next, width = self.configuration.width).as_bytes(),
            )?;
            context.emit(&self.configuration.separator.0)?;
            self.next = self
                .next
                .checked_add(self.configuration.increment)
                .ok_or_else(|| RemeError::limit("nl number"))?;
        } else {
            context.emit(&vec![b' '; self.configuration.width])?;
            context.emit(&self.configuration.separator.0)?;
        }
        context.emit(&record.bytes)
    }
}

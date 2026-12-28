use super::super::record_stream::{RecordProcessor, RecordStream};
use crate::{
    api::{config::*, *},
    runtime::{
        OwnedBytes,
        line_buffer::content,
        operation::{OperationContext, Operator},
    },
};
struct Uniq {
    configuration: RemeUniqConfig,
    previous: Option<OwnedBytes>,
    count: u64,
}
pub(crate) fn create(
    configuration: RemeUniqConfig,
    context: &mut OperationContext,
) -> RemeResult<Box<dyn Operator>> {
    RecordStream::boxed(
        Uniq {
            configuration,
            previous: None,
            count: 0,
        },
        context,
    )
}
impl Uniq {
    fn flush(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        if let Some(record) = self.previous.take()
            && (!self.configuration.only_duplicates || self.count > 1)
            && (!self.configuration.only_unique || self.count == 1)
        {
            if self.configuration.count {
                context.emit(format!("{:7} ", self.count).as_bytes())?
            }
            context.emit(&record.bytes)?;
        }
        self.count = 0;
        Ok(())
    }
}
impl RecordProcessor for Uniq {
    fn record(&mut self, record: OwnedBytes, context: &mut OperationContext) -> RemeResult<()> {
        if self
            .previous
            .as_ref()
            .is_some_and(|r| content(&r.bytes) == content(&record.bytes))
        {
            self.count = self
                .count
                .checked_add(1)
                .ok_or_else(|| RemeError::limit("uniq count"))?;
        } else {
            self.flush(context)?;
            self.previous = Some(record);
            self.count = 1;
        }
        Ok(())
    }
    fn finish(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        self.flush(context)
    }
}

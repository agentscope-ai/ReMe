use super::super::records::{RecordProcessor, RecordStream};
use crate::{
    api::{config::*, *},
    runtime::{
        OwnedBytes,
        operation::{OperationContext, Operator},
        records::content,
    },
};
struct Cut {
    configuration: RemeCutConfig,
}
pub(crate) fn create(
    configuration: RemeCutConfig,
    context: &mut OperationContext,
) -> RemeResult<Box<dyn Operator>> {
    if configuration.delimiter.0.len() != 1
        || configuration.ranges.is_empty()
        || configuration
            .ranges
            .iter()
            .any(|(start, end)| *start == 0 || end.is_some_and(|end| end < *start))
    {
        return Err(RemeError::config(
            "cut requires a single-byte delimiter and valid 1-based ranges",
        ));
    }
    RecordStream::boxed(Cut { configuration }, context)
}
impl RecordProcessor for Cut {
    fn record(&mut self, record: OwnedBytes, context: &mut OperationContext) -> RemeResult<()> {
        let bytes = content(&record.bytes);
        let delimiter = self.configuration.delimiter.0[0];
        if !bytes.contains(&delimiter) {
            if !self.configuration.suppress_undelimited {
                context.emit(&record.bytes)?
            }
            return Ok(());
        }
        let mut first = true;
        for (index, field) in bytes.split(|b| *b == delimiter).enumerate() {
            let position = index + 1;
            if self
                .configuration
                .ranges
                .iter()
                .any(|(start, end)| position >= *start && end.is_none_or(|e| position <= e))
            {
                if !first {
                    context.emit(&[delimiter])?
                }
                first = false;
                context.emit(field)?;
            }
        }
        if record.bytes.ends_with(b"\n") {
            context.emit(b"\n")?
        }
        Ok(())
    }
}

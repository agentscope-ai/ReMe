use super::super::record_stream::{RecordProcessor, RecordStream};
use crate::{
    api::{config::*, *},
    runtime::{
        OwnedBytes,
        line_buffer::content,
        operation::{OperationContext, Operator},
    },
};
struct Cut {
    configuration: RemeCutConfig,
}
pub(crate) fn create(
    mut configuration: RemeCutConfig,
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
    if configuration.characters && configuration.suppress_undelimited {
        return Err(RemeError::config("cut character mode does not accept -s"));
    }
    configuration
        .ranges
        .sort_unstable_by_key(|&(first, _)| first);
    RecordStream::boxed(Cut { configuration }, context)
}
impl RecordProcessor for Cut {
    fn record(&mut self, record: OwnedBytes, context: &mut OperationContext) -> RemeResult<()> {
        let bytes = content(&record.bytes);
        if self.configuration.characters {
            let text = std::str::from_utf8(bytes)
                .map_err(|_| RemeError::config("cut -c requires UTF-8 input"))?;
            let mut offsets = text.char_indices().map(|(offset, _)| offset).peekable();
            let mut position = 1;
            for &(first, last) in &self.configuration.ranges {
                // Consume each code point once, including overlapping ranges.
                while position < first && offsets.next().is_some() {
                    position += 1;
                }
                let Some(&start) = offsets.peek() else { break };
                while last.is_none_or(|end| position <= end) && offsets.next().is_some() {
                    position += 1;
                }
                let end = offsets.peek().copied().unwrap_or(bytes.len());
                context.emit(&bytes[start..end])?;
            }
            return context.emit(&record.bytes[bytes.len()..]);
        }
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

//! Shared LF-record driver for incremental text operations and EOF hooks.

use crate::{
    api::*,
    runtime::{
        OwnedBytes,
        operation::{OperationContext, Operator},
        records::Records,
    },
};
pub(crate) trait RecordProcessor: Send {
    fn record(&mut self, record: OwnedBytes, context: &mut OperationContext) -> RemeResult<()>;
    fn drain(&mut self, _context: &mut OperationContext) -> RemeResult<()> {
        Ok(())
    }
    fn busy(&self) -> bool {
        false
    }
    fn finish(&mut self, _context: &mut OperationContext) -> RemeResult<()> {
        Ok(())
    }
    fn begin_file(&mut self, _path: &str, _context: &mut OperationContext) -> RemeResult<()> {
        Err(RemeError::state(
            "logical files not supported for this operation",
        ))
    }
    fn end_file(&mut self, _context: &mut OperationContext) -> RemeResult<()> {
        Ok(())
    }
    fn status(&self) -> i32 {
        0
    }
}
pub(crate) struct RecordStream<P> {
    processor: P,
    records: Records,
    ending_file: bool,
    finishing: bool,
    finish_called: bool,
}
impl<P: RecordProcessor> RecordStream<P> {
    pub fn boxed(processor: P, context: &OperationContext) -> RemeResult<Box<dyn Operator>>
    where
        P: 'static,
    {
        Ok(Box::new(Self {
            processor,
            records: Records::new(&context.memory, context.limits.max_record_bytes)?,
            ending_file: false,
            finishing: false,
            finish_called: false,
        }))
    }
    fn eof(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        if context.stop_scope.is_none()
            && let Some(record) = self.records.eof(&context.memory)?
        {
            self.processor.record(record, context)?
        }
        Ok(())
    }
    fn advance(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        if self.processor.busy() {
            self.processor.drain(context)?
        }
        if !self.processor.busy() {
            if self.ending_file {
                self.ending_file = false;
                self.processor.end_file(context)?;
            }
            if self.finishing && !self.finish_called && !self.processor.busy() {
                self.finish_called = true;
                self.processor.finish(context)?;
            }
        }
        Ok(())
    }
}
impl<P: RecordProcessor> Operator for RecordStream<P> {
    fn feed(&mut self, input: &[u8], context: &mut OperationContext) -> RemeResult<usize> {
        let mut consumed = 0;
        while consumed < input.len()
            && !self.processor.busy()
            && context.stop_scope.is_none()
            && !context.output.at_capacity()
        {
            let (n, record) = self.records.accept(&input[consumed..], &context.memory)?;
            consumed += n;
            if let Some(record) = record {
                self.processor.record(record, context)?
            }
            if n == 0 {
                break;
            }
        }
        Ok(consumed)
    }
    fn drain(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        self.advance(context)
    }
    fn finish(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        self.eof(context)?;
        self.finishing = true;
        self.advance(context)
    }
    fn busy(&self) -> bool {
        self.processor.busy() || self.ending_file || (self.finishing && !self.finish_called)
    }
    fn begin_file(&mut self, path: &str, context: &mut OperationContext) -> RemeResult<()> {
        self.processor.begin_file(path, context)
    }
    fn end_file(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        self.eof(context)?;
        self.ending_file = true;
        self.advance(context)
    }
    fn status(&self) -> i32 {
        self.processor.status()
    }
}

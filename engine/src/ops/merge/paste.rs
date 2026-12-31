use super::inputs::Inputs;
use crate::{
    api::{config::*, *},
    runtime::{
        line_buffer::content,
        operation::{OperationContext, Operator},
    },
};
struct Paste {
    inputs: Inputs,
    configuration: RemePasteConfig,
    current: usize,
    first: bool,
    serial_records: usize,
}
pub(crate) fn create(
    configuration: RemePasteConfig,
    context: &mut OperationContext,
) -> RemeResult<Box<dyn Operator>> {
    if configuration.delimiters.0.is_empty() {
        return Err(RemeError::config("paste needs a delimiter sequence"));
    }
    Ok(Box::new(Paste {
        inputs: Inputs::new(configuration.input_count, context)?,
        configuration,
        current: 0,
        first: true,
        serial_records: 0,
    }))
}
impl Paste {
    fn flush(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        if self.configuration.serial {
            let input = &mut self.inputs.streams[self.current];
            if let Some(record) = input.ready.take() {
                if !self.first {
                    let delimiter = self.configuration.delimiters.0
                        [(self.serial_records - 1) % self.configuration.delimiters.0.len()];
                    if delimiter != 0 {
                        context.emit(&[delimiter])?
                    }
                }
                context.emit(content(&record.bytes))?;
                self.first = false;
                self.serial_records += 1;
            }
            if input.ended && input.ready.is_none() {
                context.emit(b"\n")?;
                self.current += 1;
                self.first = true;
                self.serial_records = 0;
            }
        } else if self.inputs.row_ready() {
            for (index, input) in self.inputs.streams.iter_mut().enumerate() {
                if index > 0 {
                    let delimiter = self.configuration.delimiters.0
                        [(index - 1) % self.configuration.delimiters.0.len()];
                    if delimiter != 0 {
                        context.emit(&[delimiter])?
                    }
                }
                if let Some(record) = input.ready.take() {
                    context.emit(content(&record.bytes))?
                }
            }
            context.emit(b"\n")?;
        }
        Ok(())
    }
}
impl Operator for Paste {
    fn input_count(&self) -> usize {
        self.inputs.streams.len()
    }
    fn wants(&self) -> Option<usize> {
        if self.configuration.serial {
            (self.current < self.inputs.streams.len()).then_some(self.current)
        } else {
            self.inputs.wants()
        }
    }
    fn busy(&self) -> bool {
        if self.configuration.serial {
            self.inputs
                .streams
                .get(self.current)
                .is_some_and(|i| i.ready.is_some() || i.ended)
        } else {
            self.inputs.row_ready()
        }
    }
    fn feed_input(
        &mut self,
        index: usize,
        bytes: &[u8],
        context: &mut OperationContext,
    ) -> RemeResult<usize> {
        if self.wants() != Some(index) {
            return Err(RemeError::state("feed the ReMe input requested by wants"));
        }
        self.inputs.feed(index, bytes, false, context)
    }
    fn end_input(&mut self, index: usize, _: &mut OperationContext) -> RemeResult<()> {
        if self.wants() != Some(index) {
            return Err(RemeError::state("end the ReMe input requested by wants"));
        }
        self.inputs.end(index, false)
    }
    fn drain(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        self.flush(context)
    }
    fn finish(&mut self, _: &mut OperationContext) -> RemeResult<()> {
        if !self.inputs.ended() {
            return Err(RemeError::state("paste inputs must end before finish"));
        }
        Ok(())
    }
}

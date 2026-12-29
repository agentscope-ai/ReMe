use super::inputs::Inputs;
use crate::{
    api::{config::*, *},
    runtime::{
        line_buffer::content,
        operation::{OperationContext, Operator},
    },
};
use std::cmp::Ordering;
struct Comm {
    inputs: Inputs,
    suppressed: [bool; 3],
}
pub(crate) fn create(
    configuration: RemeCommConfig,
    context: &mut OperationContext,
) -> RemeResult<Box<dyn Operator>> {
    if configuration
        .suppress_columns
        .iter()
        .any(|c| !(1..=3).contains(c))
    {
        return Err(RemeError::config("comm columns are 1, 2 or 3"));
    }
    let mut suppressed = [false; 3];
    for column in configuration.suppress_columns {
        suppressed[column - 1] = true
    }
    Ok(Box::new(Comm {
        inputs: Inputs::new(2, context)?,
        suppressed,
    }))
}
impl Operator for Comm {
    fn input_count(&self) -> usize {
        self.inputs.streams.len()
    }
    fn wants(&self) -> Option<usize> {
        self.inputs.wants()
    }
    fn busy(&self) -> bool {
        self.inputs.row_ready()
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
        self.inputs.feed(index, bytes, true, context)
    }
    fn end_input(&mut self, index: usize, _: &mut OperationContext) -> RemeResult<()> {
        if self.wants() != Some(index) {
            return Err(RemeError::state("end the ReMe input requested by wants"));
        }
        self.inputs.end(index, true)
    }
    fn drain(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        let left = self.inputs.streams[0].ready.as_ref();
        let right = self.inputs.streams[1].ready.as_ref();
        let order = match (left, right) {
            (Some(a), Some(b)) => content(&a.bytes).cmp(content(&b.bytes)),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => return Ok(()),
        };
        let (column, index) = match order {
            Ordering::Less => (0, 0),
            Ordering::Greater => (1, 1),
            Ordering::Equal => (2, 0),
        };
        if !self.suppressed[column] {
            for _ in 0..self.suppressed[..column].iter().filter(|s| !**s).count() {
                context.emit(b"\t")?
            }
            context.emit(content(
                &self.inputs.streams[index]
                    .ready
                    .as_ref()
                    .expect("ready")
                    .bytes,
            ))?;
            context.emit(b"\n")?;
        }
        match order {
            Ordering::Less => self.inputs.streams[0].ready = None,
            Ordering::Greater => self.inputs.streams[1].ready = None,
            Ordering::Equal => {
                self.inputs.streams[0].ready = None;
                self.inputs.streams[1].ready = None;
            }
        }
        Ok(())
    }
    fn finish(&mut self, _: &mut OperationContext) -> RemeResult<()> {
        if !self.inputs.ended() {
            return Err(RemeError::state("comm inputs must end before finish"));
        }
        Ok(())
    }
}

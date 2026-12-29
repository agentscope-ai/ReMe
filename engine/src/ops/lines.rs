//! Line selection and head/tail over bounded records or raw bytes.

use super::record_stream::{RecordProcessor, RecordStream};
use crate::{
    api::{config::*, *},
    runtime::{
        OwnedBytes,
        operation::{OperationContext, Operator},
    },
};
use std::collections::VecDeque;
struct Lines {
    start: u64,
    end: Option<u64>,
    line: u64,
    tail: Option<u64>,
    held: VecDeque<OwnedBytes>,
    flushing: bool,
}
pub(crate) fn range(
    configuration: RemeLineSelectConfig,
    context: &mut OperationContext,
) -> RemeResult<Box<dyn Operator>> {
    if configuration.start == 0
        || configuration
            .end
            .is_some_and(|end| end < configuration.start)
    {
        return Err(RemeError::config("invalid line range"));
    }
    RecordStream::boxed(
        Lines {
            start: configuration.start,
            end: configuration.end,
            line: 0,
            tail: None,
            held: VecDeque::new(),
            flushing: false,
        },
        context,
    )
}
pub(crate) fn select(
    configuration: RemeSelectConfig,
    tail: bool,
    context: &mut OperationContext,
) -> RemeResult<Box<dyn Operator>> {
    if configuration.from_start
        && (!tail || configuration.unit != RemeUnit::Lines || configuration.count == 0)
    {
        return Err(RemeError::config(
            "from_start requires positive tail line count",
        ));
    }
    if configuration.count == 0 {
        context.stop(RemeStopScope::Operation)
    }
    if configuration.unit == RemeUnit::Bytes {
        return Ok(Box::new(Bytes {
            remaining: configuration.count,
            tail,
            held: VecDeque::new(),
            size: 0,
            flushing: false,
        }));
    }
    if tail && !configuration.from_start {
        RecordStream::boxed(
            Lines {
                start: 1,
                end: None,
                line: 0,
                tail: Some(configuration.count),
                held: VecDeque::new(),
                flushing: false,
            },
            context,
        )
    } else {
        range(
            RemeLineSelectConfig {
                start: if tail { configuration.count } else { 1 },
                end: if tail {
                    None
                } else {
                    Some(configuration.count.max(1))
                },
            },
            context,
        )
    }
}
impl RecordProcessor for Lines {
    fn record(&mut self, record: OwnedBytes, context: &mut OperationContext) -> RemeResult<()> {
        self.line += 1;
        if let Some(count) = self.tail {
            self.held.push_back(record);
            while self.held.len() as u64 > count {
                self.held.pop_front();
            }
        } else {
            if self.line >= self.start && self.end.is_none_or(|end| self.line <= end) {
                context.emit(&record.bytes)?
            }
            if self.end.is_some_and(|end| self.line >= end) {
                context.stop(RemeStopScope::Operation)
            }
        }
        Ok(())
    }
    fn finish(&mut self, _: &mut OperationContext) -> RemeResult<()> {
        self.flushing = true;
        Ok(())
    }
    fn busy(&self) -> bool {
        self.flushing && !self.held.is_empty()
    }
    fn drain(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        if let Some(record) = self.held.pop_front() {
            context.emit(&record.bytes)?
        }
        Ok(())
    }
}
struct Bytes {
    remaining: u64,
    tail: bool,
    held: VecDeque<OwnedBytes>,
    size: u64,
    flushing: bool,
}
impl Operator for Bytes {
    fn feed(&mut self, input: &[u8], context: &mut OperationContext) -> RemeResult<usize> {
        if self.tail {
            if input.len() as u64 >= self.remaining {
                self.held.clear();
                self.size = 0;
                let start = input.len() - self.remaining as usize;
                if start < input.len() {
                    self.held
                        .push_back(OwnedBytes::copy(&input[start..], &context.memory)?);
                    self.size = self.remaining;
                }
                return Ok(input.len());
            }
            self.held
                .push_back(OwnedBytes::copy(input, &context.memory)?);
            self.size += input.len() as u64;
            while self.size > self.remaining {
                let extra = (self.size - self.remaining) as usize;
                let front = self.held.front_mut().expect("held bytes");
                if front.bytes.len() <= extra {
                    self.size -= front.bytes.len() as u64;
                    self.held.pop_front();
                } else {
                    front.bytes.drain(..extra);
                    self.size -= extra as u64;
                }
            }
            Ok(input.len())
        } else {
            let n = (self.remaining.min(input.len() as u64)) as usize;
            context.emit(&input[..n])?;
            self.remaining -= n as u64;
            if self.remaining == 0 {
                context.stop(RemeStopScope::Operation)
            }
            Ok(n)
        }
    }
    fn finish(&mut self, _: &mut OperationContext) -> RemeResult<()> {
        self.flushing = true;
        Ok(())
    }
    fn busy(&self) -> bool {
        self.flushing && !self.held.is_empty()
    }
    fn drain(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        if let Some(chunk) = self.held.pop_front() {
            context.emit(&chunk.bytes)?
        }
        Ok(())
    }
}

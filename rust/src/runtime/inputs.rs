use super::{MemoryLease, OwnedBytes, operation::OperationContext, records::Records};
use crate::api::*;
use std::sync::Arc;
pub(crate) struct Input {
    records: Records,
    pub ready: Option<Arc<OwnedBytes>>,
    pub previous: Option<Arc<OwnedBytes>>,
    pub ended: bool,
}
pub(crate) struct Inputs {
    pub streams: Vec<Input>,
    _lease: MemoryLease,
}
impl Inputs {
    pub fn new(count: usize, context: &OperationContext) -> RemeResult<Self> {
        if count == 0 || count > context.limits.max_multi_inputs {
            return Err(RemeError::config("invalid ReMe input count"));
        }
        let lease = context.memory.reserve(
            count
                .checked_mul(192)
                .ok_or_else(|| RemeError::limit("inputs"))?,
        )?;
        let streams = (0..count)
            .map(|_| {
                Ok(Input {
                    records: Records::new(&context.memory, context.limits.max_record_bytes)?,
                    ready: None,
                    previous: None,
                    ended: false,
                })
            })
            .collect::<RemeResult<_>>()?;
        Ok(Self {
            streams,
            _lease: lease,
        })
    }
    pub fn feed(
        &mut self,
        index: usize,
        bytes: &[u8],
        ordered: bool,
        context: &OperationContext,
    ) -> RemeResult<usize> {
        let input = self
            .streams
            .get_mut(index)
            .ok_or_else(|| RemeError::state("invalid ReMe input index"))?;
        if input.ended || input.ready.is_some() {
            return Err(RemeError::state("input ended or has an unconsumed record"));
        }
        let (n, record) = input.records.accept(bytes, &context.memory)?;
        if let Some(record) = record {
            Self::store(input, record, ordered)?
        }
        Ok(n)
    }
    pub fn end(
        &mut self,
        index: usize,
        ordered: bool,
        context: &OperationContext,
    ) -> RemeResult<()> {
        let input = self
            .streams
            .get_mut(index)
            .ok_or_else(|| RemeError::state("invalid ReMe input index"))?;
        if input.ended || input.ready.is_some() {
            return Err(RemeError::state("input ended or has an unconsumed record"));
        }
        if let Some(record) = input.records.eof(&context.memory)? {
            Self::store(input, record, ordered)?
        }
        input.ended = true;
        Ok(())
    }
    fn store(input: &mut Input, record: OwnedBytes, ordered: bool) -> RemeResult<()> {
        if ordered
            && input.previous.as_ref().is_some_and(|previous| {
                super::records::content(&previous.bytes) > super::records::content(&record.bytes)
            })
        {
            return Err(RemeError::config("comm input is not in C byte order"));
        }
        let record = Arc::new(record);
        if ordered {
            input.previous = Some(record.clone())
        }
        input.ready = Some(record);
        Ok(())
    }
    pub fn wants(&self) -> Option<usize> {
        self.streams
            .iter()
            .position(|input| !input.ended && input.ready.is_none())
    }
    pub fn row_ready(&self) -> bool {
        self.streams
            .iter()
            .all(|input| input.ready.is_some() || input.ended)
            && self.streams.iter().any(|input| input.ready.is_some())
    }
    pub fn ended(&self) -> bool {
        self.streams.iter().all(|i| i.ended && i.ready.is_none())
    }
}

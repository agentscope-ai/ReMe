use super::{MemoryAccount, MemoryLease, OwnedBytes};
use crate::api::{RemeError, RemeEvent, RemeResult};
use std::collections::VecDeque;

pub(crate) struct Output {
    chunks: VecDeque<(OwnedBytes, usize)>,
    events: VecDeque<(RemeEvent, MemoryLease)>,
    produced: usize,
    queued: usize,
    maximum: usize,
    batch_bytes: usize,
    memory: MemoryAccount,
}
impl Output {
    pub fn new(memory: MemoryAccount, maximum: usize, batch_bytes: usize) -> Self {
        Self {
            chunks: VecDeque::new(),
            events: VecDeque::new(),
            produced: 0,
            queued: 0,
            maximum,
            batch_bytes,
            memory,
        }
    }
    fn bill(&mut self, size: usize) -> RemeResult<()> {
        self.produced = self
            .produced
            .checked_add(size)
            .filter(|n| *n <= self.maximum)
            .ok_or_else(|| RemeError::limit("operation output"))?;
        Ok(())
    }
    pub fn emit(&mut self, bytes: &[u8]) -> RemeResult<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        self.bill(bytes.len())?;
        self.queued += bytes.len();
        if let Some((tail, 0)) = self.chunks.back_mut()
            && bytes.len() <= self.batch_bytes.saturating_sub(tail.bytes.len())
        {
            return tail.append(bytes);
        }
        self.chunks
            .push_back((OwnedBytes::copy(bytes, &self.memory)?, 0));
        Ok(())
    }
    pub fn event(&mut self, event: RemeEvent) -> RemeResult<()> {
        let size = event.byte_size();
        self.bill(size)?;
        // Queue storage and spare deque capacity belong to state accounting,
        // separately from the event payload charged to output and batch targets.
        let state_bytes = size
            .checked_add(2 * std::mem::size_of::<(RemeEvent, MemoryLease)>())
            .ok_or_else(|| RemeError::limit("event state"))?;
        let lease = self.memory.reserve(state_bytes)?;
        self.queued += size;
        self.events.push_back((event, lease));
        Ok(())
    }
    pub fn at_capacity(&self) -> bool {
        self.queued >= self.batch_bytes
    }
    pub fn pending(&self) -> bool {
        !self.chunks.is_empty() || !self.events.is_empty()
    }
    pub fn take(&mut self) -> (Vec<u8>, Vec<RemeEvent>) {
        let mut output = match self.chunks.front() {
            Some((first, 0)) if first.bytes.len() <= self.batch_bytes => {
                self.chunks.pop_front().expect("front chunk").0.bytes
            }
            _ => Vec::new(),
        };
        while output.len() < self.batch_bytes {
            let Some((chunk, offset)) = self.chunks.front_mut() else {
                break;
            };
            let n = (self.batch_bytes - output.len()).min(chunk.bytes.len() - *offset);
            output.extend_from_slice(&chunk.bytes[*offset..*offset + n]);
            *offset += n;
            if *offset == chunk.bytes.len() {
                self.chunks.pop_front();
            }
        }
        let mut remaining = self.batch_bytes - output.len();
        let mut events = Vec::new();
        while let Some((event, _)) = self.events.front() {
            let size = event.byte_size();
            // Events are indivisible native results, not serialized JSON bytes.
            // An event larger than the target gets its own batch; record,
            // operation-output and memory limits still apply.
            if size > remaining && (!output.is_empty() || !events.is_empty()) {
                break;
            }
            remaining = remaining.saturating_sub(size);
            if let Some((event, _lease)) = self.events.pop_front() {
                events.push(event);
            }
        }
        self.queued = self
            .queued
            .saturating_sub(output.len() + events.iter().map(RemeEvent::byte_size).sum::<usize>());
        (output, events)
    }
}

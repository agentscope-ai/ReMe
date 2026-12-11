use super::{
    ActiveStream, MemoryLease,
    operation::{OperationContext, Operator},
};
use crate::{api::*, ops};

// Keep resumable work inside Rust until the shared call budget or output target
// is reached. Simple operators consume one unit; VMs charge their actual work.
fn drain_pending(operator: &mut dyn Operator, context: &mut OperationContext) -> RemeResult<()> {
    while operator.busy() && context.work_left > 0 && !context.output.at_capacity() {
        let before = context.work_left;
        operator.drain(context)?;
        if context.work_left == before {
            context.spend_work(1);
        }
    }
    Ok(())
}

#[derive(PartialEq, Eq)]
enum Phase {
    Input,
    Finishing,
    Completed,
}
struct LiveStream {
    operator: Box<dyn Operator>,
    context: OperationContext,
    phase: Phase,
    file_open: bool,
    _base_state: MemoryLease,
    _configuration: MemoryLease,
    active: ActiveStream,
}
enum State {
    Open(Box<LiveStream>),
    Cancelled,
    Closed,
}
pub struct RemeStream {
    operation: RemeOperation,
    state: State,
}
impl LiveStream {
    fn ready(&self) -> RemeResult<()> {
        self.active.0.check()?;
        if self.phase == Phase::Completed {
            return Err(RemeError::state("ReMe stream already completed"));
        }
        Ok(())
    }
    fn not_busy(&self) -> RemeResult<()> {
        if self.operator.busy() || self.context.output.pending() {
            Err(RemeError::state(
                "drain pending ReMe work before supplying input",
            ))
        } else {
            Ok(())
        }
    }
    fn batch(&mut self, consumed: usize) -> RemeBatch {
        let (output, events) = self.context.output.take();
        let busy = self.operator.busy() || self.context.output.pending();
        let status = if self.phase == Phase::Finishing && !busy {
            self.phase = Phase::Completed;
            Some(self.operator.status())
        } else {
            None
        };
        let stop_scope = if status.is_some() {
            Some(RemeStopScope::Operation)
        } else {
            self.context.stop_scope
        };
        RemeBatch {
            consumed,
            output,
            events,
            status,
            busy,
            done: stop_scope.is_some(),
            stop_scope,
        }
    }
    fn input_length(&self, bytes: &[u8]) -> RemeResult<usize> {
        self.not_busy()?;
        if self.phase != Phase::Input {
            return Err(RemeError::state("ReMe input already ended"));
        }
        if bytes.len() > self.context.engine_limits.input_chunk_bytes {
            return Err(RemeError::limit("input chunk"));
        }
        Ok(bytes.len().min(self.context.engine_limits.work_per_step))
    }
}
impl RemeStream {
    pub(crate) fn new(
        configuration: RemeOperationConfig,
        mut context: OperationContext,
        active: ActiveStream,
        configuration_memory: MemoryLease,
    ) -> RemeResult<Self> {
        let base = context.memory.reserve(512)?;
        let operation = configuration.operation();
        let operator = ops::create(configuration, &mut context)?;
        Ok(Self {
            operation,
            state: State::Open(Box::new(LiveStream {
                operator,
                context,
                active,
                phase: Phase::Input,
                file_open: false,
                _base_state: base,
                _configuration: configuration_memory,
            })),
        })
    }
    pub fn operation(&self) -> RemeOperation {
        self.operation
    }
    fn live(&self) -> RemeResult<&LiveStream> {
        match &self.state {
            State::Open(live) => {
                live.ready()?;
                Ok(live)
            }
            State::Cancelled => Err(RemeError::new(
                RemeErrorCode::Cancelled,
                "ReMe stream was cancelled",
            )),
            State::Closed => Err(RemeError::state("ReMe stream is closed")),
        }
    }
    fn live_mut(&mut self) -> RemeResult<&mut LiveStream> {
        match &mut self.state {
            State::Open(live) => {
                live.ready()?;
                Ok(live)
            }
            State::Cancelled => Err(RemeError::new(
                RemeErrorCode::Cancelled,
                "ReMe stream was cancelled",
            )),
            State::Closed => Err(RemeError::state("ReMe stream is closed")),
        }
    }
    fn run(
        &mut self,
        work: impl FnOnce(&mut dyn Operator, &mut OperationContext) -> RemeResult<usize>,
    ) -> RemeResult<RemeBatch> {
        let live = self.live_mut()?;
        live.context.work_left = live.context.engine_limits.work_per_step;
        let result = work(live.operator.as_mut(), &mut live.context).and_then(|consumed| {
            drain_pending(live.operator.as_mut(), &mut live.context)?;
            Ok(live.batch(consumed))
        });
        if result.is_err() {
            self.close();
        }
        result
    }
    pub fn feed(&mut self, input_bytes: &[u8]) -> RemeResult<RemeBatch> {
        let live = self.live()?;
        let n = live.input_length(input_bytes)?;
        if live.context.stop_scope.is_some() {
            return Err(RemeError::state("ReMe input already ended"));
        }
        self.run(|operator, context| {
            let mut consumed = 0;
            while consumed < n
                && context.work_left > 0
                && context.stop_scope.is_none()
                && !context.output.at_capacity()
            {
                let end = n.min(consumed.saturating_add(context.work_left));
                let accepted = operator.feed(&input_bytes[consumed..end], context)?;
                consumed += accepted;
                context.spend_work(accepted);
                drain_pending(operator, context)?;
                if accepted == 0 {
                    break;
                }
            }
            Ok(consumed)
        })
    }
    pub fn drain(&mut self) -> RemeResult<RemeBatch> {
        self.run(|_, _| Ok(0))
    }
    pub fn finish(&mut self) -> RemeResult<RemeBatch> {
        let live = self.live_mut()?;
        live.not_busy()?;
        if live.phase != Phase::Input || live.file_open {
            return Err(RemeError::state(
                "finish requires closed logical files and runs once",
            ));
        }
        live.phase = Phase::Finishing;
        self.run(|operator, context| {
            operator.finish(context)?;
            Ok(0)
        })
    }
    pub fn begin_file(&mut self, logical_path: &str) -> RemeResult<()> {
        let live = self.live_mut()?;
        live.not_busy()?;
        if live.file_open || live.phase != Phase::Input || logical_path.len() > 4096 {
            return Err(RemeError::state("invalid ReMe logical-file boundary"));
        }
        if live.context.stop_scope == Some(RemeStopScope::Operation) {
            return Err(RemeError::state("ReMe operation has stopped"));
        }
        live.context.stop_scope = None;
        let result = live.operator.begin_file(logical_path, &mut live.context);
        if result.is_ok() {
            live.file_open = true;
        } else {
            self.close();
        }
        result
    }
    pub fn end_file(&mut self) -> RemeResult<RemeBatch> {
        let live = self.live_mut()?;
        live.not_busy()?;
        if !live.file_open || live.phase != Phase::Input {
            return Err(RemeError::state("no open ReMe logical file"));
        }
        live.file_open = false;
        self.run(|operator, context| {
            operator.end_file(context)?;
            Ok(0)
        })
    }
    pub fn wants(&self) -> RemeResult<Option<usize>> {
        let live = self.live()?;
        Ok(if live.not_busy().is_err() {
            None
        } else {
            live.operator.wants()
        })
    }
    pub(crate) fn check_input_count(&self, count: usize) -> RemeResult<()> {
        let expected = self.live()?.operator.input_count();
        if expected == 0 || count != expected {
            return Err(RemeError::state(
                "supply one chunk per configured multi-input source",
            ));
        }
        Ok(())
    }
    /// Borrow simultaneous source windows. Empty slices pause a source; only end_input marks EOF.
    /// Returns a byte count per source and one output batch. No unconsumed suffix is retained.
    pub fn feed_inputs(&mut self, chunks: &[&[u8]]) -> RemeResult<(Vec<usize>, RemeBatch)> {
        self.check_input_count(chunks.len())?;
        let live = self.live()?;
        for chunk in chunks {
            live.input_length(chunk)?;
        }
        let mut offsets = vec![0; chunks.len()];
        let batch = self.run(|operator, context| {
            while context.work_left > 0 && !context.output.at_capacity() {
                let Some(i) = operator.wants() else { break };
                let remaining = &chunks[i][offsets[i]..];
                if remaining.is_empty() {
                    break;
                }
                let offer = remaining.len().min(context.work_left);
                let n = operator.feed_input(i, &remaining[..offer], context)?;
                offsets[i] += n;
                context.spend_work(n);
                drain_pending(operator, context)?;
                if n == 0 {
                    break;
                }
            }
            Ok(offsets.iter().sum())
        })?;
        Ok((offsets, batch))
    }
    pub fn feed_input(&mut self, input_index: usize, input_bytes: &[u8]) -> RemeResult<RemeBatch> {
        let n = self.live()?.input_length(input_bytes)?;
        self.run(|operator, context| operator.feed_input(input_index, &input_bytes[..n], context))
    }
    pub fn end_input(&mut self, input_index: usize) -> RemeResult<RemeBatch> {
        let live = self.live()?;
        live.not_busy()?;
        if live.phase != Phase::Input {
            return Err(RemeError::state("ReMe inputs ended"));
        }
        self.run(|operator, context| {
            operator.end_input(input_index, context)?;
            Ok(0)
        })
    }
    pub fn cancel(&mut self) {
        self.state = State::Cancelled;
    }
    pub fn close(&mut self) {
        if !matches!(self.state, State::Cancelled) {
            self.state = State::Closed;
        }
    }
}

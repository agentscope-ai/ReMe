use super::{
    ActiveStream,
    operation::{OperationContext, Operator},
};
use crate::{api::*, ops};

pub struct RemeStream {
    operation: RemeOperation,
    operator: Option<Box<dyn Operator>>,
    context: Option<OperationContext>,
    active: Option<ActiveStream>,
    finishing: bool,
    cancelled: bool,
    completed: bool,
    file_open: bool,
    _base_state: Option<super::MemoryLease>,
    _configuration: Option<super::MemoryLease>,
}
impl RemeStream {
    pub(crate) fn new(
        operation: RemeOperation,
        configuration: RemeOperationConfig,
        mut context: OperationContext,
        active: ActiveStream,
        configuration_memory: super::MemoryLease,
    ) -> RemeResult<Self> {
        let base = context.memory.reserve(512)?;
        let operator = ops::create(configuration, &mut context)?;
        Ok(Self {
            operation,
            operator: Some(operator),
            context: Some(context),
            active: Some(active),
            finishing: false,
            cancelled: false,
            completed: false,
            file_open: false,
            _base_state: Some(base),
            _configuration: Some(configuration_memory),
        })
    }
    pub fn operation(&self) -> RemeOperation {
        self.operation
    }
    fn ready(&self) -> RemeResult<()> {
        if self.cancelled {
            return Err(RemeError::new(
                RemeErrorCode::Cancelled,
                "ReMe stream was cancelled",
            ));
        }
        let active = self
            .active
            .as_ref()
            .ok_or_else(|| RemeError::state("ReMe stream is closed"))?;
        active.0.check()?;
        if self.completed {
            return Err(RemeError::state("ReMe stream already completed"));
        }
        Ok(())
    }
    fn not_busy(&self) -> RemeResult<()> {
        if self.operator.as_ref().is_some_and(|o| o.busy())
            || self.context.as_ref().is_some_and(|c| c.output.pending())
        {
            Err(RemeError::state(
                "drain pending ReMe work before supplying input",
            ))
        } else {
            Ok(())
        }
    }
    fn batch(&mut self, consumed: usize) -> RemeBatch {
        let context = self.context.as_mut().expect("open stream");
        let operator = self.operator.as_ref().expect("open operator");
        let (output, events) = context.output.take();
        let busy = operator.busy() || context.output.pending();
        let status = if self.finishing && !busy {
            Some(operator.status())
        } else {
            None
        };
        let scope = if status.is_some() {
            Some(RemeStopScope::Operation)
        } else {
            context.stop_scope
        };
        if status.is_some() {
            self.completed = true
        }
        RemeBatch {
            consumed,
            output,
            events,
            status,
            busy,
            done: scope.is_some(),
            stop_scope: scope,
        }
    }
    fn run(
        &mut self,
        work: impl FnOnce(&mut dyn Operator, &mut OperationContext) -> RemeResult<usize>,
    ) -> RemeResult<RemeBatch> {
        self.ready()?;
        let result = work(
            self.operator.as_mut().expect("operator").as_mut(),
            self.context.as_mut().expect("context"),
        );
        match result {
            Ok(consumed) => Ok(self.batch(consumed)),
            Err(error) => {
                self.close();
                Err(error)
            }
        }
    }
    pub fn feed(&mut self, input_bytes: &[u8]) -> RemeResult<RemeBatch> {
        self.ready()?;
        self.not_busy()?;
        let context = self.context.as_ref().expect("context");
        if self.finishing || context.stop_scope.is_some() {
            return Err(RemeError::state("ReMe input already ended"));
        }
        if input_bytes.len() > context.engine_limits.input_chunk_bytes {
            return Err(RemeError::limit("input chunk"));
        }
        let n = input_bytes.len().min(context.engine_limits.work_per_step);
        self.run(|operator, context| operator.feed(&input_bytes[..n], context))
    }
    pub fn drain(&mut self) -> RemeResult<RemeBatch> {
        self.run(|operator, context| {
            if !context.output.pending() && operator.busy() {
                operator.drain(context)?
            }
            Ok(0)
        })
    }
    pub fn finish(&mut self) -> RemeResult<RemeBatch> {
        self.ready()?;
        self.not_busy()?;
        if self.finishing || self.file_open {
            return Err(RemeError::state(
                "finish requires closed logical files and runs once",
            ));
        }
        self.finishing = true;
        self.run(|operator, context| {
            operator.finish(context)?;
            Ok(0)
        })
    }
    pub fn begin_file(&mut self, logical_path: &str) -> RemeResult<()> {
        self.ready()?;
        self.not_busy()?;
        if self.file_open || self.finishing || logical_path.len() > 4096 {
            return Err(RemeError::state("invalid ReMe logical-file boundary"));
        }
        let context = self.context.as_mut().expect("context");
        if context.stop_scope == Some(RemeStopScope::Operation) {
            return Err(RemeError::state("ReMe operation has stopped"));
        }
        context.stop_scope = None;
        let result = self
            .operator
            .as_mut()
            .expect("operator")
            .begin_file(logical_path, context);
        if let Err(error) = result {
            self.close();
            return Err(error);
        }
        self.file_open = true;
        Ok(())
    }
    pub fn end_file(&mut self) -> RemeResult<RemeBatch> {
        self.ready()?;
        self.not_busy()?;
        if !self.file_open || self.finishing {
            return Err(RemeError::state("no open ReMe logical file"));
        }
        self.file_open = false;
        self.run(|operator, context| {
            operator.end_file(context)?;
            Ok(0)
        })
    }
    pub fn wants(&self) -> RemeResult<Option<usize>> {
        self.ready()?;
        if self.not_busy().is_err() {
            Ok(None)
        } else {
            Ok(self.operator.as_ref().expect("operator").wants())
        }
    }
    pub fn feed_input(&mut self, input_index: usize, input_bytes: &[u8]) -> RemeResult<RemeBatch> {
        self.ready()?;
        self.not_busy()?;
        if self.finishing {
            return Err(RemeError::state("ReMe inputs ended"));
        }
        let context = self.context.as_ref().expect("context");
        if input_bytes.len() > context.engine_limits.input_chunk_bytes {
            return Err(RemeError::limit("input chunk"));
        }
        let n = input_bytes.len().min(context.engine_limits.work_per_step);
        self.run(|operator, context| operator.feed_input(input_index, &input_bytes[..n], context))
    }
    pub fn end_input(&mut self, input_index: usize) -> RemeResult<RemeBatch> {
        self.ready()?;
        self.not_busy()?;
        if self.finishing {
            return Err(RemeError::state("ReMe inputs ended"));
        }
        self.run(|operator, context| {
            operator.end_input(input_index, context)?;
            Ok(0)
        })
    }
    pub fn cancel(&mut self) {
        self.close();
        self.cancelled = true;
    }
    pub fn close(&mut self) {
        self.operator = None;
        self.context = None;
        self._base_state = None;
        self._configuration = None;
        self.active = None;
    }
}

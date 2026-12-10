//! Restricted awk compilation, explicit file boundaries and a metered bytecode VM.

mod compile;
mod fields;
mod parser;
mod value;
mod vm;
use super::records::{RecordProcessor, RecordStream};
use crate::{
    api::{config::*, *},
    runtime::{
        MemoryLease, OwnedBytes,
        operation::{OperationContext, Operator},
        records::content,
    },
};
struct Awk {
    machine: vm::Machine,
    _program: MemoryLease,
}
pub(crate) fn create(
    configuration: RemeAwkConfig,
    context: &mut OperationContext,
) -> RemeResult<Box<dyn Operator>> {
    if configuration.program.len() > context.limits.max_program_bytes {
        return Err(RemeError::limit("awk source"));
    }
    let memory = context.memory.reserve(
        configuration
            .program
            .len()
            .saturating_mul(64)
            .saturating_add(512),
    )?;
    let syntax = parser::parse(&configuration.program, &context.limits)?;
    let program = compile::compile(syntax, &context.limits)?;
    let machine = vm::Machine::new(program, &configuration, context)?;
    RecordStream::boxed(
        Awk {
            machine,
            _program: memory,
        },
        context,
    )
}
impl RecordProcessor for Awk {
    fn record(&mut self, record: OwnedBytes, context: &mut OperationContext) -> RemeResult<()> {
        let text = std::str::from_utf8(content(&record.bytes))
            .map_err(|_| RemeError::config("awk input must be UTF-8"))?;
        self.machine.record(text, context)
    }
    fn begin_file(&mut self, path: &str, _: &mut OperationContext) -> RemeResult<()> {
        self.machine.begin_file(path);
        Ok(())
    }
    fn finish(&mut self, _: &mut OperationContext) -> RemeResult<()> {
        self.machine.finish();
        Ok(())
    }
    fn busy(&self) -> bool {
        self.machine.busy()
    }
    fn drain(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        let mut remaining = context.engine_limits.work_per_step;
        while remaining > 0 && self.machine.busy() && !context.output.pending() {
            remaining = remaining.saturating_sub(self.machine.step(context)?.max(1));
        }
        Ok(())
    }
    fn status(&self) -> i32 {
        self.machine.status()
    }
}

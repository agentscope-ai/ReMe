//! Restricted addressed line editing with metered substitution steps.

mod parser;
use super::{
    records::{RecordProcessor, RecordStream},
    search::Matcher,
};
use crate::{
    api::{config::*, *},
    runtime::{
        OwnedBytes,
        operation::{OperationContext, Operator},
    },
};
use parser::{Address, Command, Instruction, Replacement};
use std::sync::Arc;
struct Replace {
    source: OwnedBytes,
    output: OwnedBytes,
    matcher: Arc<Matcher>,
    replacement: Arc<Vec<Replacement>>,
    cursor: usize,
    search: usize,
    global: bool,
    last_nonempty_end: Option<usize>,
}
struct Record {
    pattern: OwnedBytes,
    terminated: bool,
    pc: usize,
    replacement: Option<Replace>,
}
struct Sed {
    program: Vec<Instruction>,
    quiet: bool,
    line: u64,
    current: Option<Record>,
    steps: u64,
}
pub(crate) fn create(
    configuration: RemeSedConfig,
    context: &mut OperationContext,
) -> RemeResult<Box<dyn Operator>> {
    let program = parser::compile(&configuration.scripts, context)?;
    RecordStream::boxed(
        Sed {
            program,
            quiet: configuration.quiet,
            line: 0,
            current: None,
            steps: 0,
        },
        context,
    )
}
fn matches(address: &Address, line: u64, bytes: &[u8]) -> bool {
    match address {
        Address::Line(n) => line == *n,
        Address::Pattern(m) => m.matches(bytes),
    }
}
fn selected(instruction: &mut Instruction, line: u64, bytes: &[u8]) -> bool {
    let Some(start) = &instruction.start else {
        return true;
    };
    let Some(end) = &instruction.end else {
        return matches(start, line, bytes);
    };
    let newly_started = !instruction.active;
    if newly_started {
        instruction.active = matches(start, line, bytes)
    }
    if !instruction.active {
        return false;
    }
    let ended = match end {
        Address::Line(n) => line >= *n,
        Address::Pattern(_) => !newly_started && matches(end, line, bytes),
    };
    if ended {
        instruction.active = false
    }
    true
}
fn append(target: &mut OwnedBytes, bytes: &[u8], context: &OperationContext) -> RemeResult<()> {
    if target
        .bytes
        .len()
        .checked_add(bytes.len())
        .is_none_or(|n| n > context.limits.max_record_bytes)
    {
        return Err(RemeError::limit("sed pattern space"));
    }
    target.append(bytes)
}
impl Sed {
    fn print(record: &Record, context: &mut OperationContext) -> RemeResult<()> {
        context.emit(&record.pattern.bytes)?;
        if record.terminated {
            context.emit(b"\n")?
        }
        Ok(())
    }
    fn step_replace(record: &mut Record, context: &OperationContext) -> RemeResult<()> {
        let replacement = record.replacement.as_mut().expect("replacement");
        let captures = if replacement.search <= replacement.source.bytes.len() {
            replacement
                .matcher
                .regex()
                .captures_at(&replacement.source.bytes, replacement.search)
        } else {
            None
        };
        if let Some(captures) = captures {
            let matched = captures.get(0).expect("whole match");
            if matched.start() == matched.end()
                && replacement.last_nonempty_end == Some(matched.start())
            {
                replacement.search = matched.end().saturating_add(1);
                return Ok(());
            }
            append(
                &mut replacement.output,
                &replacement.source.bytes[replacement.cursor..matched.start()],
                context,
            )?;
            for part in replacement.replacement.iter() {
                match part {
                    Replacement::Literal(bytes) => append(&mut replacement.output, bytes, context)?,
                    Replacement::Capture(index) => {
                        if let Some(value) = captures.get(*index) {
                            append(&mut replacement.output, value.as_bytes(), context)?
                        }
                    }
                }
            }
            replacement.cursor = matched.end();
            if !replacement.global {
                append(
                    &mut replacement.output,
                    &replacement.source.bytes[replacement.cursor..],
                    context,
                )?;
                let finished = record.replacement.take().expect("replacement");
                record.pattern = finished.output;
                record.pc += 1;
            } else if matched.start() == matched.end() {
                let bytes = &replacement.source.bytes;
                let mut next = matched.end().saturating_add(1);
                while next < bytes.len() && (bytes[next] & 0xc0) == 0x80 {
                    next += 1
                }
                replacement.search = next;
                replacement.last_nonempty_end = None;
            } else {
                replacement.search = matched.end();
                replacement.last_nonempty_end = Some(matched.end());
            }
        } else {
            append(
                &mut replacement.output,
                &replacement.source.bytes[replacement.cursor..],
                context,
            )?;
            let finished = record.replacement.take().expect("replacement");
            record.pattern = finished.output;
            record.pc += 1;
        }
        Ok(())
    }
}
impl RecordProcessor for Sed {
    fn record(&mut self, mut record: OwnedBytes, _: &mut OperationContext) -> RemeResult<()> {
        std::str::from_utf8(&record.bytes)
            .map_err(|_| RemeError::config("sed requires UTF-8 input"))?;
        self.line += 1;
        let terminated = record.bytes.last() == Some(&b'\n');
        if terminated {
            record.bytes.pop();
        }
        self.current = Some(Record {
            pattern: record,
            terminated,
            pc: 0,
            replacement: None,
        });
        Ok(())
    }
    fn begin_file(&mut self, _: &str, _: &mut OperationContext) -> RemeResult<()> {
        Ok(())
    }
    fn busy(&self) -> bool {
        self.current.is_some()
    }
    fn drain(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        self.steps += 1;
        if self.steps > context.limits.max_vm_steps {
            return Err(RemeError::limit("sed VM steps"));
        }
        let Some(record) = self.current.as_mut() else {
            return Ok(());
        };
        if record.replacement.is_some() {
            return Self::step_replace(record, context);
        }
        if record.pc == self.program.len() {
            if !self.quiet {
                Self::print(record, context)?
            }
            self.current = None;
            return Ok(());
        }
        let instruction = &mut self.program[record.pc];
        if !selected(instruction, self.line, &record.pattern.bytes) {
            record.pc += 1;
            return Ok(());
        }
        match &instruction.command {
            Command::Print => {
                Self::print(record, context)?;
                record.pc += 1;
            }
            Command::Delete => self.current = None,
            Command::Quit => {
                if !self.quiet {
                    Self::print(record, context)?
                }
                self.current = None;
                context.stop(RemeStopScope::Operation);
            }
            Command::Substitute {
                matcher,
                replacement,
                global,
            } => {
                let source =
                    std::mem::replace(&mut record.pattern, OwnedBytes::empty(&context.memory)?);
                record.replacement = Some(Replace {
                    source,
                    output: OwnedBytes::empty(&context.memory)?,
                    matcher: matcher.clone(),
                    replacement: replacement.clone(),
                    cursor: 0,
                    search: 0,
                    global: *global,
                    last_nonempty_end: None,
                });
            }
        }
        Ok(())
    }
}

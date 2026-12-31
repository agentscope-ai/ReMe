//! Incremental JSON-value framing and a restricted pure-data jq evaluator.

mod builtins;
mod parser;
mod value;
mod vm;
use crate::{
    api::{config::*, *},
    runtime::{
        MemoryLease, OwnedBytes,
        operation::{OperationContext, Operator},
    },
};
use serde_json::Value;

#[derive(Default)]
struct Scanner {
    started: bool,
    container: bool,
    string_value: bool,
    in_string: bool,
    escaped: bool,
    depth: usize,
    nodes: usize,
    word: usize,
}
impl Scanner {
    /// Return consumed input, payload start/end in this chunk, and whether the JSON value ended.
    fn accept(
        &mut self,
        input: &[u8],
        limits: &RemeOperationLimits,
    ) -> RemeResult<(usize, usize, usize, bool)> {
        let mut start = 0;
        if !self.started {
            while start < input.len() && input[start].is_ascii_whitespace() {
                start += 1
            }
            if start == input.len() {
                return Ok((input.len(), start, start, false));
            }
            self.started = true;
            self.container = matches!(input[start], b'[' | b'{');
            self.string_value = input[start] == b'"';
        }
        for (i, &byte) in input.iter().enumerate().skip(start) {
            if self.in_string {
                if self.escaped {
                    self.escaped = false
                } else if byte == b'\\' {
                    self.escaped = true
                } else if byte == b'"' {
                    self.in_string = false;
                    if self.string_value && self.depth == 0 {
                        return Ok((i + 1, start, i + 1, true));
                    }
                }
                continue;
            }
            if !self.container && !self.string_value && byte.is_ascii_whitespace() {
                return Ok((i + 1, start, i, true));
            }
            match byte {
                b'"' => {
                    self.in_string = true;
                    self.nodes += 1;
                    self.word = 0;
                }
                b'[' | b'{' => {
                    self.depth += 1;
                    self.nodes += 1;
                    self.word = 0;
                    if self.depth > limits.max_value_depth {
                        return Err(RemeError::limit("JSON depth"));
                    }
                }
                b']' | b'}' => {
                    self.depth = self
                        .depth
                        .checked_sub(1)
                        .ok_or_else(|| RemeError::config("unexpected JSON closer"))?;
                    self.nodes += 1;
                    self.word = 0;
                    if self.container && self.depth == 0 {
                        return Ok((i + 1, start, i + 1, true));
                    }
                }
                b',' | b':' => {
                    self.nodes += 1;
                    self.word = 0;
                }
                b if b.is_ascii_whitespace() => self.word = 0,
                _ => {
                    self.word += 1;
                    if self.word > limits.max_numeric_digits {
                        return Err(RemeError::limit("JSON numeric token"));
                    }
                }
            }
        }
        Ok((input.len(), start, input.len(), false))
    }
}
struct Jq {
    configuration: RemeJqConfig,
    machine: vm::Machine,
    input: OwnedBytes,
    scanner: Scanner,
    slurp: Option<value::Slurp>,
    last: Option<bool>,
    _program: MemoryLease,
}
pub(crate) fn create(
    configuration: RemeJqConfig,
    context: &mut OperationContext,
) -> RemeResult<Box<dyn Operator>> {
    if configuration.program.len() > context.limits.max_program_bytes {
        return Err(RemeError::limit("jq program"));
    }
    let program_memory = context.memory.reserve(
        configuration
            .program
            .len()
            .saturating_mul(64)
            .saturating_add(512),
    )?;
    let expression = parser::compile(&configuration.program, &context.limits)?;
    let mut machine = vm::Machine::new(expression, configuration.variables.clone(), context)?;
    let slurp = if configuration.null_input {
        machine.start(value::owned(Value::Null, context)?, context)?;
        None
    } else if configuration.slurp {
        Some(value::Slurp::new(context)?)
    } else {
        None
    };
    Ok(Box::new(Jq {
        configuration,
        machine,
        input: OwnedBytes::empty(&context.memory)?,
        scanner: Scanner::default(),
        slurp,
        last: None,
        _program: program_memory,
    }))
}
impl Jq {
    fn parsed(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        if self.input.bytes.is_empty() {
            return Ok(());
        }
        let estimated = self
            .input
            .bytes
            .len()
            .checked_mul(2)
            .and_then(|n| n.checked_add(self.scanner.nodes.saturating_mul(128) + 256))
            .ok_or_else(|| RemeError::limit("JSON workspace"))?;
        let input = std::mem::replace(&mut self.input, OwnedBytes::empty(&context.memory)?);
        self.scanner = Scanner::default();
        if let Some(slurp) = &mut self.slurp {
            return slurp.push(&input.bytes, estimated, &context.limits);
        }
        let value = value::parse(&input.bytes, estimated, context)?;
        drop(input);
        self.machine.start(value, context)
    }
    fn render(&mut self, value: value::Val, context: &mut OperationContext) -> RemeResult<()> {
        self.last = Some(value::truthy(&value.value));
        if self.configuration.raw_output
            && let Value::String(text) = &value.value
        {
            context.emit(text.as_bytes())?;
            return context.emit(b"\n");
        }
        let pretty = !self.configuration.compact;
        let maximum = value::encoded_size(&value.value, pretty, 0)?;
        let _temporary = context.memory.reserve(maximum)?;
        let bytes = if pretty {
            serde_json::to_vec_pretty(&value.value)
        } else {
            serde_json::to_vec(&value.value)
        }
        .map_err(|e| RemeError::config(e.to_string()))?;
        context.emit(&bytes)?;
        context.emit(b"\n")
    }
}
impl Operator for Jq {
    fn feed(&mut self, input: &[u8], context: &mut OperationContext) -> RemeResult<usize> {
        if self.configuration.null_input {
            return Err(RemeError::state("jq -n does not read input"));
        }
        let (n, start, end, complete) = self.scanner.accept(input, &context.limits)?;
        if self
            .input
            .bytes
            .len()
            .checked_add(end - start)
            .is_none_or(|n| n > context.limits.max_json_value_bytes)
        {
            return Err(RemeError::limit("JSON value bytes"));
        }
        self.input.append(&input[start..end])?;
        if complete {
            self.parsed(context)?
        }
        Ok(n)
    }
    fn begin_file(&mut self, _: &str, _: &mut OperationContext) -> RemeResult<()> {
        Ok(())
    }
    fn end_file(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        self.parsed(context)
    }
    fn finish(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        self.parsed(context)?;
        if let Some(slurp) = self.slurp.take() {
            self.machine.start(slurp.finish(), context)?;
        }
        Ok(())
    }
    fn busy(&self) -> bool {
        self.machine.busy()
    }
    fn drain(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        while context.work_left > 0 && self.machine.busy() && !context.output.at_capacity() {
            let value = self.machine.step(context)?;
            context.spend_work(1);
            if let Some(value) = value {
                self.render(value, context)?;
            }
        }
        Ok(())
    }
    fn status(&self) -> i32 {
        if !self.configuration.exit_status {
            0
        } else {
            match self.last {
                Some(true) => 0,
                Some(false) => 1,
                None => 4,
            }
        }
    }
}

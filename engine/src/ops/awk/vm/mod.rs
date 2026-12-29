//! AWK jobs and metered bytecode execution. Pending output resumes before the next instruction.

mod builtins;
mod pending;
mod storage;

use super::{
    compile::{CompiledProgram, Instruction, Phase},
    fields::{self, Fields},
    value::{Scalar, Val},
};
use crate::{
    api::*,
    ops::search::Matcher,
    runtime::{MemoryLease, operation::OperationContext},
};
use pending::Pending;
use std::{
    collections::{BTreeMap, VecDeque},
    sync::Arc,
};

#[derive(Clone)]
enum Address {
    Variable(String),
    Field(usize),
    Array(String, Val),
}
#[derive(Clone)]
enum StackItem {
    Value(Val),
    Address(Address),
}
struct Slot {
    value: Val,
    _lease: MemoryLease,
}
struct Array {
    values: BTreeMap<String, Slot>,
    _lease: MemoryLease,
}
struct Iteration {
    keys: Vec<String>,
    position: usize,
    _lease: MemoryLease,
}
enum Job {
    Code(Phase),
    File(String),
    Record(Val),
}

pub(crate) struct Machine {
    program: CompiledProgram,
    phase: Option<Phase>,
    pc: usize,
    jobs: VecDeque<Job>,
    stack: Vec<StackItem>,
    variables: BTreeMap<String, Slot>,
    arrays: BTreeMap<String, Array>,
    iterations: BTreeMap<usize, Iteration>,
    patterns: BTreeMap<String, Arc<Matcher>>,
    fields: Fields,
    empty: Val,
    uninitialized: Val,
    zero: Val,
    one: Val,
    filename: Val,
    nr: u64,
    fnr: u64,
    steps: u64,
    status: i32,
    begun: bool,
    end_scheduled: bool,
    pending: Option<Pending>,
    _stack: MemoryLease,
}
impl Machine {
    pub fn new(
        program: CompiledProgram,
        configuration: &crate::api::config::RemeAwkConfig,
        context: &OperationContext,
    ) -> RemeResult<Self> {
        let empty = Scalar::text("", true, context)?;
        let zero = Scalar::number(0.0, context)?;
        let one = Scalar::number(1.0, context)?;
        let mut machine = Self {
            program,
            phase: None,
            pc: 0,
            jobs: VecDeque::new(),
            stack: vec![],
            variables: BTreeMap::new(),
            arrays: BTreeMap::new(),
            iterations: BTreeMap::new(),
            patterns: BTreeMap::new(),
            fields: Fields::new(context)?,
            empty: empty.clone(),
            uninitialized: Scalar::uninitialized(context)?,
            zero,
            one,
            filename: empty,
            nr: 0,
            fnr: 0,
            steps: 0,
            status: 0,
            begun: false,
            end_scheduled: false,
            pending: None,
            _stack: context.memory.reserve(
                context
                    .limits
                    .max_vm_stack
                    .checked_mul(512)
                    .ok_or_else(|| RemeError::limit("awk stack"))?,
            )?,
        };
        for (name, text) in [
            (
                "FS",
                configuration.field_separator.as_deref().unwrap_or(" "),
            ),
            ("OFS", " "),
            ("ORS", "\n"),
        ] {
            let value = Scalar::text(text, false, context)?;
            machine.variable_store(name, value, context)?;
        }
        for (name, text) in &configuration.assignments {
            if name.is_empty()
                || name.len() > 256
                || name
                    .as_bytes()
                    .first()
                    .is_none_or(|b| !b.is_ascii_alphabetic() && *b != b'_')
                || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                || matches!(name.as_str(), "ENVIRON" | "ARGV" | "ARGC" | "PROCINFO")
            {
                return Err(RemeError::config("invalid awk assignment name"));
            }
            machine.variable_store(name, Scalar::text(text, true, context)?, context)?;
        }
        let separator = machine.variable("FS", context)?.string().into_owned();
        if separator.chars().count() > 1 {
            machine.pattern(&separator, context)?;
        }
        for pattern in machine.program.patterns.clone() {
            machine.pattern(&pattern, context)?;
        }
        // Queue BEGIN without executing it: validate stays side-effect free, while
        // the host can drain BEGIN before reading its first input file.
        machine.begin();
        Ok(machine)
    }
    fn number(&self, n: f64, context: &OperationContext) -> RemeResult<Val> {
        if n == 0.0 {
            Ok(self.zero.clone())
        } else if n == 1.0 {
            Ok(self.one.clone())
        } else {
            Scalar::number(n, context)
        }
    }
    fn boolean(&self, b: bool) -> Val {
        if b {
            self.one.clone()
        } else {
            self.zero.clone()
        }
    }
    pub fn busy(&self) -> bool {
        self.phase.is_some() || !self.jobs.is_empty() || self.pending.is_some()
    }
    pub fn status(&self) -> i32 {
        self.status
    }
    fn begin(&mut self) {
        if !self.begun {
            self.jobs.push_back(Job::Code(Phase::Begin));
            self.begun = true;
        }
    }
    pub fn begin_file(&mut self, path: &str) {
        self.begin();
        self.jobs.push_back(Job::File(path.to_owned()));
    }
    pub fn record(&mut self, text: &str, context: &OperationContext) -> RemeResult<()> {
        self.begin();
        if self.filename.string().is_empty() {
            self.jobs.push_back(Job::File("-".into()));
        }
        self.jobs
            .push_back(Job::Record(Scalar::text(text, true, context)?));
        Ok(())
    }
    pub fn finish(&mut self) {
        self.begin();
        if !self.end_scheduled {
            self.end_scheduled = true;
            self.jobs.push_back(Job::Code(Phase::End));
        }
    }
    fn push(&mut self, item: StackItem, context: &OperationContext) -> RemeResult<()> {
        if self.stack.len() >= context.limits.max_vm_stack {
            return Err(RemeError::limit("awk stack"));
        }
        self.stack.push(item);
        Ok(())
    }
    fn value(&mut self) -> RemeResult<Val> {
        match self.stack.pop() {
            Some(StackItem::Value(v)) => Ok(v),
            _ => Err(RemeError::state("invalid awk value stack")),
        }
    }
    fn address(&mut self) -> RemeResult<Address> {
        match self.stack.pop() {
            Some(StackItem::Address(v)) => Ok(v),
            _ => Err(RemeError::state("invalid awk address stack")),
        }
    }
    fn arguments(&mut self, count: usize) -> RemeResult<Vec<Val>> {
        let mut values = Vec::with_capacity(count);
        for _ in 0..count {
            values.push(self.value()?)
        }
        values.reverse();
        Ok(values)
    }

    pub fn step(&mut self, context: &mut OperationContext) -> RemeResult<usize> {
        self.steps = self
            .steps
            .checked_add(1)
            .ok_or_else(|| RemeError::limit("awk VM steps"))?;
        if self.steps > context.limits.max_vm_steps {
            return Err(RemeError::limit("awk VM steps"));
        }
        if self.pending.is_some() {
            return self.pending_step(context);
        }
        let Some(phase) = self.phase else {
            match self.jobs.pop_front() {
                Some(Job::Code(phase)) => {
                    self.phase = Some(phase);
                    self.pc = 0;
                }
                Some(Job::File(path)) => {
                    self.filename = Scalar::text(&path, false, context)?;
                    self.fnr = 0;
                }
                Some(Job::Record(record)) => {
                    self.nr = self
                        .nr
                        .checked_add(1)
                        .ok_or_else(|| RemeError::limit("awk NR"))?;
                    self.fnr = self
                        .fnr
                        .checked_add(1)
                        .ok_or_else(|| RemeError::limit("awk FNR"))?;
                    let (separator, matcher) = self.separator(context)?;
                    self.fields
                        .set_record(record, &separator, matcher.as_ref(), context)?;
                    self.phase = Some(Phase::Record);
                    self.pc = 0;
                }
                None => {}
            }
            return Ok(1);
        };
        let code = match phase {
            Phase::Begin => &self.program.begin,
            Phase::Record => &self.program.record,
            Phase::End => &self.program.end,
        };
        let Some(instruction) = code.get(self.pc).cloned() else {
            self.phase = None;
            self.stack.clear();
            self.iterations.clear();
            return Ok(1);
        };
        self.pc += 1;
        let mut cost = 1usize;
        match instruction {
            Instruction::Number(n) => {
                self.push(StackItem::Value(self.number(n, context)?), context)?
            }
            Instruction::Text(s) => {
                self.push(StackItem::Value(Scalar::text(&s, false, context)?), context)?
            }
            Instruction::AddressVariable(name) => {
                self.push(StackItem::Address(Address::Variable(name)), context)?
            }
            Instruction::AddressField => {
                let value = self.value()?;
                self.push(
                    StackItem::Address(Address::Field(integer(&value)?)),
                    context,
                )?;
            }
            Instruction::AddressArray(name) => {
                let key = self.value()?;
                self.push(StackItem::Address(Address::Array(name, key)), context)?;
            }
            Instruction::Load => {
                let address = self.address()?;
                let value = self.load(&address, context)?;
                self.push(StackItem::Value(value), context)?;
            }
            Instruction::Duplicate => {
                let value = self
                    .stack
                    .last()
                    .cloned()
                    .ok_or_else(|| RemeError::state("awk duplicate on empty stack"))?;
                self.push(value, context)?;
            }
            Instruction::Pop => {
                self.stack
                    .pop()
                    .ok_or_else(|| RemeError::state("awk pop on empty stack"))?;
            }
            Instruction::Store => {
                let value = self.value()?;
                let address = self.address()?;
                self.store(address, value.clone(), context)?;
                self.push(StackItem::Value(value), context)?;
            }
            Instruction::StorePost => {
                let value = self.value()?;
                let old = self.value()?;
                let address = self.address()?;
                self.store(address, value, context)?;
                self.push(StackItem::Value(old), context)?;
            }
            Instruction::Unary(op) => {
                let value = self.value()?;
                let result = match op.as_str() {
                    "!" => self.boolean(!value.truthy()),
                    "+" => self.number(value.number_value(), context)?,
                    "-" => self.number(-value.number_value(), context)?,
                    _ => return Err(RemeError::config("unsupported awk unary operator")),
                };
                self.push(StackItem::Value(result), context)?;
            }
            Instruction::Binary(op) => {
                let right = self.value()?;
                let left = self.value()?;
                cost = left
                    .string()
                    .len()
                    .saturating_add(right.string().len())
                    .max(1);
                let result = self.binary(&op, left, right, context)?;
                self.push(StackItem::Value(result), context)?;
            }
            Instruction::ToBool => {
                let value = self.value()?;
                self.push(StackItem::Value(self.boolean(value.truthy())), context)?;
            }
            Instruction::Jump(target) => self.pc = target,
            Instruction::JumpIfFalse(target) => {
                if !self.value()?.truthy() {
                    self.pc = target
                }
            }
            Instruction::JumpFalseKeep(target) | Instruction::JumpTrueKeep(target) => {
                let truth = match self.stack.last() {
                    Some(StackItem::Value(v)) => v.truthy(),
                    _ => return Err(RemeError::state("invalid awk conditional stack")),
                };
                let jump = if matches!(instruction, Instruction::JumpFalseKeep(_)) {
                    !truth
                } else {
                    truth
                };
                if jump {
                    self.pc = target
                } else {
                    self.stack.pop();
                }
            }
            Instruction::Call(name, count) => {
                let args = self.arguments(count)?;
                cost = args.iter().map(|v| v.string().len()).sum::<usize>().max(1);
                let result = self.call(&name, args, context)?;
                self.push(StackItem::Value(result), context)?;
            }
            Instruction::Split(name, count) => {
                let args = self.arguments(count)?;
                let separator = if count == 2 {
                    args[1].string().into_owned()
                } else {
                    self.variable("FS", context)?.string().into_owned()
                };
                let matcher = if separator.chars().count() > 1 {
                    Some(self.pattern(&separator, context)?)
                } else {
                    None
                };
                cost = args[0].string().len().max(1);
                let (values, _temporary) =
                    fields::split(&args[0].string(), &separator, matcher.as_ref(), context)?;
                self.array(&name, context)?.values.clear();
                let length = values.len();
                for (index, value) in values.into_iter().enumerate() {
                    self.array_store(&name, &(index + 1).to_string(), value, context)?;
                }
                self.push(
                    StackItem::Value(self.number(length as f64, context)?),
                    context,
                )?;
            }
            Instruction::Substitute(global) => self.start_substitution(global, context)?,
            Instruction::Print(formatted, count) => {
                let args = self.arguments(count)?;
                self.start_print(formatted, args, context)?;
            }
            Instruction::ForeachInit(id, name) => {
                let array = self.array(&name, context)?;
                let lease = context
                    .memory
                    .reserve(array.values.keys().map(|k| k.len() + 32).sum())?;
                let keys = array.values.keys().cloned().collect();
                self.iterations.insert(
                    id,
                    Iteration {
                        keys,
                        position: 0,
                        _lease: lease,
                    },
                );
            }
            Instruction::ForeachNext(id, name, end) => {
                let frame = self
                    .iterations
                    .get_mut(&id)
                    .ok_or_else(|| RemeError::state("missing awk iterator"))?;
                if let Some(key) = frame.keys.get(frame.position) {
                    let value = Scalar::text(key, false, context)?;
                    frame.position += 1;
                    self.variable_store(&name, value, context)?;
                } else {
                    self.pc = end
                }
            }
            Instruction::ForeachDrop(id) => {
                self.iterations.remove(&id);
            }
            Instruction::Next => {
                self.phase = None;
                self.stack.clear();
                self.iterations.clear();
            }
            Instruction::Exit(has_status) => {
                if has_status {
                    let value = self.value()?.number_value();
                    if !(0.0..=255.0).contains(&value) || value.fract() != 0.0 {
                        return Err(RemeError::config("awk exit status must be 0..255"));
                    }
                    self.status = value as i32;
                }
                self.phase = None;
                self.jobs.clear();
                self.stack.clear();
                self.iterations.clear();
                if phase != Phase::End {
                    self.end_scheduled = true;
                    self.jobs.push_back(Job::Code(Phase::End));
                }
                context.stop(RemeStopScope::Operation);
            }
        }
        Ok(cost)
    }
}

fn integer(value: &Val) -> RemeResult<usize> {
    let number = value.number_value();
    if !number.is_finite() || number < 0.0 || number.fract() != 0.0 || number > usize::MAX as f64 {
        Err(RemeError::config(
            "awk field/count must be a nonnegative integer",
        ))
    } else {
        Ok(number as usize)
    }
}

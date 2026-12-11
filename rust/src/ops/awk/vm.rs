use super::{
    compile::{CompiledProgram, Instruction, Phase},
    fields::{self, Fields},
    value::{Scalar, Val},
};
use crate::{
    api::*,
    ops::{format, search::Matcher},
    runtime::{MemoryLease, OwnedBytes, operation::OperationContext},
};
use serde_json::Value as Json;
use std::{
    cmp::Ordering,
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
enum Pending {
    Print {
        arguments: Vec<Val>,
        position: usize,
        separator: Val,
        ending: Val,
    },
    Format(format::Format, MemoryLease),
    Replace(Replacement),
}
struct Replacement {
    target: Address,
    source: Val,
    pattern: Arc<Matcher>,
    replacement: Val,
    output: OwnedBytes,
    cursor: usize,
    search: usize,
    count: u64,
    global: bool,
    last_nonempty_end: Option<usize>,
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
    fn variable(&mut self, name: &str, context: &OperationContext) -> RemeResult<Val> {
        match name {
            "NR" => return self.number(self.nr as f64, context),
            "FNR" => return self.number(self.fnr as f64, context),
            "NF" => return self.number(self.fields.values.len() as f64, context),
            "FILENAME" => return Ok(self.filename.clone()),
            _ => {}
        }
        if self.arrays.contains_key(name) {
            return Err(RemeError::config("awk array used as scalar"));
        }
        if let Some(slot) = self.variables.get(name) {
            return Ok(slot.value.clone());
        }
        self.variable_store(name, self.uninitialized.clone(), context)?;
        Ok(self.uninitialized.clone())
    }
    fn variable_store(
        &mut self,
        name: &str,
        value: Val,
        context: &OperationContext,
    ) -> RemeResult<()> {
        match name {
            "NR" => {
                self.nr = integer(&value)? as u64;
                return Ok(());
            }
            "FNR" => {
                self.fnr = integer(&value)? as u64;
                return Ok(());
            }
            "NF" => {
                self.fields.resize(integer(&value)?, context)?;
                let separator = self.variable("OFS", context)?.string().into_owned();
                self.fields.rebuild(&separator, context)?;
                return Ok(());
            }
            "FILENAME" => {
                self.filename = value;
                return Ok(());
            }
            _ => {}
        }
        if self.arrays.contains_key(name) {
            return Err(RemeError::config("awk array assigned a scalar"));
        }
        if let Some(slot) = self.variables.get_mut(name) {
            slot.value = value
        } else {
            let lease = context.memory.reserve(name.len() + 128)?;
            self.variables.insert(
                name.to_owned(),
                Slot {
                    value,
                    _lease: lease,
                },
            );
        }
        Ok(())
    }
    fn array(&mut self, name: &str, context: &OperationContext) -> RemeResult<&mut Array> {
        if self.variables.contains_key(name) {
            return Err(RemeError::config("awk scalar used as an array"));
        }
        if !self.arrays.contains_key(name) {
            let lease = context.memory.reserve(name.len() + 128)?;
            self.arrays.insert(
                name.into(),
                Array {
                    values: BTreeMap::new(),
                    _lease: lease,
                },
            );
        }
        Ok(self.arrays.get_mut(name).expect("array"))
    }
    fn array_store(
        &mut self,
        name: &str,
        key: &str,
        value: Val,
        context: &OperationContext,
    ) -> RemeResult<()> {
        let array = self.array(name, context)?;
        if let Some(slot) = array.values.get_mut(key) {
            slot.value = value
        } else {
            let lease = context.memory.reserve(key.len() + 128)?;
            array.values.insert(
                key.into(),
                Slot {
                    value,
                    _lease: lease,
                },
            );
        }
        Ok(())
    }
    fn load(&mut self, address: &Address, context: &OperationContext) -> RemeResult<Val> {
        match address {
            Address::Variable(name) => self.variable(name, context),
            Address::Field(index) => Ok(self.fields.get(*index, &self.empty)),
            Address::Array(name, key) => {
                let key = key.string();
                let default = self.uninitialized.clone();
                let array = self.array(name, context)?;
                if let Some(slot) = array.values.get(key.as_ref()) {
                    Ok(slot.value.clone())
                } else {
                    self.array_store(name, &key, default.clone(), context)?;
                    Ok(default)
                }
            }
        }
    }
    fn store(
        &mut self,
        address: Address,
        value: Val,
        context: &OperationContext,
    ) -> RemeResult<()> {
        match address {
            Address::Variable(name) => self.variable_store(&name, value, context),
            Address::Array(name, key) => self.array_store(&name, &key.string(), value, context),
            Address::Field(0) => {
                let (separator, matcher) = self.separator(context)?;
                self.fields
                    .set_record(value, &separator, matcher.as_ref(), context)
            }
            Address::Field(index) => {
                let separator = self.variable("OFS", context)?.string().into_owned();
                self.fields.set(index, value, &separator, context)
            }
        }
    }
    fn pattern(&mut self, pattern: &str, context: &OperationContext) -> RemeResult<Arc<Matcher>> {
        if let Some(matcher) = self.patterns.get(pattern) {
            return Ok(matcher.clone());
        }
        if self.patterns.len() >= 64 {
            return Err(RemeError::limit("awk regex cache"));
        }
        let matcher = Arc::new(Matcher::new(pattern, false, false, context)?);
        self.patterns.insert(pattern.into(), matcher.clone());
        Ok(matcher)
    }
    fn separator(
        &mut self,
        context: &OperationContext,
    ) -> RemeResult<(String, Option<Arc<Matcher>>)> {
        let separator = self.variable("FS", context)?.string().into_owned();
        let matcher = if separator.chars().count() > 1 {
            Some(self.pattern(&separator, context)?)
        } else {
            None
        };
        Ok((separator, matcher))
    }
    fn binary(
        &mut self,
        operator: &str,
        left: Val,
        right: Val,
        context: &OperationContext,
    ) -> RemeResult<Val> {
        let comparison = || left.compare(&right);
        match operator {
            "concat" => {
                let (a, b) = (left.string(), right.string());
                let size = a
                    .len()
                    .checked_add(b.len())
                    .filter(|n| *n <= context.limits.max_record_bytes)
                    .ok_or_else(|| RemeError::limit("awk string"))?;
                let _temporary = context.memory.reserve(size)?;
                Scalar::text(&format!("{a}{b}"), false, context)
            }
            "~" | "!~" => {
                let matcher = self.pattern(&right.string(), context)?;
                Ok(self.boolean(matcher.matches(left.string().as_bytes()) != (operator == "!~")))
            }
            "==" => Ok(self.boolean(comparison() == Ordering::Equal)),
            "!=" => Ok(self.boolean(comparison() != Ordering::Equal)),
            "<" => Ok(self.boolean(comparison() == Ordering::Less)),
            ">" => Ok(self.boolean(comparison() == Ordering::Greater)),
            "<=" => Ok(self.boolean(comparison() != Ordering::Greater)),
            ">=" => Ok(self.boolean(comparison() != Ordering::Less)),
            "+" | "-" | "*" | "/" | "%" => {
                let (a, b) = (left.number_value(), right.number_value());
                if matches!(operator, "/" | "%") && b == 0.0 {
                    return Err(RemeError::config("awk division by zero"));
                }
                self.number(
                    match operator {
                        "+" => a + b,
                        "-" => a - b,
                        "*" => a * b,
                        "/" => a / b,
                        _ => a % b,
                    },
                    context,
                )
            }
            _ => Err(RemeError::config("unsupported awk operator")),
        }
    }
    fn call(&mut self, name: &str, args: Vec<Val>, context: &OperationContext) -> RemeResult<Val> {
        match name {
            "in" => {
                let yes = self
                    .array(&args[1].string(), context)?
                    .values
                    .contains_key(args[0].string().as_ref());
                Ok(self.boolean(yes))
            }
            "length" => self.number(
                args.first()
                    .unwrap_or(&self.fields.record)
                    .string()
                    .chars()
                    .count() as f64,
                context,
            ),
            "index" => {
                let haystack = args[0].string();
                let needle = args[1].string();
                let index = haystack
                    .find(needle.as_ref())
                    .map_or(0, |i| haystack[..i].chars().count() + 1);
                self.number(index as f64, context)
            }
            "substr" => {
                let text = args[0].string();
                let start = args[1].number_value().trunc().max(1.0) as usize - 1;
                let maximum = args
                    .get(2)
                    .map(|v| v.number_value().trunc().max(0.0) as usize)
                    .unwrap_or(usize::MAX);
                let _temporary = context.memory.reserve(text.len())?;
                let result: String = text.chars().skip(start).take(maximum).collect();
                Scalar::text(&result, false, context)
            }
            "tolower" | "toupper" => {
                let text = args[0].string();
                let _temporary = context.memory.reserve(text.len().saturating_mul(3))?;
                let result = if name == "tolower" {
                    text.to_lowercase()
                } else {
                    text.to_uppercase()
                };
                Scalar::text(&result, false, context)
            }
            "int" => self.number(args[0].number_value().trunc(), context),
            "sqrt" => self.number(args[0].number_value().sqrt(), context),
            "abs" => self.number(args[0].number_value().abs(), context),
            _ => Err(RemeError::config("unsupported awk function")),
        }
    }
    fn start_print(
        &mut self,
        formatted: bool,
        args: Vec<Val>,
        context: &OperationContext,
    ) -> RemeResult<()> {
        if formatted {
            let format = args
                .first()
                .ok_or_else(|| RemeError::config("awk printf needs a format"))?
                .string();
            let size = args
                .iter()
                .try_fold(0usize, |n, v| n.checked_add(v.string().len() + 64))
                .and_then(|n| n.checked_add(format.len().saturating_mul(64)))
                .ok_or_else(|| RemeError::limit("awk printf"))?;
            let lease = context.memory.reserve(size)?;
            // AWK coerces numeric printf arguments and uses the format once;
            // shell printf instead repeats it until all arguments are consumed.
            let parts = format::compile(&format, &context.limits, format::FormatSyntax::Decoded)?;
            let mut arguments = Vec::new();
            for part in &parts {
                if let format::RemeFormatPart::Conversion { kind, .. } = part {
                    let value = args
                        .get(arguments.len() + 1)
                        .ok_or_else(|| RemeError::config("not enough awk printf arguments"))?;
                    arguments.push(match kind {
                        b'd' | b'i' => {
                            let number = value.number_value().trunc();
                            if number < i64::MIN as f64 || number >= -(i64::MIN as f64) {
                                return Err(RemeError::limit("awk printf integer"));
                            }
                            Json::from(number as i64)
                        }
                        b'f' => Json::Number(
                            serde_json::Number::from_f64(value.number_value()).ok_or_else(
                                || RemeError::config("awk printf number must be finite"),
                            )?,
                        ),
                        _ => Json::String(value.string().into_owned()),
                    });
                }
            }
            self.pending = Some(Pending::Format(
                format::Format::once(parts, arguments)?,
                lease,
            ));
        } else {
            let arguments = if args.is_empty() {
                vec![self.fields.record.clone()]
            } else {
                args
            };
            self.pending = Some(Pending::Print {
                arguments,
                position: 0,
                separator: self.variable("OFS", context)?,
                ending: self.variable("ORS", context)?,
            });
        }
        Ok(())
    }
    fn pending_step(&mut self, context: &mut OperationContext) -> RemeResult<usize> {
        let Some(pending) = self.pending.take() else {
            return Ok(1);
        };
        match pending {
            Pending::Format(mut format, lease) => {
                format.step(context)?;
                if !format.done() {
                    self.pending = Some(Pending::Format(format, lease))
                }
            }
            Pending::Print {
                arguments,
                position,
                separator,
                ending,
            } => {
                if let Some(value) = arguments.get(position) {
                    if position > 0 {
                        context.emit(separator.string().as_bytes())?
                    }
                    context.emit(value.string().as_bytes())?;
                    self.pending = Some(Pending::Print {
                        arguments,
                        position: position + 1,
                        separator,
                        ending,
                    });
                } else {
                    context.emit(ending.string().as_bytes())?
                }
            }
            Pending::Replace(mut task) => {
                let source = task.source.string();
                let captures = if task.search <= source.len() {
                    task.pattern
                        .regex()
                        .captures_at(source.as_bytes(), task.search)
                } else {
                    None
                };
                let mut done = false;
                if let Some(captures) = captures {
                    let found = captures.get(0).expect("whole match");
                    if found.start() == found.end() && task.last_nonempty_end == Some(found.start())
                    {
                        task.search = found.end().saturating_add(1);
                        self.pending = Some(Pending::Replace(task));
                        return Ok(1);
                    }
                    append(
                        &mut task.output,
                        &source.as_bytes()[task.cursor..found.start()],
                        context,
                    )?;
                    let replacement = task.replacement.string();
                    let bytes = replacement.as_bytes();
                    let mut at = 0;
                    while at < bytes.len() {
                        if bytes[at] == b'&' {
                            append(&mut task.output, found.as_bytes(), context)?;
                            at += 1
                        } else if bytes[at] == b'\\' && at + 1 < bytes.len() {
                            append(&mut task.output, &bytes[at + 1..at + 2], context)?;
                            at += 2
                        } else {
                            append(&mut task.output, &bytes[at..at + 1], context)?;
                            at += 1
                        }
                    }
                    task.count += 1;
                    task.cursor = found.end();
                    if !task.global {
                        done = true
                    } else if found.start() == found.end() {
                        let mut next = found.end().saturating_add(1);
                        while next < source.len() && !source.is_char_boundary(next) {
                            next += 1
                        }
                        task.search = next;
                        task.last_nonempty_end = None;
                    } else {
                        task.search = found.end();
                        task.last_nonempty_end = Some(found.end());
                    }
                } else {
                    done = true
                }
                if done {
                    append(&mut task.output, &source.as_bytes()[task.cursor..], context)?;
                    if task.count > 0 {
                        let text = std::str::from_utf8(&task.output.bytes).map_err(|_| {
                            RemeError::config("awk substitution must preserve UTF-8")
                        })?;
                        let value = Scalar::text(text, false, context)?;
                        self.store(task.target, value, context)?;
                    }
                    self.push(
                        StackItem::Value(self.number(task.count as f64, context)?),
                        context,
                    )?;
                } else {
                    self.pending = Some(Pending::Replace(task))
                }
            }
        }
        Ok(1)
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
            Instruction::Substitute(global) => {
                let target = self.address()?;
                let replacement = self.value()?;
                let pattern = self.value()?;
                let source = self.load(&target, context)?;
                let matcher = self.pattern(&pattern.string(), context)?;
                self.pending = Some(Pending::Replace(Replacement {
                    target,
                    source,
                    pattern: matcher,
                    replacement,
                    output: OwnedBytes::empty(&context.memory)?,
                    cursor: 0,
                    search: 0,
                    count: 0,
                    global,
                    last_nonempty_end: None,
                }));
            }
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
fn append(output: &mut OwnedBytes, bytes: &[u8], context: &OperationContext) -> RemeResult<()> {
    if output
        .bytes
        .len()
        .checked_add(bytes.len())
        .is_none_or(|n| n > context.limits.max_record_bytes)
    {
        return Err(RemeError::limit("awk replacement"));
    }
    output.append(bytes)
}

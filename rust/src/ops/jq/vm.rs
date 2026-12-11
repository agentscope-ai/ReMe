//! A continuation machine: one bounded step advances one expression, iterator or builtin.
use super::{
    builtins,
    parser::{Access, Expr, Expression},
    value::{self, Val},
};
use crate::{
    api::*,
    ops::sort::merge::Merge,
    runtime::{MemoryLease, operation::OperationContext},
};
use serde_json::{Map, Value};
use std::{
    cmp::Ordering,
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering as AtomicOrdering},
    },
};

#[derive(Clone)]
enum Sink {
    Root,
    Collect(usize),
    Pipe(Expr, Arc<Sink>),
    Select(Val, Arc<Sink>),
    Conditional(Expr, Expr, Val, Arc<Sink>),
    Access(Access, Arc<Sink>),
    Unary(String, Arc<Sink>),
    Has(Val, Arc<Sink>),
    Bool(Arc<Sink>),
    Logic(String, Expr, Val, Arc<Sink>),
    Fallback(Arc<FallbackState>, Arc<Sink>),
}
struct FallbackState {
    matched: AtomicBool,
    _lease: MemoryLease,
}
struct Collector {
    values: Vec<Val>,
    lease: MemoryLease,
}
enum Task {
    Eval(Expr, Val, Arc<Sink>),
    Emit(Val, Arc<Sink>),
    Default(Arc<FallbackState>, Expr, Val, Arc<Sink>),
    BuildArray(usize, Arc<Sink>),
    AfterBinaryRight(String, usize, Expr, Val, Arc<Sink>),
    BuildBinary(String, usize, Collector, Arc<Sink>),
    BinaryPairs(String, Collector, Collector, usize, usize, Arc<Sink>),
    ObjectFields(Box<ObjectState>),
    AfterObjectField(Box<ObjectState>, usize),
    ObjectProduct(Vec<(String, Collector)>, Vec<usize>, Arc<Sink>, MemoryLease),
    Iterate(
        Val,
        usize,
        Option<Vec<String>>,
        Arc<Sink>,
        Option<MemoryLease>,
    ),
    Map(Expr, Val, usize, usize),
    Fold(String, Val, usize, Option<Val>, Arc<Sink>),
    PrepareSort(Box<SortState>),
    AfterSortKey(Box<SortState>, Val, usize),
    Sort(Box<SortState>),
}
struct ObjectState {
    expression: Expr,
    input: Val,
    fields: Vec<(String, Collector)>,
    sink: Arc<Sink>,
    lease: MemoryLease,
}
struct SortState {
    input: Val,
    expression: Option<Expr>,
    position: usize,
    values: Vec<Val>,
    keys: Vec<Collector>,
    plan: Option<Merge>,
    name: String,
    sink: Arc<Sink>,
    _lease: MemoryLease,
}
pub(crate) struct Machine {
    program: Expr,
    variables: BTreeMap<String, Val>,
    tasks: Vec<Task>,
    collectors: BTreeMap<usize, Collector>,
    next_collector: usize,
    steps: u64,
    _stack_lease: MemoryLease,
}
impl Machine {
    pub fn new(
        program: Expr,
        variables: BTreeMap<String, Value>,
        context: &OperationContext,
    ) -> RemeResult<Self> {
        let mut bound = BTreeMap::new();
        for (name, v) in variables {
            if name == "ENV"
                || name.is_empty()
                || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            {
                return Err(RemeError::config("invalid jq variable name"));
            }
            bound.insert(name, value::owned(v, context)?);
        }
        fn validate(expression: &Expr, variables: &BTreeMap<String, Val>) -> RemeResult<()> {
            match expression.as_ref() {
                Expression::Variable(name) => {
                    if !variables.contains_key(name) {
                        return Err(RemeError::config(format!("undefined jq variable: {name}")));
                    }
                }
                Expression::Access(e, a) => {
                    validate(e, variables)?;
                    if let Access::Variable(name, _) = a
                        && !variables.contains_key(name)
                    {
                        return Err(RemeError::config("undefined jq index variable"));
                    }
                }
                Expression::Pipe(a, b) | Expression::Comma(a, b) | Expression::Binary(_, a, b) => {
                    validate(a, variables)?;
                    validate(b, variables)?;
                }
                Expression::Unary(_, e) => validate(e, variables)?,
                Expression::Array(Some(e)) => validate(e, variables)?,
                Expression::Object(fields) => {
                    for (_, e) in fields {
                        validate(e, variables)?
                    }
                }
                Expression::Call(_, args) => {
                    for e in args {
                        validate(e, variables)?
                    }
                }
                Expression::Conditional(a, b, c) => {
                    validate(a, variables)?;
                    validate(b, variables)?;
                    validate(c, variables)?;
                }
                _ => {}
            }
            Ok(())
        }
        validate(&program, &bound)?;
        Ok(Self {
            program,
            variables: bound,
            tasks: vec![],
            collectors: BTreeMap::new(),
            next_collector: 0,
            steps: 0,
            _stack_lease: context.memory.reserve(
                context
                    .limits
                    .max_vm_stack
                    .checked_mul(512)
                    .ok_or_else(|| RemeError::limit("jq stack"))?,
            )?,
        })
    }
    pub fn busy(&self) -> bool {
        !self.tasks.is_empty()
    }
    fn push(&mut self, task: Task, context: &OperationContext) -> RemeResult<()> {
        if self.tasks.len() >= context.limits.max_vm_stack {
            return Err(RemeError::limit("jq stack"));
        }
        self.tasks.push(task);
        Ok(())
    }
    fn collector(&mut self, context: &OperationContext) -> RemeResult<usize> {
        let id = self.next_collector;
        self.next_collector += 1;
        self.collectors.insert(
            id,
            Collector {
                values: vec![],
                lease: context.memory.reserve(96)?,
            },
        );
        Ok(id)
    }
    fn collected(&mut self, id: usize) -> RemeResult<Collector> {
        self.collectors
            .remove(&id)
            .ok_or_else(|| RemeError::state("missing jq collector"))
    }
    pub fn start(&mut self, input: Val, context: &OperationContext) -> RemeResult<()> {
        if self.busy() {
            return Err(RemeError::state("jq value is still running"));
        }
        self.push(
            Task::Eval(self.program.clone(), input, Arc::new(Sink::Root)),
            context,
        )
    }
    fn send(
        &mut self,
        val: Val,
        sink: Arc<Sink>,
        context: &OperationContext,
    ) -> RemeResult<Option<Val>> {
        match sink.as_ref() {
            Sink::Root => return Ok(Some(val)),
            Sink::Collect(id) => {
                let collector = self
                    .collectors
                    .get_mut(id)
                    .ok_or_else(|| RemeError::state("missing jq collector"))?;
                collector.lease.grow(32)?;
                collector.values.push(val);
            }
            Sink::Fallback(state, parent) => {
                if value::truthy(&val.value) {
                    state.matched.store(true, AtomicOrdering::Relaxed);
                    self.push(Task::Emit(val, parent.clone()), context)?;
                }
            }
            Sink::Pipe(expression, parent) => {
                self.push(Task::Eval(expression.clone(), val, parent.clone()), context)?
            }
            Sink::Select(original, parent) => {
                if value::truthy(&val.value) {
                    self.push(Task::Emit(original.clone(), parent.clone()), context)?
                }
            }
            Sink::Conditional(yes, no, original, parent) => {
                self.push(
                    Task::Eval(
                        if value::truthy(&val.value) {
                            yes.clone()
                        } else {
                            no.clone()
                        },
                        original.clone(),
                        parent.clone(),
                    ),
                    context,
                )?;
            }
            Sink::Logic(op, right, original, parent) => {
                let yes = value::truthy(&val.value);
                if (op == "and" && !yes) || (op == "or" && yes) {
                    self.push(
                        Task::Emit(value::owned(Value::Bool(yes), context)?, parent.clone()),
                        context,
                    )?
                } else {
                    self.push(
                        Task::Eval(
                            right.clone(),
                            original.clone(),
                            Arc::new(Sink::Bool(parent.clone())),
                        ),
                        context,
                    )?
                }
            }
            Sink::Bool(parent) => self.push(
                Task::Emit(
                    value::owned(Value::Bool(value::truthy(&val.value)), context)?,
                    parent.clone(),
                ),
                context,
            )?,
            Sink::Unary(op, parent) => {
                let result = if op == "-" {
                    let n = val
                        .value
                        .as_f64()
                        .ok_or_else(|| RemeError::config("jq negation requires a number"))?;
                    Value::Number(
                        serde_json::Number::from_f64(-n)
                            .ok_or_else(|| RemeError::config("invalid jq numeric result"))?,
                    )
                } else {
                    return Err(RemeError::config("unsupported jq unary operation"));
                };
                self.push(
                    Task::Emit(value::owned(result, context)?, parent.clone()),
                    context,
                )?;
            }
            Sink::Has(original, parent) => {
                let yes = match (&original.value, &val.value) {
                    (Value::Object(o), Value::String(k)) => o.contains_key(k),
                    (Value::Array(a), Value::Number(n)) => {
                        let index = value::array_index(n);
                        index >= 0 && (index as u128) < a.len() as u128
                    }
                    _ => return Err(RemeError::config("invalid jq has argument")),
                };
                self.push(
                    Task::Emit(value::owned(Value::Bool(yes), context)?, parent.clone()),
                    context,
                )?;
            }
            Sink::Access(access, parent) => {
                if matches!(access, Access::Iterate(_)) {
                    match &val.value {
                        Value::Array(_) => {
                            self.push(Task::Iterate(val, 0, None, parent.clone(), None), context)?
                        }
                        Value::Object(values) => {
                            let lease = context
                                .memory
                                .reserve(values.keys().map(|k| k.len() + 32).sum())?;
                            let keys = values.keys().cloned().collect();
                            self.push(
                                Task::Iterate(val, 0, Some(keys), parent.clone(), Some(lease)),
                                context,
                            )?;
                        }
                        _ => {
                            if !matches!(access, Access::Iterate(true)) {
                                return Err(RemeError::config(
                                    "jq iteration requires array or object",
                                ));
                            }
                        }
                    }
                } else {
                    let (index, optional) = match access {
                        Access::Field(k, o) => (Value::String(k.clone()), *o),
                        Access::Index(n, o) => (Value::from(*n), *o),
                        Access::Variable(name, o) => (
                            self.variables
                                .get(name)
                                .ok_or_else(|| RemeError::config("unknown jq variable"))?
                                .value
                                .clone(),
                            *o,
                        ),
                        _ => unreachable!(),
                    };
                    let selected = match (&val.value, &index) {
                        (Value::Object(o), Value::String(key)) => {
                            Some(o.get(key).unwrap_or(&Value::Null))
                        }
                        (Value::Null, _) => Some(&Value::Null),
                        (Value::Array(a), Value::Number(n)) => {
                            let n = value::array_index(n);
                            let index = if n < 0 {
                                (a.len() as i128) + n as i128
                            } else {
                                n as i128
                            };
                            Some(if index < 0 {
                                &Value::Null
                            } else {
                                a.get(index as usize).unwrap_or(&Value::Null)
                            })
                        }
                        _ => None,
                    };
                    if let Some(selected) = selected {
                        self.push(
                            Task::Emit(value::copy(selected, context)?, parent.clone()),
                            context,
                        )?
                    } else if !optional {
                        return Err(RemeError::config(
                            "jq access has incompatible input and index",
                        ));
                    }
                }
            }
        }
        Ok(None)
    }
    pub fn step(&mut self, context: &mut OperationContext) -> RemeResult<Option<Val>> {
        self.steps = self
            .steps
            .checked_add(1)
            .ok_or_else(|| RemeError::limit("jq VM steps"))?;
        if self.steps > context.limits.max_vm_steps {
            return Err(RemeError::limit("jq VM steps"));
        }
        let Some(task) = self.tasks.pop() else {
            return Ok(None);
        };
        match task {
            Task::Emit(val, sink) => return self.send(val, sink, context),
            Task::Eval(expression, input, sink) => match expression.as_ref() {
                Expression::Identity => return self.send(input, sink, context),
                Expression::Literal(value) => {
                    return self.send(value::copy(value, context)?, sink, context);
                }
                Expression::Variable(name) => {
                    return self.send(
                        self.variables
                            .get(name)
                            .ok_or_else(|| RemeError::config("unknown jq variable"))?
                            .clone(),
                        sink,
                        context,
                    );
                }
                Expression::Access(base, access) => self.push(
                    Task::Eval(
                        base.clone(),
                        input,
                        Arc::new(Sink::Access(access.clone(), sink)),
                    ),
                    context,
                )?,
                Expression::Pipe(left, right) => self.push(
                    Task::Eval(
                        left.clone(),
                        input,
                        Arc::new(Sink::Pipe(right.clone(), sink)),
                    ),
                    context,
                )?,
                Expression::Comma(left, right) => {
                    self.push(
                        Task::Eval(right.clone(), input.clone(), sink.clone()),
                        context,
                    )?;
                    self.push(Task::Eval(left.clone(), input, sink), context)?;
                }
                Expression::Conditional(condition, yes, no) => {
                    self.push(
                        Task::Eval(
                            condition.clone(),
                            input.clone(),
                            Arc::new(Sink::Conditional(yes.clone(), no.clone(), input, sink)),
                        ),
                        context,
                    )?;
                }
                Expression::Unary(op, e) => self.push(
                    Task::Eval(e.clone(), input, Arc::new(Sink::Unary(op.clone(), sink))),
                    context,
                )?,
                Expression::Binary(op, left, right) if op == "and" || op == "or" => {
                    self.push(
                        Task::Eval(
                            left.clone(),
                            input.clone(),
                            Arc::new(Sink::Logic(op.clone(), right.clone(), input, sink)),
                        ),
                        context,
                    )?;
                }
                Expression::Binary(op, left, right) if op == "//" => {
                    let state = Arc::new(FallbackState {
                        matched: AtomicBool::new(false),
                        _lease: context.memory.reserve(64)?,
                    });
                    self.push(
                        Task::Default(state.clone(), right.clone(), input.clone(), sink.clone()),
                        context,
                    )?;
                    self.push(
                        Task::Eval(left.clone(), input, Arc::new(Sink::Fallback(state, sink))),
                        context,
                    )?;
                }
                Expression::Binary(op, left, right) => {
                    let b = self.collector(context)?;
                    self.push(
                        Task::AfterBinaryRight(op.clone(), b, left.clone(), input.clone(), sink),
                        context,
                    )?;
                    self.push(
                        Task::Eval(right.clone(), input, Arc::new(Sink::Collect(b))),
                        context,
                    )?;
                }
                Expression::Array(None) => {
                    return self.send(value::owned(Value::Array(vec![]), context)?, sink, context);
                }
                Expression::Array(Some(e)) => {
                    let collector = self.collector(context)?;
                    self.push(Task::BuildArray(collector, sink), context)?;
                    self.push(
                        Task::Eval(e.clone(), input, Arc::new(Sink::Collect(collector))),
                        context,
                    )?;
                }
                Expression::Object(fields) => {
                    let size = fields
                        .iter()
                        .try_fold(std::mem::size_of::<ObjectState>(), |n, (key, _)| {
                            n.checked_add(
                                key.len()
                                    + std::mem::size_of::<(String, Collector)>()
                                    + std::mem::size_of::<usize>(),
                            )
                        })
                        .ok_or_else(|| RemeError::limit("jq object fields"))?;
                    let lease = context.memory.reserve(size)?;
                    self.push(
                        Task::ObjectFields(Box::new(ObjectState {
                            expression: expression.clone(),
                            input,
                            fields: Vec::with_capacity(fields.len()),
                            sink,
                            lease,
                        })),
                        context,
                    )?;
                }
                Expression::Call(name, args) => match name.as_str() {
                    "select" => self.push(
                        Task::Eval(
                            args[0].clone(),
                            input.clone(),
                            Arc::new(Sink::Select(input, sink)),
                        ),
                        context,
                    )?,
                    "has" => self.push(
                        Task::Eval(
                            args[0].clone(),
                            input.clone(),
                            Arc::new(Sink::Has(input, sink)),
                        ),
                        context,
                    )?,
                    "map" => {
                        if !input.value.is_array() {
                            return Err(RemeError::config("jq map requires an array"));
                        }
                        let collector = self.collector(context)?;
                        self.push(Task::BuildArray(collector, sink), context)?;
                        self.push(Task::Map(args[0].clone(), input, 0, collector), context)?;
                    }
                    "add" | "min" | "max" => {
                        if !input.value.is_array() {
                            return Err(RemeError::config("jq aggregate requires an array"));
                        }
                        self.push(Task::Fold(name.clone(), input, 0, None, sink), context)?;
                    }
                    "sort" | "sort_by" | "group_by" | "unique" | "unique_by" => {
                        let length = input
                            .value
                            .as_array()
                            .ok_or_else(|| RemeError::config("jq sort requires an array"))?
                            .len();
                        let lease = context.memory.reserve(
                            length
                                .checked_mul(128)
                                .ok_or_else(|| RemeError::limit("jq sorting"))?,
                        )?;
                        self.push(
                            Task::PrepareSort(Box::new(SortState {
                                input,
                                expression: args.first().cloned(),
                                position: 0,
                                values: vec![],
                                keys: vec![],
                                plan: None,
                                name: name.clone(),
                                sink,
                                _lease: lease,
                            })),
                            context,
                        )?;
                    }
                    _ => {
                        if let Some(result) = builtins::simple(name, &input, context)? {
                            return self.send(result, sink, context);
                        }
                    }
                },
            },
            Task::Default(state, right, input, sink) => {
                if !state.matched.load(AtomicOrdering::Relaxed) {
                    self.push(Task::Eval(right, input, sink), context)?
                }
            }
            Task::BuildArray(id, sink) => {
                let values = self.collected(id)?;
                return self.send(value::array(&values.values, context)?, sink, context);
            }
            Task::AfterBinaryRight(op, b, left, input, sink) => {
                let right = self.collected(b)?;
                if right.values.is_empty() {
                    return Ok(None);
                }
                let a = self.collector(context)?;
                self.push(Task::BuildBinary(op, a, right, sink), context)?;
                self.push(Task::Eval(left, input, Arc::new(Sink::Collect(a))), context)?;
            }
            Task::BuildBinary(op, a, right, sink) => {
                let left = self.collected(a)?;
                if !left.values.is_empty() {
                    self.push(Task::BinaryPairs(op, left, right, 0, 0, sink), context)?
                }
            }
            Task::BinaryPairs(op, left, right, i, j, sink) => {
                let result = builtins::binary(&op, &left.values[i], &right.values[j], context)?;
                let (next_i, next_j) = if i + 1 == left.values.len() {
                    (0, j + 1)
                } else {
                    (i + 1, j)
                };
                if next_j < right.values.len() {
                    self.push(
                        Task::BinaryPairs(op, left, right, next_i, next_j, sink.clone()),
                        context,
                    )?
                }
                return self.send(result, sink, context);
            }
            Task::ObjectFields(state) => {
                let Expression::Object(fields) = state.expression.as_ref() else {
                    unreachable!()
                };
                if let Some((_, expression)) = fields.get(state.fields.len()) {
                    let expression = expression.clone();
                    let input = state.input.clone();
                    let collector = self.collector(context)?;
                    self.push(Task::AfterObjectField(state, collector), context)?;
                    self.push(
                        Task::Eval(expression, input, Arc::new(Sink::Collect(collector))),
                        context,
                    )?;
                } else {
                    let indexes = vec![0; state.fields.len()];
                    self.push(
                        Task::ObjectProduct(state.fields, indexes, state.sink, state.lease),
                        context,
                    )?;
                }
            }
            Task::AfterObjectField(mut state, id) => {
                let Expression::Object(fields) = state.expression.as_ref() else {
                    unreachable!()
                };
                let key = fields[state.fields.len()].0.clone();
                let values = self.collected(id)?;
                if values.values.is_empty() {
                    return Ok(None);
                }
                state.fields.push((key, values));
                self.push(Task::ObjectFields(state), context)?;
            }
            Task::ObjectProduct(fields, mut indexes, sink, lease) => {
                let size = fields
                    .iter()
                    .enumerate()
                    .try_fold(48usize, |n, (i, (k, v))| {
                        n.checked_add(96 + k.len() + v.values[indexes[i]].size)
                    })
                    .ok_or_else(|| RemeError::limit("jq object"))?;
                let _temporary = context.memory.reserve(size)?;
                let mut result = Map::new();
                for (i, (key, values)) in fields.iter().enumerate() {
                    result.insert(key.clone(), values.values[indexes[i]].value.clone());
                }
                let result = value::owned(Value::Object(result), context)?;
                let mut more = false;
                for i in (0..indexes.len()).rev() {
                    indexes[i] += 1;
                    if indexes[i] < fields[i].1.values.len() {
                        more = true;
                        break;
                    }
                    indexes[i] = 0;
                }
                if more {
                    self.push(
                        Task::ObjectProduct(fields, indexes, sink.clone(), lease),
                        context,
                    )?
                }
                return self.send(result, sink, context);
            }
            Task::Iterate(input, index, keys, sink, lease) => {
                let selected = match (&input.value, &keys) {
                    (Value::Array(values), _) => values.get(index),
                    (Value::Object(values), Some(keys)) => {
                        keys.get(index).and_then(|key| values.get(key))
                    }
                    _ => None,
                };
                if let Some(selected) = selected {
                    let result = value::copy(selected, context)?;
                    self.push(
                        Task::Iterate(input, index + 1, keys, sink.clone(), lease),
                        context,
                    )?;
                    return self.send(result, sink, context);
                }
            }
            Task::Map(expression, input, index, collector) => {
                if let Some(item) = input.value.as_array().and_then(|a| a.get(index)) {
                    let item = value::copy(item, context)?;
                    self.push(
                        Task::Map(expression.clone(), input, index + 1, collector),
                        context,
                    )?;
                    self.push(
                        Task::Eval(expression, item, Arc::new(Sink::Collect(collector))),
                        context,
                    )?;
                }
            }
            Task::Fold(name, input, index, accumulator, sink) => {
                if let Some(item) = input.value.as_array().and_then(|a| a.get(index)) {
                    let item = value::copy(item, context)?;
                    let accumulated = if let Some(accumulator) = accumulator {
                        match name.as_str() {
                            "add" => builtins::binary("+", &accumulator, &item, context)?,
                            "min" => {
                                if builtins::compare(&accumulator.value, &item.value)
                                    == Ordering::Greater
                                {
                                    item
                                } else {
                                    accumulator
                                }
                            }
                            _ => {
                                if builtins::compare(&accumulator.value, &item.value)
                                    == Ordering::Less
                                {
                                    item
                                } else {
                                    accumulator
                                }
                            }
                        }
                    } else {
                        item
                    };
                    self.push(
                        Task::Fold(name, input, index + 1, Some(accumulated), sink),
                        context,
                    )?;
                } else {
                    return self.send(
                        accumulator.unwrap_or(value::owned(Value::Null, context)?),
                        sink,
                        context,
                    );
                }
            }
            Task::PrepareSort(mut state) => {
                let array = state.input.value.as_array().expect("sort array");
                if state.position == array.len() {
                    state.plan = Some(Merge::new(array.len()));
                    self.push(Task::Sort(state), context)?;
                } else {
                    let val = value::copy(&array[state.position], context)?;
                    if let Some(expression) = state.expression.clone() {
                        let collector = self.collector(context)?;
                        self.push(Task::AfterSortKey(state, val.clone(), collector), context)?;
                        self.push(
                            Task::Eval(expression, val, Arc::new(Sink::Collect(collector))),
                            context,
                        )?;
                    } else {
                        state.keys.push(Collector {
                            values: vec![val.clone()],
                            lease: context.memory.reserve(32)?,
                        });
                        state.values.push(val);
                        state.position += 1;
                        self.push(Task::PrepareSort(state), context)?;
                    }
                }
            }
            Task::AfterSortKey(mut state, val, id) => {
                state.keys.push(self.collected(id)?);
                state.values.push(val);
                state.position += 1;
                self.push(Task::PrepareSort(state), context)?;
            }
            Task::Sort(mut state) => {
                fn compare_keys(a: &Collector, b: &Collector) -> Ordering {
                    for (a, b) in a.values.iter().zip(&b.values) {
                        let o = builtins::compare(&a.value, &b.value);
                        if o != Ordering::Equal {
                            return o;
                        }
                    }
                    a.values.len().cmp(&b.values.len())
                }
                let keys = &state.keys;
                let plan = state.plan.as_mut().expect("jq merge");
                let cost = plan.advance(context.work_left, |a, b| {
                    (
                        compare_keys(&keys[a], &keys[b]),
                        keys[a]
                            .values
                            .iter()
                            .chain(&keys[b].values)
                            .map(|v| v.size)
                            .sum::<usize>()
                            .max(1),
                    )
                });
                context.spend_work(cost);
                if !plan.done() {
                    self.push(Task::Sort(state), context)?
                } else {
                    let mut values = Vec::new();
                    let mut group = Vec::new();
                    let mut previous: Option<usize> = None;
                    for &index in &plan.order {
                        let same = previous.is_some_and(|previous| {
                            compare_keys(&keys[previous], &keys[index]) == Ordering::Equal
                        });
                        if state.name == "group_by" {
                            if !same && !group.is_empty() {
                                values.push(value::array(&group, context)?);
                                group.clear();
                            }
                            group.push(state.values[index].clone());
                        } else if !state.name.starts_with("unique") || !same {
                            values.push(state.values[index].clone())
                        }
                        previous = Some(index);
                    }
                    if !group.is_empty() {
                        values.push(value::array(&group, context)?)
                    }
                    return self.send(value::array(&values, context)?, state.sink, context);
                }
            }
        }
        Ok(None)
    }
}

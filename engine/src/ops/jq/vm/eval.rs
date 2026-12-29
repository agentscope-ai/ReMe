//! Validate variable references and schedule one expression at a time.

use super::super::{
    builtins,
    parser::{Access, Expr, Expression},
    value::{self, Val},
};
use super::{Collector, FallbackState, Machine, ObjectState, Sink, SortState, Task};
use crate::{
    api::{RemeError, RemeResult},
    runtime::operation::OperationContext,
};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    sync::{Arc, atomic::AtomicBool},
};

pub(super) fn validate(expression: &Expr, variables: &BTreeMap<String, Val>) -> RemeResult<()> {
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

impl Machine {
    pub(super) fn eval(
        &mut self,
        expression: Expr,
        input: Val,
        sink: Arc<Sink>,
        context: &OperationContext,
    ) -> RemeResult<Option<Val>> {
        match expression.as_ref() {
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
        }
        Ok(None)
    }
}

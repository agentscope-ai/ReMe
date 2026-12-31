//! Route a produced value to the caller, a collector or the next continuation.

use super::super::{
    parser::{Access, Expr},
    value::{self, Val},
};
use super::{FallbackState, Machine, Task};
use crate::{
    api::{RemeError, RemeResult},
    runtime::operation::OperationContext,
};
use serde_json::Value;
use std::sync::{Arc, atomic::Ordering};

#[derive(Clone)]
pub(super) enum Sink {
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

impl Machine {
    pub(super) fn send(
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
                    state.matched.store(true, Ordering::Relaxed);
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
}

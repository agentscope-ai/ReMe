//! Resumable print, printf and substitution work.

use super::{Address, Machine, Scalar, StackItem, Val};
use crate::{
    api::{RemeError, RemeResult},
    ops::{format, search::Matcher},
    runtime::{MemoryLease, OwnedBytes, operation::OperationContext},
};
use serde_json::Value as Json;
use std::sync::Arc;

pub(super) enum Pending {
    Print {
        arguments: Vec<Val>,
        position: usize,
        separator: Val,
        ending: Val,
    },
    Format(format::Format, MemoryLease),
    Replace(Replacement),
}
pub(super) struct Replacement {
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

impl Machine {
    pub(super) fn start_substitution(
        &mut self,
        global: bool,
        context: &OperationContext,
    ) -> RemeResult<()> {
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
        Ok(())
    }

    pub(super) fn start_print(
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
    pub(super) fn pending_step(&mut self, context: &mut OperationContext) -> RemeResult<usize> {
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

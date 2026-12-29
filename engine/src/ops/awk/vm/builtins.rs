//! Binary operators and built-in functions that complete in a single instruction.

use super::{Machine, Scalar, Val};
use crate::{
    api::{RemeError, RemeResult},
    runtime::operation::OperationContext,
};
use std::cmp::Ordering;

impl Machine {
    pub(super) fn binary(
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
    pub(super) fn call(
        &mut self,
        name: &str,
        args: Vec<Val>,
        context: &OperationContext,
    ) -> RemeResult<Val> {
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
}

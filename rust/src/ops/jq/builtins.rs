use super::value::{self, Val};
use crate::{api::*, runtime::operation::OperationContext};
use serde_json::{Number, Value};
use std::cmp::Ordering;
pub(crate) fn compare(a: &Value, b: &Value) -> Ordering {
    fn rank(v: &Value) -> u8 {
        match v {
            Value::Null => 0,
            Value::Bool(_) => 1,
            Value::Number(_) => 2,
            Value::String(_) => 3,
            Value::Array(_) => 4,
            Value::Object(_) => 5,
        }
    }
    let order = rank(a).cmp(&rank(b));
    if order != Ordering::Equal {
        return order;
    }
    match (a, b) {
        (Value::Null, Value::Null) => Ordering::Equal,
        (Value::Bool(a), Value::Bool(b)) => a.cmp(b),
        (Value::Number(a), Value::Number(b)) => match (a.as_i64(), b.as_i64()) {
            (Some(a), Some(b)) => a.cmp(&b),
            _ => a
                .as_f64()
                .unwrap_or(0.0)
                .partial_cmp(&b.as_f64().unwrap_or(0.0))
                .unwrap_or(Ordering::Equal),
        },
        (Value::String(a), Value::String(b)) => a.cmp(b),
        (Value::Array(a), Value::Array(b)) => {
            for (a, b) in a.iter().zip(b) {
                let order = compare(a, b);
                if order != Ordering::Equal {
                    return order;
                }
            }
            a.len().cmp(&b.len())
        }
        (Value::Object(a), Value::Object(b)) => {
            let order = a.keys().cmp(b.keys());
            if order != Ordering::Equal {
                return order;
            }
            for (a, b) in a.values().zip(b.values()) {
                let order = compare(a, b);
                if order != Ordering::Equal {
                    return order;
                }
            }
            Ordering::Equal
        }
        _ => Ordering::Equal,
    }
}
fn number(value: f64) -> RemeResult<Value> {
    Number::from_f64(value)
        .map(Value::Number)
        .ok_or_else(|| RemeError::config("jq arithmetic produced a non-finite number"))
}
pub(crate) fn binary(op: &str, a: &Val, b: &Val, context: &OperationContext) -> RemeResult<Val> {
    let order = || compare(&a.value, &b.value);
    let result = match op {
        "==" => Value::Bool(order() == Ordering::Equal),
        "!=" => Value::Bool(order() != Ordering::Equal),
        "<" => Value::Bool(order() == Ordering::Less),
        ">" => Value::Bool(order() == Ordering::Greater),
        "<=" => Value::Bool(order() != Ordering::Greater),
        ">=" => Value::Bool(order() != Ordering::Less),
        "+" => match (&a.value, &b.value) {
            (Value::Null, _) => return Ok(b.clone()),
            (_, Value::Null) => return Ok(a.clone()),
            (Value::String(a), Value::String(b)) => {
                if a.len()
                    .checked_add(b.len())
                    .is_none_or(|n| n > context.limits.max_json_value_bytes)
                {
                    return Err(RemeError::limit("jq string"));
                }
                Value::String(format!("{a}{b}"))
            }
            (Value::Array(a), Value::Array(b)) => {
                let size = a
                    .len()
                    .checked_add(b.len())
                    .and_then(|n| n.checked_mul(48))
                    .ok_or_else(|| RemeError::limit("jq array"))?;
                let _temporary = context.memory.reserve(size)?;
                Value::Array(a.iter().chain(b).cloned().collect())
            }
            (Value::Object(a), Value::Object(b)) => {
                let mut result = a.clone();
                result.extend(b.clone());
                Value::Object(result)
            }
            (Value::Number(a), Value::Number(b)) => {
                if let (Some(a), Some(b)) = (a.as_i64(), b.as_i64()) {
                    Value::Number(Number::from(
                        a.checked_add(b)
                            .ok_or_else(|| RemeError::limit("jq integer"))?,
                    ))
                } else {
                    number(a.as_f64().unwrap_or(0.0) + b.as_f64().unwrap_or(0.0))?
                }
            }
            _ => return Err(RemeError::config("incompatible jq addition")),
        },
        "-" | "*" | "/" | "%" => {
            let a = a
                .value
                .as_f64()
                .ok_or_else(|| RemeError::config("jq arithmetic needs numbers"))?;
            let b = b
                .value
                .as_f64()
                .ok_or_else(|| RemeError::config("jq arithmetic needs numbers"))?;
            if op == "%" {
                // jq truncates and saturates both operands to signed integers.
                let (a, b) = (a as i64, b as i64);
                if b == 0 {
                    return Err(RemeError::config("jq division by zero"));
                }
                Value::from(if b == -1 { 0 } else { a % b })
            } else {
                if op == "/" && b == 0.0 {
                    return Err(RemeError::config("jq division by zero"));
                }
                number(match op {
                    "-" => a - b,
                    "*" => a * b,
                    _ => a / b,
                })?
            }
        }
        _ => return Err(RemeError::config("unsupported jq binary operator")),
    };
    value::owned(result, context)
}
pub(crate) fn simple(
    name: &str,
    input: &Val,
    context: &OperationContext,
) -> RemeResult<Option<Val>> {
    let result = match name {
        "empty" => return Ok(None),
        "values" => return Ok((!input.value.is_null()).then(|| input.clone())),
        "not" => Value::Bool(!value::truthy(&input.value)),
        "type" => Value::String(
            match input.value {
                Value::Null => "null",
                Value::Bool(_) => "boolean",
                Value::Number(_) => "number",
                Value::String(_) => "string",
                Value::Array(_) => "array",
                Value::Object(_) => "object",
            }
            .into(),
        ),
        "length" => match &input.value {
            Value::Null => Value::from(0),
            Value::String(s) => Value::from(s.chars().count()),
            Value::Array(v) => Value::from(v.len()),
            Value::Object(v) => Value::from(v.len()),
            Value::Number(n) => number(n.as_f64().unwrap_or(0.0).abs())?,
            _ => return Err(RemeError::config("jq length is undefined for this value")),
        },
        "keys" => match &input.value {
            Value::Array(a) => Value::Array((0..a.len()).map(Value::from).collect()),
            Value::Object(o) => Value::Array(o.keys().cloned().map(Value::String).collect()),
            _ => return Err(RemeError::config("jq keys requires array or object")),
        },
        "tostring" => Value::String(if let Value::String(s) = &input.value {
            s.clone()
        } else {
            serde_json::to_string(&input.value).map_err(|e| RemeError::config(e.to_string()))?
        }),
        "tonumber" => {
            if input.value.is_number() {
                return Ok(Some(input.clone()));
            } else if let Value::String(s) = &input.value {
                let n: Value = serde_json::from_str(s)
                    .map_err(|_| RemeError::config("invalid jq numeric string"))?;
                if !n.is_number() {
                    return Err(RemeError::config("jq tonumber requires a number"));
                }
                n
            } else {
                return Err(RemeError::config("jq tonumber requires string or number"));
            }
        }
        _ => return Err(RemeError::config("unsupported jq builtin")),
    };
    Ok(Some(value::owned(result, context)?))
}

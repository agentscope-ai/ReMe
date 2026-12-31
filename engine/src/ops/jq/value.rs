use crate::{
    api::*,
    runtime::{MemoryLease, operation::OperationContext},
};
use serde_json::Value;
use std::sync::Arc;
pub(crate) struct JsonValue {
    pub value: Value,
    pub size: usize,
    _lease: MemoryLease,
}
pub(crate) type Val = Arc<JsonValue>;
const VALUE_BYTES: usize = 48;

pub(crate) fn weight(value: &Value, depth: usize, maximum: usize) -> RemeResult<usize> {
    if depth > maximum {
        return Err(RemeError::limit("JSON depth"));
    }
    let mut size = VALUE_BYTES;
    match value {
        Value::String(s) => {
            size = size
                .checked_add(s.len())
                .ok_or_else(|| RemeError::limit("JSON size"))?
        }
        Value::Array(values) => {
            for value in values {
                size = size
                    .checked_add(weight(value, depth + 1, maximum)?)
                    .ok_or_else(|| RemeError::limit("JSON size"))?
            }
        }
        Value::Object(values) => {
            for (key, value) in values {
                size = size
                    .checked_add(96 + key.len())
                    .and_then(|n| n.checked_add(weight(value, depth + 1, maximum).ok()?))
                    .ok_or_else(|| RemeError::limit("JSON size"))?;
            }
        }
        _ => {}
    }
    Ok(size)
}
pub(crate) fn owned(value: Value, context: &OperationContext) -> RemeResult<Val> {
    let size = weight(&value, 0, context.limits.max_value_depth)?;
    check_size(&value, context)?;
    let lease = context.memory.reserve(size)?;
    Ok(Arc::new(JsonValue {
        value,
        size,
        _lease: lease,
    }))
}
pub(crate) fn copy(value: &Value, context: &OperationContext) -> RemeResult<Val> {
    let size = weight(value, 0, context.limits.max_value_depth)?;
    check_size(value, context)?;
    let lease = context.memory.reserve(size)?;
    Ok(Arc::new(JsonValue {
        value: value.clone(),
        size,
        _lease: lease,
    }))
}
pub(crate) fn array(values: &[Val], context: &OperationContext) -> RemeResult<Val> {
    let size = values
        .iter()
        .try_fold(VALUE_BYTES, |n, v| n.checked_add(v.size))
        .ok_or_else(|| RemeError::limit("JSON array"))?;
    let lease = context.memory.reserve(size)?;
    let value = Value::Array(values.iter().map(|v| v.value.clone()).collect());
    weight(&value, 0, context.limits.max_value_depth)?;
    check_size(&value, context)?;
    Ok(Arc::new(JsonValue {
        value,
        size,
        _lease: lease,
    }))
}
pub(crate) fn truthy(value: &Value) -> bool {
    !matches!(value, Value::Null | Value::Bool(false))
}
pub(crate) fn array_index(number: &serde_json::Number) -> i64 {
    number
        .as_i64()
        .unwrap_or_else(|| number.as_f64().unwrap_or(0.0) as i64)
}

fn decode(
    bytes: &[u8],
    estimated: usize,
    depth: usize,
    limits: &RemeOperationLimits,
) -> RemeResult<(Value, usize)> {
    let value: Value = serde_json::from_slice(bytes)
        .map_err(|e| RemeError::config(format!("invalid JSON input: {e}")))?;
    let size = weight(&value, depth, limits.max_value_depth)?;
    if size > estimated {
        return Err(RemeError::limit("JSON parser workspace"));
    }
    Ok((value, size))
}

pub(crate) fn parse(bytes: &[u8], estimated: usize, context: &OperationContext) -> RemeResult<Val> {
    let lease = context.memory.reserve(estimated)?;
    let (value, size) = decode(bytes, estimated, 0, &context.limits)?;
    check_size(&value, context)?;
    Ok(Arc::new(JsonValue {
        value,
        size,
        _lease: lease,
    }))
}

/// Build the final jq -s array under one lease, including unused vector capacity.
pub(super) struct Slurp {
    values: Vec<Value>,
    encoded: usize,
    size: usize,
    lease: MemoryLease,
}

impl Slurp {
    pub fn new(context: &OperationContext) -> RemeResult<Self> {
        if context.limits.max_json_value_bytes < 2 {
            return Err(RemeError::limit("slurped JSON array bytes"));
        }
        Ok(Self {
            values: Vec::new(),
            encoded: 2,
            size: VALUE_BYTES,
            lease: context.memory.reserve(VALUE_BYTES)?,
        })
    }

    pub fn push(
        &mut self,
        bytes: &[u8],
        estimated: usize,
        limits: &RemeOperationLimits,
    ) -> RemeResult<()> {
        self.lease.grow(estimated)?;
        let (value, size) = decode(bytes, estimated, 1, limits)?;
        self.encoded = self
            .encoded
            .checked_add(encoded_size(&value, false, 0)?)
            .and_then(|n| n.checked_add(usize::from(!self.values.is_empty())))
            .filter(|n| *n <= limits.max_json_value_bytes)
            .ok_or_else(|| RemeError::limit("slurped JSON array bytes"))?;
        self.size = self
            .size
            .checked_add(size)
            .ok_or_else(|| RemeError::limit("JSON array"))?;

        // Replace the parser workspace with the retained value and spare slots.
        let len = self.values.len();
        let mut slots = self.values.capacity() - len;
        if slots == 0 {
            slots = len.max(1);
        }
        let spare = (slots - 1).saturating_mul(std::mem::size_of::<Value>());
        if self.lease.resize(self.size.saturating_add(spare)).is_err() {
            slots = 1;
            self.lease.resize(self.size)?;
        }
        self.values
            .try_reserve_exact(slots)
            .map_err(|_| RemeError::limit("JSON array"))?;
        self.values.push(value);
        Ok(())
    }

    pub fn finish(self) -> Val {
        Arc::new(JsonValue {
            value: Value::Array(self.values),
            size: self.size,
            _lease: self.lease,
        })
    }
}

fn check_size(value: &Value, context: &OperationContext) -> RemeResult<()> {
    if encoded_size(value, false, 0)? > context.limits.max_json_value_bytes {
        return Err(RemeError::limit("JSON value bytes"));
    }
    Ok(())
}
pub(crate) fn encoded_size(value: &Value, pretty: bool, depth: usize) -> RemeResult<usize> {
    fn string_size(s: &str) -> usize {
        2 + s
            .bytes()
            .map(|b| {
                if matches!(b, b'"' | b'\\' | 8 | 9 | 10 | 12 | 13) {
                    2
                } else if b < 32 {
                    6
                } else {
                    1
                }
            })
            .sum::<usize>()
    }
    let mut size = match value {
        Value::Null => 4,
        Value::Bool(true) => 4,
        Value::Bool(false) => 5,
        Value::Number(n) => n.to_string().len(),
        Value::String(s) => string_size(s),
        Value::Array(_) | Value::Object(_) => 2,
    };
    match value {
        Value::Array(values) => {
            for (index, value) in values.iter().enumerate() {
                let extra = encoded_size(value, pretty, depth + 1)?
                    + usize::from(index > 0)
                    + if pretty { 2 * (depth + 1) + 1 } else { 0 };
                size = size
                    .checked_add(extra)
                    .ok_or_else(|| RemeError::limit("JSON encoding"))?;
            }
        }
        Value::Object(values) => {
            for (index, (key, value)) in values.iter().enumerate() {
                let extra = string_size(key)
                    + 1
                    + usize::from(pretty)
                    + encoded_size(value, pretty, depth + 1)?
                    + usize::from(index > 0)
                    + if pretty { 2 * (depth + 1) + 1 } else { 0 };
                size = size
                    .checked_add(extra)
                    .ok_or_else(|| RemeError::limit("JSON encoding"))?;
            }
        }
        _ => {}
    }
    if pretty
        && (matches!(value,Value::Array(v) if !v.is_empty())
            || matches!(value,Value::Object(v) if !v.is_empty()))
    {
        size += depth * 2 + 1
    }
    Ok(size)
}

use super::error::exception;
use crate::api::RemeError;
use pyo3::{
    prelude::*,
    types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple},
};
use serde_json::{Map, Number, Value};
struct Budget {
    nodes: usize,
    bytes: usize,
}
impl Budget {
    fn consume(&mut self, depth: usize, bytes: usize) -> Result<(), RemeError> {
        self.nodes += 1;
        self.bytes = self
            .bytes
            .checked_add(bytes)
            .ok_or_else(|| RemeError::limit("Python configuration"))?;
        if depth > 64 || self.nodes > 32768 || self.bytes > 4194304 {
            return Err(RemeError::limit("Python configuration"));
        }
        Ok(())
    }
}
fn convert(
    value: &Bound<'_, PyAny>,
    depth: usize,
    budget: &mut Budget,
) -> Result<Value, RemeError> {
    budget.consume(depth, 32)?;
    if value.is_none() {
        return Ok(Value::Null);
    }
    if value.is_instance_of::<PyBool>() {
        return value
            .extract::<bool>()
            .map(Value::Bool)
            .map_err(|_| RemeError::config("invalid boolean"));
    }
    if value.is_instance_of::<PyInt>() {
        if let Ok(number) = value.extract::<i64>() {
            return Ok(Value::Number(number.into()));
        }
        if let Ok(number) = value.extract::<u64>() {
            return Ok(Value::Number(number.into()));
        }
        return Err(RemeError::config(
            "configuration integer is outside 64-bit range",
        ));
    }
    if value.is_instance_of::<PyFloat>() {
        let number = value
            .extract::<f64>()
            .map_err(|_| RemeError::config("invalid floating point value"))?;
        return Number::from_f64(number)
            .map(Value::Number)
            .ok_or_else(|| RemeError::config("configuration numbers must be finite"));
    }
    if let Ok(text) = value.cast::<PyString>() {
        let text = text
            .to_str()
            .map_err(|_| RemeError::config("configuration strings must be UTF-8"))?;
        budget.consume(depth, text.len())?;
        return Ok(Value::String(text.into()));
    }
    if let Ok(bytes) = value.cast::<PyBytes>() {
        if bytes.as_bytes().len() > 32768 {
            return Err(RemeError::limit("configuration byte sequence"));
        }
        budget.nodes += bytes.as_bytes().len();
        budget.consume(depth, bytes.as_bytes().len() * 32)?;
        return Ok(Value::Array(
            bytes.as_bytes().iter().map(|b| Value::from(*b)).collect(),
        ));
    }
    if let Ok(object) = value.cast::<PyDict>() {
        if object.len() > 32768 {
            return Err(RemeError::limit("configuration fields"));
        }
        let mut output = Map::new();
        for (key, value) in object {
            let key = key
                .cast::<PyString>()
                .map_err(|_| RemeError::config("configuration keys must be strings"))?;
            let key = key
                .to_str()
                .map_err(|_| RemeError::config("configuration keys must be UTF-8"))?;
            budget.consume(depth, key.len())?;
            output.insert(key.into(), convert(&value, depth + 1, budget)?);
        }
        return Ok(Value::Object(output));
    }
    if let Ok(values) = value.cast::<PyList>() {
        if values.len() > 32768 {
            return Err(RemeError::limit("configuration list"));
        }
        return values
            .iter()
            .map(|v| convert(&v, depth + 1, budget))
            .collect::<Result<Vec<_>, _>>()
            .map(Value::Array);
    }
    if let Ok(values) = value.cast::<PyTuple>() {
        if values.len() > 32768 {
            return Err(RemeError::limit("configuration tuple"));
        }
        return values
            .iter()
            .map(|v| convert(&v, depth + 1, budget))
            .collect::<Result<Vec<_>, _>>()
            .map(Value::Array);
    }
    Err(RemeError::config(
        "configuration accepts only plain scalar, bytes, dict, list and tuple values",
    ))
}
pub(crate) fn configuration(py: Python<'_>, value: Option<&Bound<'_, PyDict>>) -> PyResult<Value> {
    match value {
        None => Ok(Value::Object(Map::new())),
        Some(value) => convert(value.as_any(), 0, &mut Budget { nodes: 0, bytes: 0 })
            .map_err(|e| exception(py, e)),
    }
}
pub(crate) fn model<T: serde::de::DeserializeOwned>(
    py: Python<'_>,
    value: Option<&Bound<'_, PyDict>>,
) -> PyResult<T> {
    serde_json::from_value(configuration(py, value)?)
        .map_err(|e| exception(py, RemeError::config(e.to_string())))
}

/// Limit sequence allocation before copying Python strings into the engine.
#[derive(Clone, Copy)]
pub(super) struct StringLimits {
    pub count: usize,
    pub item_bytes: usize,
    pub total_bytes: usize,
}

impl StringLimits {
    /// Concrete iteration bypasses Python subclass __iter__ and __len__ overrides.
    pub fn extract(self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
        if let Ok(values) = value.cast::<PyList>() {
            self.collect(py, values.iter(), values.len())
        } else if let Ok(values) = value.cast::<PyTuple>() {
            self.collect(py, values.iter(), values.len())
        } else {
            Err(exception(
                py,
                RemeError::config("expected a list or tuple of strings"),
            ))
        }
    }

    fn collect<'py>(
        self,
        py: Python<'py>,
        values: impl Iterator<Item = Bound<'py, PyAny>>,
        length: usize,
    ) -> PyResult<Vec<String>> {
        if length > self.count {
            return Err(exception(py, RemeError::limit("string count")));
        }
        let mut result = Vec::new();
        let mut total = 0usize;
        for item in values {
            let item = item
                .cast::<PyString>()
                .map_err(|_| exception(py, RemeError::config("expected a string")))?;
            let text = item.to_str()?;
            total = total
                .checked_add(text.len())
                .filter(|length| *length <= self.total_bytes)
                .ok_or_else(|| exception(py, RemeError::limit("string bytes")))?;
            if text.len() > self.item_bytes {
                return Err(exception(py, RemeError::limit("string bytes")));
            }
            result.push(text.to_owned());
        }
        Ok(result)
    }
}

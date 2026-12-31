use crate::{
    api::*,
    runtime::{MemoryLease, operation::OperationContext},
};
use std::{borrow::Cow, cmp::Ordering, sync::Arc};
pub(crate) enum Kind {
    Uninitialized,
    Number(f64),
    Text(String),
    NumericText(String, f64),
}
pub(crate) struct Scalar {
    pub kind: Kind,
    _lease: MemoryLease,
}
pub(crate) type Val = Arc<Scalar>;
impl Scalar {
    pub fn uninitialized(context: &OperationContext) -> RemeResult<Val> {
        Ok(Arc::new(Self {
            kind: Kind::Uninitialized,
            _lease: context.memory.reserve(64)?,
        }))
    }
    pub fn number(number: f64, context: &OperationContext) -> RemeResult<Val> {
        if !number.is_finite() {
            return Err(RemeError::config("awk arithmetic must remain finite"));
        }
        Ok(Arc::new(Self {
            kind: Kind::Number(number),
            _lease: context.memory.reserve(64)?,
        }))
    }
    pub fn text(text: &str, from_input: bool, context: &OperationContext) -> RemeResult<Val> {
        if text.len() > context.limits.max_record_bytes {
            return Err(RemeError::limit("awk string"));
        }
        let lease = context.memory.reserve(text.len() + 64)?;
        let number = if from_input {
            text.trim_matches(|c: char| c.is_ascii_whitespace())
                .parse::<f64>()
                .ok()
                .filter(|n| n.is_finite())
        } else {
            None
        };
        Ok(Arc::new(Self {
            kind: if let Some(number) = number {
                Kind::NumericText(text.into(), number)
            } else {
                Kind::Text(text.into())
            },
            _lease: lease,
        }))
    }
    pub fn string(&self) -> Cow<'_, str> {
        match &self.kind {
            Kind::Uninitialized => Cow::Borrowed(""),
            Kind::Text(s) | Kind::NumericText(s, _) => Cow::Borrowed(s),
            Kind::Number(n) => Cow::Owned(if *n == 0.0 { "0".into() } else { n.to_string() }),
        }
    }
    pub fn numeric(&self) -> bool {
        matches!(
            self.kind,
            Kind::Uninitialized | Kind::Number(_) | Kind::NumericText(_, _)
        )
    }
    pub fn number_value(&self) -> f64 {
        match &self.kind {
            Kind::Uninitialized => 0.0,
            Kind::Number(n) | Kind::NumericText(_, n) => *n,
            Kind::Text(s) => prefix_number(s),
        }
    }
    pub fn truthy(&self) -> bool {
        match &self.kind {
            Kind::Uninitialized => false,
            Kind::Number(n) | Kind::NumericText(_, n) => *n != 0.0,
            Kind::Text(s) => !s.is_empty(),
        }
    }
    pub fn compare(&self, other: &Self) -> Ordering {
        if self.numeric() && other.numeric() {
            self.number_value()
                .partial_cmp(&other.number_value())
                .unwrap_or(Ordering::Equal)
        } else {
            self.string().cmp(&other.string())
        }
    }
}
fn prefix_number(text: &str) -> f64 {
    let text = text.trim_start_matches(|c: char| c.is_ascii_whitespace());
    let bytes = text.as_bytes();
    let mut i = 0;
    if bytes.get(i).is_some_and(|b| *b == b'+' || *b == b'-') {
        i += 1
    }
    let mut digits = 0;
    while bytes.get(i).is_some_and(u8::is_ascii_digit) {
        i += 1;
        digits += 1
    }
    if bytes.get(i) == Some(&b'.') {
        i += 1;
        while bytes.get(i).is_some_and(u8::is_ascii_digit) {
            i += 1;
            digits += 1
        }
    }
    if digits == 0 {
        return 0.0;
    }
    let mantissa = i;
    if bytes.get(i).is_some_and(|b| *b == b'e' || *b == b'E') {
        i += 1;
        if bytes.get(i).is_some_and(|b| *b == b'+' || *b == b'-') {
            i += 1
        }
        let start = i;
        while bytes.get(i).is_some_and(u8::is_ascii_digit) {
            i += 1
        }
        if start == i {
            i = mantissa
        }
    }
    text[..i]
        .parse::<f64>()
        .ok()
        .filter(|n| n.is_finite())
        .unwrap_or(0.0)
}

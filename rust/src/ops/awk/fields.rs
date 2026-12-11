use super::value::{Scalar, Val};
use crate::{
    api::*,
    ops::search::Matcher,
    runtime::{MemoryLease, operation::OperationContext},
};
use std::sync::Arc;
pub(crate) struct Fields {
    pub record: Val,
    pub values: Vec<Val>,
    lease: MemoryLease,
}
pub(crate) fn split(
    text: &str,
    separator: &str,
    matcher: Option<&Arc<Matcher>>,
    context: &OperationContext,
) -> RemeResult<(Vec<Val>, MemoryLease)> {
    let mut values = Vec::new();
    let mut lease = context.memory.reserve(0)?;
    if text.is_empty() {
        return Ok((values, lease));
    }
    let mut add = |text: &str| -> RemeResult<()> {
        lease.grow(32)?;
        values.push(Scalar::text(text, true, context)?);
        Ok(())
    };
    if separator == " " {
        for part in text.split_ascii_whitespace() {
            add(part)?
        }
    } else if separator.is_empty() {
        for ch in text.chars() {
            let mut bytes = [0; 4];
            add(ch.encode_utf8(&mut bytes))?
        }
    } else if separator.chars().count() == 1 {
        for part in text.split(separator) {
            add(part)?
        }
    } else {
        let matcher = matcher.ok_or_else(|| RemeError::state("missing awk field matcher"))?;
        let mut start = 0;
        for matched in matcher.regex().find_iter(text.as_bytes()) {
            if matched.is_empty() {
                continue;
            }
            add(text
                .get(start..matched.start())
                .ok_or_else(|| RemeError::config("awk field boundary must preserve UTF-8"))?)?;
            start = matched.end();
        }
        add(text
            .get(start..)
            .ok_or_else(|| RemeError::config("awk field boundary must preserve UTF-8"))?)?;
    }
    Ok((values, lease))
}
impl Fields {
    pub fn new(context: &OperationContext) -> RemeResult<Self> {
        Ok(Self {
            record: Scalar::text("", true, context)?,
            values: vec![],
            lease: context.memory.reserve(0)?,
        })
    }
    pub fn set_record(
        &mut self,
        record: Val,
        separator: &str,
        matcher: Option<&Arc<Matcher>>,
        context: &OperationContext,
    ) -> RemeResult<()> {
        let (values, lease) = split(&record.string(), separator, matcher, context)?;
        self.record = record;
        self.values = values;
        self.lease = lease;
        Ok(())
    }
    pub fn get(&self, index: usize, zero: &Val) -> Val {
        if index == 0 {
            self.record.clone()
        } else {
            self.values.get(index - 1).unwrap_or(zero).clone()
        }
    }
    pub fn set(
        &mut self,
        index: usize,
        value: Val,
        separator: &str,
        context: &OperationContext,
    ) -> RemeResult<()> {
        if index == 0 {
            return Err(RemeError::state("use set_record for $0"));
        }
        if index > self.values.len() {
            self.resize(index, context)?;
        }
        self.values[index - 1] = value;
        self.rebuild(separator, context)
    }
    pub fn resize(&mut self, count: usize, context: &OperationContext) -> RemeResult<()> {
        let bytes = |capacity: usize| {
            capacity
                .checked_mul(32)
                .ok_or_else(|| RemeError::limit("awk fields"))
        };
        // Truncation retains Vec capacity. Charge that buffer once, including
        // subsequent regrowth, instead of accumulating every historical resize.
        self.lease
            .resize(bytes(self.values.capacity().max(count))?)?;
        self.values
            .try_reserve_exact(count.saturating_sub(self.values.len()))
            .map_err(|_| RemeError::limit("awk fields"))?;
        self.lease.resize(bytes(self.values.capacity())?)?;
        if count > self.values.len() {
            let zero = Scalar::text("", true, context)?;
            self.values.resize(count, zero);
        } else {
            self.values.truncate(count)
        }
        Ok(())
    }
    pub fn rebuild(&mut self, separator: &str, context: &OperationContext) -> RemeResult<()> {
        let size = self
            .values
            .iter()
            .try_fold(0usize, |n, v| n.checked_add(v.string().len()))
            .and_then(|n| {
                n.checked_add(
                    separator
                        .len()
                        .saturating_mul(self.values.len().saturating_sub(1)),
                )
            })
            .filter(|n| *n <= context.limits.max_record_bytes)
            .ok_or_else(|| RemeError::limit("awk record"))?;
        let _temporary = context.memory.reserve(size)?;
        let mut text = String::with_capacity(size);
        for (i, value) in self.values.iter().enumerate() {
            if i > 0 {
                text.push_str(separator)
            }
            text.push_str(&value.string());
        }
        self.record = Scalar::text(&text, true, context)?;
        Ok(())
    }
}

//! Reads and assignments for scalars, array entries and record fields.

use super::{Address, Array, Machine, Slot, Val, integer};
use crate::{
    api::{RemeError, RemeResult},
    ops::search::Matcher,
    runtime::operation::OperationContext,
};
use std::{collections::BTreeMap, sync::Arc};

impl Machine {
    pub(super) fn variable(&mut self, name: &str, context: &OperationContext) -> RemeResult<Val> {
        match name {
            "NR" => return self.number(self.nr as f64, context),
            "FNR" => return self.number(self.fnr as f64, context),
            "NF" => return self.number(self.fields.values.len() as f64, context),
            "FILENAME" => return Ok(self.filename.clone()),
            _ => {}
        }
        if self.arrays.contains_key(name) {
            return Err(RemeError::config("awk array used as scalar"));
        }
        if let Some(slot) = self.variables.get(name) {
            return Ok(slot.value.clone());
        }
        self.variable_store(name, self.uninitialized.clone(), context)?;
        Ok(self.uninitialized.clone())
    }
    pub(super) fn variable_store(
        &mut self,
        name: &str,
        value: Val,
        context: &OperationContext,
    ) -> RemeResult<()> {
        match name {
            "NR" => {
                self.nr = integer(&value)? as u64;
                return Ok(());
            }
            "FNR" => {
                self.fnr = integer(&value)? as u64;
                return Ok(());
            }
            "NF" => {
                self.fields.resize(integer(&value)?, context)?;
                let separator = self.variable("OFS", context)?.string().into_owned();
                self.fields.rebuild(&separator, context)?;
                return Ok(());
            }
            "FILENAME" => {
                self.filename = value;
                return Ok(());
            }
            _ => {}
        }
        if self.arrays.contains_key(name) {
            return Err(RemeError::config("awk array assigned a scalar"));
        }
        if let Some(slot) = self.variables.get_mut(name) {
            slot.value = value
        } else {
            let lease = context.memory.reserve(name.len() + 128)?;
            self.variables.insert(
                name.to_owned(),
                Slot {
                    value,
                    _lease: lease,
                },
            );
        }
        Ok(())
    }
    pub(super) fn array(
        &mut self,
        name: &str,
        context: &OperationContext,
    ) -> RemeResult<&mut Array> {
        if self.variables.contains_key(name) {
            return Err(RemeError::config("awk scalar used as an array"));
        }
        if !self.arrays.contains_key(name) {
            let lease = context.memory.reserve(name.len() + 128)?;
            self.arrays.insert(
                name.into(),
                Array {
                    values: BTreeMap::new(),
                    _lease: lease,
                },
            );
        }
        Ok(self.arrays.get_mut(name).expect("array"))
    }
    pub(super) fn array_store(
        &mut self,
        name: &str,
        key: &str,
        value: Val,
        context: &OperationContext,
    ) -> RemeResult<()> {
        let array = self.array(name, context)?;
        if let Some(slot) = array.values.get_mut(key) {
            slot.value = value
        } else {
            let lease = context.memory.reserve(key.len() + 128)?;
            array.values.insert(
                key.into(),
                Slot {
                    value,
                    _lease: lease,
                },
            );
        }
        Ok(())
    }
    pub(super) fn load(
        &mut self,
        address: &Address,
        context: &OperationContext,
    ) -> RemeResult<Val> {
        match address {
            Address::Variable(name) => self.variable(name, context),
            Address::Field(index) => Ok(self.fields.get(*index, &self.empty)),
            Address::Array(name, key) => {
                let key = key.string();
                let default = self.uninitialized.clone();
                let array = self.array(name, context)?;
                if let Some(slot) = array.values.get(key.as_ref()) {
                    Ok(slot.value.clone())
                } else {
                    self.array_store(name, &key, default.clone(), context)?;
                    Ok(default)
                }
            }
        }
    }
    pub(super) fn store(
        &mut self,
        address: Address,
        value: Val,
        context: &OperationContext,
    ) -> RemeResult<()> {
        match address {
            Address::Variable(name) => self.variable_store(&name, value, context),
            Address::Array(name, key) => self.array_store(&name, &key.string(), value, context),
            Address::Field(0) => {
                let (separator, matcher) = self.separator(context)?;
                self.fields
                    .set_record(value, &separator, matcher.as_ref(), context)
            }
            Address::Field(index) => {
                let separator = self.variable("OFS", context)?.string().into_owned();
                self.fields.set(index, value, &separator, context)
            }
        }
    }
    pub(super) fn pattern(
        &mut self,
        pattern: &str,
        context: &OperationContext,
    ) -> RemeResult<Arc<Matcher>> {
        if let Some(matcher) = self.patterns.get(pattern) {
            return Ok(matcher.clone());
        }
        if self.patterns.len() >= 64 {
            return Err(RemeError::limit("awk regex cache"));
        }
        let matcher = Arc::new(Matcher::new(pattern, false, false, context)?);
        self.patterns.insert(pattern.into(), matcher.clone());
        Ok(matcher)
    }
    pub(super) fn separator(
        &mut self,
        context: &OperationContext,
    ) -> RemeResult<(String, Option<Arc<Matcher>>)> {
        let separator = self.variable("FS", context)?.string().into_owned();
        let matcher = if separator.chars().count() > 1 {
            Some(self.pattern(&separator, context)?)
        } else {
            None
        };
        Ok((separator, matcher))
    }
}

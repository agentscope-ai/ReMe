//! Shared ownership rules for mutable native objects exposed to Python.
use super::error::exception;
use crate::api::{RemeError, RemeResult};
use pyo3::prelude::*;
use std::sync::{Mutex, MutexGuard};

pub(super) struct Handle<T> {
    value: Mutex<Option<T>>,
    name: &'static str,
}
impl<T: Send> Handle<T> {
    pub fn new(value: T, name: &'static str) -> Self {
        Self {
            value: Mutex::new(Some(value)),
            name,
        }
    }
    fn lock(&self) -> RemeResult<MutexGuard<'_, Option<T>>> {
        self.value
            .try_lock()
            .map_err(|_| RemeError::state(format!("ReMe {} is already running", self.name)))
    }
    pub fn with<R: Send>(
        &self,
        py: Python<'_>,
        work: impl FnOnce(&mut T) -> RemeResult<R> + Send,
    ) -> PyResult<R> {
        py.detach(|| {
            let mut guard = self.lock()?;
            work(
                guard
                    .as_mut()
                    .ok_or_else(|| RemeError::state(format!("ReMe {} is closed", self.name)))?,
            )
        })
        .map_err(|error| exception(py, error))
    }
    pub fn close(&self, py: Python<'_>) -> PyResult<()> {
        // Dropping the native object releases its state and stream leases without Python callbacks.
        py.detach(|| {
            self.lock()?.take();
            Ok(())
        })
        .map_err(|error| exception(py, error))
    }
}

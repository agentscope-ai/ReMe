use super::{convert, error::exception, handle::Handle, stream::Stream};
use crate::{RemeEngine, api::*};
use pyo3::{prelude::*, types::PyDict};

fn parse_operation(
    py: Python<'_>,
    operation: &str,
    configuration: Option<&Bound<'_, PyDict>>,
    limits: Option<&Bound<'_, PyDict>>,
) -> PyResult<(RemeOperation, serde_json::Value, RemeOperationLimits)> {
    Ok((
        RemeOperation::parse(operation).map_err(|e| exception(py, e))?,
        convert::configuration(py, configuration)?,
        convert::model(py, limits)?,
    ))
}

type Limits = std::collections::BTreeMap<String, u64>;

fn numeric_limits(py: Python<'_>, limits: impl serde::Serialize) -> PyResult<Limits> {
    let value = serde_json::to_value(limits)
        .map_err(|e| exception(py, RemeError::config(e.to_string())))?;
    Ok(value
        .as_object()
        .expect("limits are structs")
        .iter()
        .filter_map(|(name, value)| value.as_u64().map(|n| (name.clone(), n)))
        .collect())
}

#[pyclass(name = "RemeEngine", module = "reme_engine", frozen)]
pub(crate) struct Engine {
    engine: RemeEngine,
}
#[pymethods]
impl Engine {
    #[staticmethod]
    #[pyo3(signature=(engine_limits=None, operation_limits=None))]
    fn resolve_limits(
        py: Python<'_>,
        engine_limits: Option<&Bound<'_, PyDict>>,
        operation_limits: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<(Limits, Limits)> {
        let engine: RemeEngineLimits = convert::model(py, engine_limits)?;
        let mut operation: RemeOperationLimits = convert::model(py, operation_limits)?;
        engine
            .validate()
            .and_then(|()| operation.validate())
            .map_err(|e| exception(py, e))?;
        operation.max_state_bytes = operation
            .max_state_bytes
            .map(|limit| limit.min(engine.max_state_bytes));
        Ok((numeric_limits(py, engine)?, numeric_limits(py, operation)?))
    }
    #[new]
    #[pyo3(signature=(engine_limits=None))]
    fn new(py: Python<'_>, engine_limits: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let limits = convert::model(py, engine_limits)?;
        let engine = py
            .detach(|| RemeEngine::new(limits))
            .map_err(|e| exception(py, e))?;
        Ok(Self { engine })
    }
    #[pyo3(signature=(operation,configuration=None,operation_limits=None))]
    fn open(
        &self,
        py: Python<'_>,
        operation: &str,
        configuration: Option<&Bound<'_, PyDict>>,
        operation_limits: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Stream> {
        let (operation, configuration, limits) =
            parse_operation(py, operation, configuration, operation_limits)?;
        let stream = py
            .detach(|| self.engine.open(operation, configuration, limits))
            .map_err(|e| exception(py, e))?;
        Ok(Stream {
            inner: Handle::new(stream, "stream"),
        })
    }
    #[pyo3(signature=(operation,configuration=None,operation_limits=None))]
    fn validate(
        &self,
        py: Python<'_>,
        operation: &str,
        configuration: Option<&Bound<'_, PyDict>>,
        operation_limits: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let (operation, configuration, limits) =
            parse_operation(py, operation, configuration, operation_limits)?;
        py.detach(|| self.engine.validate(operation, configuration, limits))
            .map_err(|e| exception(py, e))
    }
    #[getter]
    fn allocated_bytes(&self) -> usize {
        self.engine.allocated_bytes()
    }
    #[getter]
    fn active_streams(&self) -> usize {
        self.engine.active_streams()
    }
    fn close(&self) {
        self.engine.close()
    }
    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __exit__(
        &self,
        _exception_type: &Bound<'_, PyAny>,
        _exception: &Bound<'_, PyAny>,
        _traceback: &Bound<'_, PyAny>,
    ) {
        self.close()
    }
}

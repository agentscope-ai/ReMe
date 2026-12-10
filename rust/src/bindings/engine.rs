use super::{convert, error::exception, stream::Stream, handle::Handle};
use crate::{RemeEngine, api::*};
use pyo3::{prelude::*, types::PyDict};
#[pyclass(name = "RemeEngine", module = "reme_engine", frozen)]
pub(crate) struct Engine {
    engine: RemeEngine,
}
#[pymethods]
impl Engine {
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
        let operation = RemeOperation::parse(operation).map_err(|e| exception(py, e))?;
        let configuration = convert::configuration(py, configuration)?;
        let limits = convert::model(py, operation_limits)?;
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
        let operation = RemeOperation::parse(operation).map_err(|e| exception(py, e))?;
        let configuration = convert::configuration(py, configuration)?;
        let limits = convert::model(py, operation_limits)?;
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

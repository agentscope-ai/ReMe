use crate::api::*;
use pyo3::{
    prelude::*,
    types::{PyBytes, PyTuple},
};

#[pyclass(name = "RemeEngineInfo", module = "reme_engine", frozen)]
pub(crate) struct EngineInfo {
    inner: RemeEngineInfo,
}
impl From<RemeEngineInfo> for EngineInfo {
    fn from(inner: RemeEngineInfo) -> Self {
        Self { inner }
    }
}
#[pymethods]
impl EngineInfo {
    #[getter]
    fn protocol_version(&self) -> u32 {
        self.inner.protocol_version
    }
    #[getter]
    fn package_version(&self) -> &str {
        self.inner.package_version
    }
    #[getter]
    fn supported_operations<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.inner.supported_operations)
    }
    #[getter]
    fn supported_features<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.inner.supported_features)
    }
    fn __repr__(&self) -> String {
        format!(
            "RemeEngineInfo(protocol_version={}, package_version='{}', operations={})",
            self.inner.protocol_version,
            self.inner.package_version,
            self.inner.supported_operations.len()
        )
    }
}
#[pyclass(name = "RemeMatchEvent", module = "reme_engine", frozen, get_all)]
pub(crate) struct MatchEvent {
    pub path: String,
    pub line_number: u64,
    pub text: String,
}
#[pyclass(name = "RemeContextEvent", module = "reme_engine", frozen, get_all)]
pub(crate) struct ContextEvent {
    pub path: String,
    pub line_number: u64,
    pub text: String,
}
#[pyclass(name = "RemeCountsEvent", module = "reme_engine", frozen, get_all)]
pub(crate) struct CountsEvent {
    pub lines: u64,
    pub words: u64,
    pub bytes: u64,
}
#[pyclass(name = "RemeSearchFileEvent", module = "reme_engine", frozen, get_all)]
pub(crate) struct SearchFileEvent {
    pub path: String,
    pub selected_lines: u64,
}
#[pyclass(name = "RemeBatch", module = "reme_engine", frozen)]
pub(crate) struct Batch {
    consumed: usize,
    output: Py<PyBytes>,
    events: Py<PyTuple>,
    status: Option<i32>,
    busy: bool,
    done: bool,
    stop_scope: Option<&'static str>,
}
impl Batch {
    pub fn from_native(py: Python<'_>, batch: RemeBatch) -> PyResult<Self> {
        let mut events = Vec::<Py<PyAny>>::with_capacity(batch.events.len());
        for event in batch.events {
            events.push(match event {
                RemeEvent::Match {
                    path,
                    line_number,
                    text,
                } => Py::new(
                    py,
                    MatchEvent {
                        path,
                        line_number,
                        text,
                    },
                )?
                .into_any(),
                RemeEvent::Context {
                    path,
                    line_number,
                    text,
                } => Py::new(
                    py,
                    ContextEvent {
                        path,
                        line_number,
                        text,
                    },
                )?
                .into_any(),
                RemeEvent::Counts {
                    lines,
                    words,
                    bytes,
                } => Py::new(
                    py,
                    CountsEvent {
                        lines,
                        words,
                        bytes,
                    },
                )?
                .into_any(),
                RemeEvent::SearchFile {
                    path,
                    selected_lines,
                } => Py::new(
                    py,
                    SearchFileEvent {
                        path,
                        selected_lines,
                    },
                )?
                .into_any(),
            });
        }
        Ok(Self {
            consumed: batch.consumed,
            output: PyBytes::new(py, &batch.output).unbind(),
            events: PyTuple::new(py, events)?.unbind(),
            status: batch.status,
            busy: batch.busy,
            done: batch.done,
            stop_scope: batch.stop_scope.map(|scope| match scope {
                RemeStopScope::Input => "input",
                RemeStopScope::Operation => "operation",
            }),
        })
    }
}
#[pymethods]
impl Batch {
    #[getter]
    fn consumed(&self) -> usize {
        self.consumed
    }
    #[getter]
    fn output<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.output.bind(py).clone()
    }
    #[getter]
    fn events<'py>(&self, py: Python<'py>) -> Bound<'py, PyTuple> {
        self.events.bind(py).clone()
    }
    #[getter]
    fn status(&self) -> Option<i32> {
        self.status
    }
    #[getter]
    fn busy(&self) -> bool {
        self.busy
    }
    #[getter]
    fn done(&self) -> bool {
        self.done
    }
    #[getter]
    fn stop_scope(&self) -> Option<&'static str> {
        self.stop_scope
    }
    fn __repr__(&self, py: Python<'_>) -> String {
        format!(
            "RemeBatch(consumed={}, output_bytes={}, events={}, status={:?}, busy={}, done={})",
            self.consumed,
            self.output.bind(py).as_bytes().len(),
            self.events.bind(py).len(),
            self.status,
            self.busy,
            self.done
        )
    }
}

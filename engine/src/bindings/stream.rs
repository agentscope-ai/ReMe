use super::{handle::Handle, models::Batch};
use crate::{RemeStream, api::*};
use pyo3::{
    prelude::*,
    types::{PyBytes, PyTuple},
};

#[pyclass(name = "RemeStream", module = "reme_engine", frozen)]
pub(crate) struct Stream {
    pub(super) inner: Handle<RemeStream>,
}
impl Stream {
    fn step(
        &self,
        py: Python<'_>,
        work: impl FnOnce(&mut RemeStream) -> RemeResult<RemeBatch> + Send,
    ) -> PyResult<Batch> {
        Batch::from_native(py, self.inner.with(py, work)?)
    }
}
#[pymethods]
impl Stream {
    #[getter]
    fn operation(&self, py: Python<'_>) -> PyResult<&'static str> {
        self.inner.with(py, |stream| Ok(stream.operation().name()))
    }
    fn feed(&self, py: Python<'_>, input_bytes: &Bound<'_, PyBytes>) -> PyResult<Batch> {
        let input = input_bytes.as_bytes();
        self.step(py, |stream| stream.feed(input))
    }
    fn drain(&self, py: Python<'_>) -> PyResult<Batch> {
        self.step(py, |stream| stream.drain())
    }
    fn finish(&self, py: Python<'_>) -> PyResult<Batch> {
        self.step(py, |stream| stream.finish())
    }
    fn begin_file(&self, py: Python<'_>, logical_path: &str) -> PyResult<()> {
        self.inner
            .with(py, |stream| stream.begin_file(logical_path))
    }
    fn end_file(&self, py: Python<'_>) -> PyResult<Batch> {
        self.step(py, |stream| stream.end_file())
    }
    fn wants(&self, py: Python<'_>) -> PyResult<Option<usize>> {
        self.inner.with(py, |stream| stream.wants())
    }
    fn feed_inputs(
        &self,
        py: Python<'_>,
        chunks: &Bound<'_, PyTuple>,
    ) -> PyResult<(Vec<usize>, Batch)> {
        let count = chunks.len();
        self.inner
            .with(py, |stream| stream.check_input_count(count))?;
        let mut slices = Vec::with_capacity(count);
        for i in 0..count {
            slices.push(chunks.get_borrowed_item(i)?.extract::<&[u8]>()?);
        }
        let (consumed, batch) = self.inner.with(py, |stream| stream.feed_inputs(&slices))?;
        Ok((consumed, Batch::from_native(py, batch)?))
    }
    fn feed_input(
        &self,
        py: Python<'_>,
        input_index: usize,
        input_bytes: &Bound<'_, PyBytes>,
    ) -> PyResult<Batch> {
        let input = input_bytes.as_bytes();
        self.step(py, |stream| stream.feed_input(input_index, input))
    }
    fn end_input(&self, py: Python<'_>, input_index: usize) -> PyResult<Batch> {
        self.step(py, |stream| stream.end_input(input_index))
    }
    fn cancel(&self, py: Python<'_>) -> PyResult<()> {
        self.inner.with(py, |stream| {
            stream.cancel();
            Ok(())
        })
    }
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        self.inner.close(py)
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __exit__(
        &self,
        py: Python<'_>,
        _exception_type: &Bound<'_, PyAny>,
        _exception: &Bound<'_, PyAny>,
        _traceback: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        self.close(py)
    }
}

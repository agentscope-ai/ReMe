use std::path::PathBuf;

use pyo3::{exceptions::PyValueError, prelude::*};

use crate::tools::{self, ImageDetail};

#[pyfunction]
pub(super) fn apply_patch(py: Python<'_>, workspace: PathBuf, patch: String) -> PyResult<String> {
    Ok(py.detach(|| tools::apply_patch(&workspace, &patch))?)
}

#[pyclass(frozen, name = "ImagePreview", module = "reme_engine", get_all)]
pub(super) struct ImagePreview {
    image_url: String,
    width: u32,
    height: u32,
}

#[pyfunction]
#[pyo3(signature = (data, *, detail = "high"))]
pub(super) fn view_image_bytes(
    py: Python<'_>,
    data: &[u8],
    detail: &str,
) -> PyResult<ImagePreview> {
    let detail = match detail {
        "high" => ImageDetail::High,
        "original" => ImageDetail::Original,
        _ => return Err(PyValueError::new_err("detail must be 'high' or 'original'")),
    };
    let preview = py.detach(|| tools::view_image_bytes(data, detail))?;
    Ok(ImagePreview {
        image_url: preview.image_url,
        width: preview.width,
        height: preview.height,
    })
}

#[pyclass(frozen, module = "reme_engine")]
pub(super) struct PatchEdit(tools::FileEdit);

#[pymethods]
impl PatchEdit {
    #[getter]
    fn path(&self) -> &str {
        &self.0.path
    }
    #[getter]
    fn destination(&self) -> Option<&str> {
        self.0.destination.as_deref()
    }
    #[getter]
    fn kind(&self) -> &str {
        self.0.kind
    }
    fn render(&self, py: Python<'_>, original: String) -> PyResult<String> {
        Ok(py.detach(|| self.0.render(&original))?)
    }
}

#[pyfunction]
pub(super) fn parse_patch(py: Python<'_>, patch: String) -> PyResult<Vec<PatchEdit>> {
    Ok(py
        .detach(|| tools::parse_patch(&patch))?
        .into_iter()
        .map(PatchEdit)
        .collect())
}

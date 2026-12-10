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
#[pyo3(signature = (workspace, path, *, detail = "high"))]
pub(super) fn view_image(
    py: Python<'_>,
    workspace: PathBuf,
    path: PathBuf,
    detail: &str,
) -> PyResult<ImagePreview> {
    let detail = match detail {
        "high" => ImageDetail::High,
        "original" => ImageDetail::Original,
        _ => return Err(PyValueError::new_err("detail must be 'high' or 'original'")),
    };
    let preview = py.detach(|| tools::view_image(&workspace, &path, detail))?;
    Ok(ImagePreview {
        image_url: preview.image_url,
        width: preview.width,
        height: preview.height,
    })
}

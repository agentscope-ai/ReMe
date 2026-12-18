//! All Python objects and GIL handling are confined to this module.
mod convert;
mod engine;
mod error;
mod fulltext;
mod handle;
mod models;
mod stream;
mod tools;
mod watcher;
use pyo3::prelude::*;

#[pyfunction]
fn engine_info() -> models::EngineInfo {
    crate::api::engine_info().into()
}

#[pymodule]
fn reme_engine(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add_function(wrap_pyfunction!(engine_info, module)?)?;
    module.add_function(wrap_pyfunction!(tools::apply_patch, module)?)?;
    module.add_function(wrap_pyfunction!(tools::view_image_bytes, module)?)?;
    module.add_class::<tools::ImagePreview>()?;
    module.add_class::<tools::PatchEdit>()?;
    module.add_function(wrap_pyfunction!(tools::parse_patch, module)?)?;
    module.add_class::<engine::Engine>()?;
    module.add_class::<watcher::FileWatcher>()?;
    module.add_class::<watcher::Stamp>()?;
    module.add_class::<watcher::Change>()?;
    module.add_class::<watcher::Delta>()?;
    module.add_class::<watcher::WatchError>()?;
    module.add_class::<watcher::JsonlWatcher>()?;
    module.add_class::<watcher::Batch>()?;
    module.add_class::<watcher::Chunk>()?;
    module.add_class::<fulltext::Index>()?;
    module.add_class::<fulltext::Update>()?;
    module.add_class::<fulltext::IndexHit>()?;
    module.add_class::<fulltext::IndexStats>()?;
    module.add_class::<stream::Stream>()?;
    module.add_class::<models::Batch>()?;
    module.add_class::<models::EngineInfo>()?;
    module.add_class::<models::MatchEvent>()?;
    module.add_class::<models::ContextEvent>()?;
    module.add_class::<models::CountsEvent>()?;
    module.add_class::<models::SearchFileEvent>()?;
    module.add(
        "RemeEngineError",
        module.py().get_type::<error::RemeEngineError>(),
    )?;
    Ok(())
}

//! Python owns scheduling and persistence. Scans and checkpoint I/O release the GIL.
mod files;
mod jsonl;

use std::io;
use std::path::PathBuf;

use pyo3::{exceptions::PyValueError, prelude::*, types::PyTuple};

use super::handle::Handle;
use crate::watcher::{self, ScanScope, WatchOptions};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<files::FileWatcher>()?;
    module.add_class::<Stamp>()?;
    module.add_class::<files::Change>()?;
    module.add_class::<files::Delta>()?;
    module.add_class::<WatchError>()?;
    module.add_class::<jsonl::JsonlWatcher>()?;
    module.add_class::<jsonl::Batch>()?;
    module.add_class::<jsonl::Chunk>()
}

fn checked<T>(result: io::Result<T>) -> PyResult<T> {
    result.map_err(|error| match error.kind() {
        io::ErrorKind::InvalidInput | io::ErrorKind::InvalidData => {
            PyValueError::new_err(error.to_string())
        }
        _ => error.into(),
    })
}

impl<T: Send> Handle<T> {
    fn with_io<R: Send>(
        &self,
        py: Python<'_>,
        work: impl FnOnce(&mut T) -> io::Result<R> + Send,
    ) -> PyResult<R> {
        checked(self.with(py, |watcher| Ok(work(watcher)))?)
    }
}

fn scope<'a>(
    files: Option<&'a [PathBuf]>,
    subtrees: Option<&'a [PathBuf]>,
) -> PyResult<ScanScope<'a>> {
    match (files, subtrees) {
        (None, None) => Ok(ScanScope::Full),
        (Some(files), None) => Ok(ScanScope::Files(files)),
        (None, Some(roots)) => Ok(ScanScope::Subtrees(roots)),
        _ => Err(PyValueError::new_err("specify either files or subtrees")),
    }
}

fn options(
    recursive: bool,
    pattern: Option<String>,
    suffixes: Option<Vec<String>>,
    filenames: Option<Vec<String>>,
) -> WatchOptions {
    WatchOptions {
        recursive,
        pattern,
        suffixes: suffixes.unwrap_or_default(),
        filenames: filenames.unwrap_or_default(),
    }
}

#[pyclass(name = "RemeFileStamp", module = "reme_engine", frozen, get_all)]
#[derive(Clone)]
struct Stamp {
    identity: (u64, u64),
    size: u64,
    mtime_ns: i128,
}

impl From<watcher::FileStamp> for Stamp {
    fn from(stamp: watcher::FileStamp) -> Self {
        Self {
            identity: stamp.identity,
            size: stamp.size,
            mtime_ns: stamp.mtime_ns,
        }
    }
}

#[pyclass(name = "RemeWatchError", module = "reme_engine", frozen, get_all)]
struct WatchError {
    path: PathBuf,
    message: String,
    errno: Option<i32>,
}

fn errors(py: Python<'_>, errors: &[watcher::WatchError]) -> PyResult<Py<PyTuple>> {
    Ok(PyTuple::new(
        py,
        errors.iter().map(|e| WatchError {
            path: e.path.clone(),
            message: e.error.to_string(),
            errno: e.error.raw_os_error(),
        }),
    )?
    .unbind())
}

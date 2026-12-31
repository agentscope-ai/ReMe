//! File metadata snapshots and deltas.
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

use pyo3::{prelude::*, types::PyTuple};

use super::{Stamp, checked, errors, options, scope};
use crate::bindings::handle::Handle;
use crate::watcher::{self, ChangeKind, RemeFileWatcher};

#[pyclass(name = "RemeFileChange", module = "reme_engine", frozen, get_all)]
pub(super) struct Change {
    path: PathBuf,
    kind: &'static str,
    before: Option<Stamp>,
    after: Option<Stamp>,
}

impl From<watcher::FileChange> for Change {
    fn from(change: watcher::FileChange) -> Self {
        Self {
            path: change.path,
            kind: match change.kind {
                ChangeKind::Added => "added",
                ChangeKind::Modified => "modified",
                ChangeKind::Replaced => "replaced",
                ChangeKind::Deleted => "deleted",
            },
            before: change.before.map(Stamp::from),
            after: change.after.map(Stamp::from),
        }
    }
}

#[pyclass(name = "RemeFileDelta", module = "reme_engine", frozen, get_all)]
pub(super) struct Delta {
    changes: Py<PyTuple>,
    errors: Py<PyTuple>,
}

/// Poll metadata under one directory. The first full poll establishes a baseline.
#[pyclass(name = "RemeFileWatcher", module = "reme_engine", frozen)]
pub(super) struct FileWatcher {
    inner: Handle<RemeFileWatcher>,
    cancelled: AtomicBool,
}

#[pymethods]
impl FileWatcher {
    #[new]
    #[pyo3(signature=(root, *, recursive=true, pattern=None, suffixes=None, filenames=None))]
    fn new(
        py: Python<'_>,
        root: PathBuf,
        recursive: bool,
        pattern: Option<String>,
        suffixes: Option<Vec<String>>,
        filenames: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let options = options(recursive, pattern, suffixes, filenames);
        let watcher = checked(py.detach(|| RemeFileWatcher::new(root, options)))?;
        Ok(Self {
            inner: Handle::new(watcher, "file watcher"),
            cancelled: AtomicBool::new(false),
        })
    }

    #[pyo3(signature=(*, files=None, subtrees=None))]
    fn poll(
        &self,
        py: Python<'_>,
        files: Option<Vec<PathBuf>>,
        subtrees: Option<Vec<PathBuf>>,
    ) -> PyResult<Delta> {
        let scope = scope(files.as_deref(), subtrees.as_deref())?;
        let delta = self.inner.with_io(py, |watcher| {
            self.cancelled.store(false, Ordering::Relaxed);
            watcher.poll_scope(scope, || self.cancelled.load(Ordering::Relaxed))
        })?;
        Ok(Delta {
            changes: PyTuple::new(py, delta.changes.into_iter().map(Change::from))?.unbind(),
            errors: errors(py, &delta.errors)?,
        })
    }

    fn snapshot(&self, py: Python<'_>) -> PyResult<BTreeMap<PathBuf, Stamp>> {
        self.inner.with(py, |watcher| {
            Ok(watcher
                .snapshot()
                .iter()
                .map(|(path, stamp)| (path.clone(), Stamp::from(*stamp)))
                .collect())
        })
    }

    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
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
        _ty: &Bound<'_, PyAny>,
        _exc: &Bound<'_, PyAny>,
        _tb: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        self.close(py)
    }
}

//! Python owns scheduling and persistence. Scans and checkpoint I/O release the GIL.
use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyBytes, PyDict, PyTuple},
};

use super::{convert, handle::Handle};
use crate::watcher::{
    self, ChangeKind, RemeFileWatcher, RemeJsonlWatcher, ScanScope, WatchOptions,
};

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
pub(super) struct Stamp {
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

#[pyclass(name = "RemeWatchError", module = "reme_engine", frozen, get_all)]
pub(super) struct WatchError {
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

// A chunk is a read-only view of the batch. Only the bytes requested by Python
// cross the language boundary. The original bytes remain available to validate ack.
#[pyclass(name = "RemeJsonlChunk", module = "reme_engine", frozen)]
pub(super) struct Chunk {
    batch: Arc<watcher::JsonlBatch>,
    index: usize,
}

impl Chunk {
    fn native(&self) -> &watcher::JsonlChunk {
        &self.batch.chunks()[self.index]
    }
}

#[pymethods]
impl Chunk {
    #[getter]
    fn path(&self) -> &Path {
        self.native().path()
    }
    #[getter]
    fn stamp(&self) -> Stamp {
        self.native().stamp().into()
    }
    #[getter]
    fn start(&self) -> u64 {
        self.native().start()
    }
    #[getter]
    fn end(&self) -> u64 {
        self.native().end()
    }
    #[getter]
    fn reset(&self) -> bool {
        self.native().reset()
    }
    #[getter]
    fn data(&self) -> &[u8] {
        self.native().bytes()
    }

    fn cursor_at(&self, offset: u64) -> PyResult<Vec<u8>> {
        let cursor = checked(self.native().cursor_at(offset))?;
        checked(serde_json::to_vec(&cursor).map_err(Into::into))
    }
}

#[pyclass(name = "RemeJsonlBatch", module = "reme_engine", frozen)]
pub(super) struct Batch {
    inner: Arc<watcher::JsonlBatch>,
    #[pyo3(get)]
    chunks: Py<PyTuple>,
    #[pyo3(get)]
    errors: Py<PyTuple>,
}

#[pymethods]
impl Batch {
    #[getter]
    fn id(&self) -> u64 {
        self.inner.id()
    }
    #[getter]
    fn has_more(&self) -> bool {
        self.inner.has_more
    }
}

/// Poll newline-terminated records. Commit only after the caller has handled them.
#[pyclass(name = "RemeJsonlWatcher", module = "reme_engine", frozen)]
pub(super) struct JsonlWatcher {
    inner: Handle<RemeJsonlWatcher>,
    cancelled: AtomicBool,
}

#[pymethods]
impl JsonlWatcher {
    #[new]
    #[pyo3(signature=(root, *, recursive=true, pattern=None, suffixes=None, filenames=None, limits=None))]
    fn new(
        py: Python<'_>,
        root: PathBuf,
        recursive: bool,
        pattern: Option<String>,
        suffixes: Option<Vec<String>>,
        filenames: Option<Vec<String>>,
        limits: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let options = options(recursive, pattern, suffixes, filenames);
        let limits = convert::model(py, limits)?;
        let watcher = checked(py.detach(|| RemeJsonlWatcher::new(root, options, limits)))?;
        Ok(Self {
            inner: Handle::new(watcher, "JSONL watcher"),
            cancelled: AtomicBool::new(false),
        })
    }

    fn baseline(&self, py: Python<'_>) -> PyResult<()> {
        self.inner.with_io(py, |watcher| {
            self.cancelled.store(false, Ordering::Relaxed);
            watcher.baseline(|| self.cancelled.load(Ordering::Relaxed))
        })
    }

    #[pyo3(signature=(*, files=None, subtrees=None))]
    fn poll(
        &self,
        py: Python<'_>,
        files: Option<Vec<PathBuf>>,
        subtrees: Option<Vec<PathBuf>>,
    ) -> PyResult<Batch> {
        let scope = scope(files.as_deref(), subtrees.as_deref())?;
        let inner = Arc::new(self.inner.with_io(py, |watcher| {
            self.cancelled.store(false, Ordering::Relaxed);
            watcher.poll_scope(scope, || self.cancelled.load(Ordering::Relaxed))
        })?);
        let chunks = PyTuple::new(
            py,
            (0..inner.chunks().len()).map(|index| Chunk {
                batch: inner.clone(),
                index,
            }),
        )?
        .unbind();
        Ok(Batch {
            errors: errors(py, &inner.errors)?,
            inner,
            chunks,
        })
    }

    #[pyo3(signature=(batch, offsets=None))]
    fn ack(
        &self,
        py: Python<'_>,
        batch: &Batch,
        offsets: Option<BTreeMap<PathBuf, u64>>,
    ) -> PyResult<()> {
        self.inner.with_io(py, |watcher| {
            let offsets = offsets.unwrap_or_else(|| batch.inner.end_offsets());
            watcher.ack(&batch.inner, &offsets)
        })
    }

    #[pyo3(signature=(batch, offsets=None))]
    fn candidate(
        &self,
        py: Python<'_>,
        batch: &Batch,
        offsets: Option<BTreeMap<PathBuf, u64>>,
    ) -> PyResult<Vec<u8>> {
        self.inner.with_io(py, |watcher| {
            let offsets = offsets.unwrap_or_else(|| batch.inner.end_offsets());
            let candidate = watcher.candidate(&batch.inner, &offsets)?;
            Ok(serde_json::to_vec(&candidate)?)
        })
    }

    fn checkpoint(&self, py: Python<'_>) -> PyResult<Vec<u8>> {
        self.inner
            .with_io(py, |watcher| Ok(serde_json::to_vec(watcher.checkpoint())?))
    }

    #[getter]
    fn root(&self, py: Python<'_>) -> PyResult<PathBuf> {
        self.inner
            .with_io(py, |watcher| Ok(watcher.checkpoint().root.clone()))
    }

    /// Replace the journal's acknowledged files without exposing checkpoint metadata.
    fn restore_files(&self, py: Python<'_>, files: &Bound<'_, PyBytes>) -> PyResult<()> {
        let data = files.as_bytes();
        self.inner.with_io(py, |watcher| {
            watcher.restore(watcher::JsonlCheckpoint {
                root: watcher.checkpoint().root.clone(),
                files: serde_json::from_slice(data)?,
                resume_after: None,
            })
        })
    }

    fn restore(&self, py: Python<'_>, checkpoint: &Bound<'_, PyBytes>) -> PyResult<()> {
        let data = checkpoint.as_bytes();
        self.inner.with_io(py, |watcher| {
            let state = serde_json::from_slice(data)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            watcher.restore(state)
        })
    }

    #[pyo3(signature=(path, cursor=None))]
    fn previous_record(
        &self,
        py: Python<'_>,
        path: PathBuf,
        cursor: Option<&Bound<'_, PyBytes>>,
    ) -> PyResult<Option<Vec<u8>>> {
        let candidate = cursor
            .map(|data| serde_json::from_slice(data.as_bytes()))
            .transpose()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.inner.with_io(py, |watcher| {
            let cursor = candidate
                .as_ref()
                .or_else(|| watcher.checkpoint().files.get(&path));
            match cursor {
                Some(cursor) => watcher.previous_record(&path, cursor),
                None => Ok(None),
            }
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

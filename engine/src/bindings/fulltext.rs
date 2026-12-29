use super::{
    convert::{self, StringLimits},
    error::exception,
    handle::Handle,
};
use crate::fulltext::{MAX_KEY_BYTES, MAX_STOPWORD_BYTES, MAX_STOPWORD_LIST_BYTES, MAX_STOPWORDS};
use crate::{RemeIndex, RemeIndexConfig, RemeIndexLimits, RemeIndexStats, RemeTokenizer, api::*};
use pyo3::{
    prelude::*,
    types::{PyBytes, PyDict, PyString, PyTuple},
};

const STOPWORDS: StringLimits = StringLimits {
    count: MAX_STOPWORDS,
    item_bytes: MAX_STOPWORD_BYTES,
    total_bytes: MAX_STOPWORD_LIST_BYTES,
};

#[pyclass(name = "RemeIndex", module = "reme_engine", frozen)]
pub(crate) struct Index {
    inner: Handle<RemeIndex>,
    document_keys: StringLimits,
}
#[pymethods]
impl Index {
    #[new]
    #[pyo3(signature=(*, tokenizer=None, encoding=None, lowercase=None, split_identifiers=None, stopwords=None, k1=None, b=None, index_limits=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        tokenizer: Option<&str>,
        encoding: Option<&str>,
        lowercase: Option<bool>,
        split_identifiers: Option<bool>,
        stopwords: Option<&Bound<'_, PyAny>>,
        k1: Option<f64>,
        b: Option<f64>,
        index_limits: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let defaults = RemeIndexConfig::default();
        let tokenizer = match tokenizer {
            None => defaults.tokenizer,
            Some("regex") => RemeTokenizer::Regex,
            Some("jieba") => RemeTokenizer::Jieba,
            _ => {
                return Err(exception(
                    py,
                    RemeError::config("tokenizer must be regex or jieba"),
                ));
            }
        };
        let configuration = RemeIndexConfig {
            tokenizer,
            encoding: encoding.map_or(defaults.encoding, str::to_owned),
            lowercase: lowercase.unwrap_or(defaults.lowercase),
            split_identifiers: split_identifiers.unwrap_or(defaults.split_identifiers),
            stopwords: match stopwords {
                None => defaults.stopwords,
                Some(words) => STOPWORDS.extract(py, words)?,
            },
            k1: k1.unwrap_or(defaults.k1),
            b: b.unwrap_or(defaults.b),
        };
        let limits: RemeIndexLimits = convert::model(py, index_limits)?;
        let document_keys = StringLimits {
            count: limits.max_documents,
            item_bytes: MAX_KEY_BYTES,
            total_bytes: limits.max_index_bytes,
        };
        let index = py
            .detach(|| RemeIndex::new(configuration, limits))
            .map_err(|error| exception(py, error))?;
        Ok(Self {
            inner: Handle::new(index, "index"),
            document_keys,
        })
    }
    fn empty_like(&self, py: Python<'_>) -> PyResult<Self> {
        let index = self.inner.with(py, |index| index.empty_like())?;
        Ok(Self {
            inner: Handle::new(index, "index"),
            document_keys: self.document_keys,
        })
    }
    fn upsert(&self, py: Python<'_>, document: &str, content: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(bytes) = content.cast::<PyBytes>() {
            let bytes = bytes.as_bytes();
            self.inner.with(py, |index| index.upsert(document, bytes))
        } else if let Ok(text) = content.cast::<PyString>() {
            let text = text.to_str()?;
            self.inner
                .with(py, |index| index.upsert_text(document, text))
        } else {
            Err(exception(
                py,
                RemeError::config("content must be bytes or str"),
            ))
        }
    }
    fn delete(&self, py: Python<'_>, document: &str) -> PyResult<bool> {
        self.inner.with(py, |index| index.delete(document))
    }
    #[pyo3(signature=(query, limit=5, *, allowed_documents=None, window_lines=None, min_score=0.0))]
    fn search(
        &self,
        py: Python<'_>,
        query: &str,
        limit: usize,
        allowed_documents: Option<&Bound<'_, PyAny>>,
        window_lines: Option<u32>,
        min_score: f64,
    ) -> PyResult<Py<PyTuple>> {
        let allowed = allowed_documents
            .map(|value| self.document_keys.extract(py, value))
            .transpose()?;
        let hits = self.inner.with(py, |index| {
            index.search_ranked(query, limit, allowed.as_deref(), window_lines, min_score)
        })?;
        let results = hits
            .into_iter()
            .map(|hit| {
                let lines = PyTuple::new(py, hit.lines.iter())?.unbind();
                Py::new(
                    py,
                    IndexHit {
                        document: hit.document,
                        score: hit.score,
                        coverage: hit.coverage,
                        lines,
                        lines_truncated: hit.lines_truncated,
                    },
                )
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(PyTuple::new(py, results)?.unbind())
    }
    fn export_bytes(&self, py: Python<'_>) -> PyResult<Py<PyBytes>> {
        let bytes = self.inner.with(py, |index| index.export_bytes())?;
        Ok(PyBytes::new(py, &bytes).unbind())
    }
    fn export_documents(&self, py: Python<'_>, keys: &Bound<'_, PyAny>) -> PyResult<Py<PyBytes>> {
        let keys = self.document_keys.extract(py, keys)?;
        let bytes = self.inner.with(py, |index| index.export_documents(&keys))?;
        Ok(PyBytes::new(py, &bytes).unbind())
    }

    fn prepare_update(
        &self,
        py: Python<'_>,
        removed: &Bound<'_, PyAny>,
        snapshots: Vec<Bound<'_, PyBytes>>,
    ) -> PyResult<Update> {
        let removed = self.document_keys.extract(py, removed)?;
        let parts: Vec<_> = snapshots.iter().map(|part| part.as_bytes()).collect();
        let prepared = self
            .inner
            .with(py, |index| index.prepare_update(removed, &parts))?;
        Ok(Update {
            batch: std::sync::Mutex::new(Some(prepared)),
        })
    }

    fn apply_update(&self, py: Python<'_>, update: &Update) -> PyResult<()> {
        self.inner.with(py, |index| {
            let batch = update
                .batch
                .lock()
                .map_err(|_| RemeError::state("update lock poisoned"))?
                .take()
                .ok_or_else(|| RemeError::state("update already applied"))?;
            index.apply_update(batch)
        })
    }
    fn import_bytes(&self, py: Python<'_>, data: &Bound<'_, PyBytes>) -> PyResult<()> {
        let data = data.as_bytes();
        self.inner.with(py, |index| index.import_bytes(data))
    }
    fn __contains__(&self, py: Python<'_>, key: &str) -> PyResult<bool> {
        self.inner.with(py, |index| index.contains_document(key))
    }
    fn document_ids(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        self.inner.with(py, |index| index.document_ids())
    }
    fn is_indexable(&self, py: Python<'_>, text: &str) -> PyResult<bool> {
        self.inner.with(py, |index| index.is_indexable(text))
    }
    fn stats(&self, py: Python<'_>) -> PyResult<IndexStats> {
        Ok(self.inner.with(py, |index| index.stats())?.into())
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

#[pyclass(name = "RemeIndexHit", module = "reme_engine", frozen, get_all)]
pub(crate) struct IndexHit {
    document: String,
    score: f64,
    coverage: f64,
    lines: Py<PyTuple>,
    lines_truncated: bool,
}

#[pyclass(name = "RemeIndexStats", module = "reme_engine", frozen, get_all)]
pub(crate) struct IndexStats {
    documents: usize,
    terms: usize,
    tokens: u64,
    allocated_bytes: usize,
}
impl From<RemeIndexStats> for IndexStats {
    fn from(stats: RemeIndexStats) -> Self {
        Self {
            documents: stats.documents,
            terms: stats.terms,
            tokens: stats.tokens,
            allocated_bytes: stats.allocated_bytes,
        }
    }
}

#[pyclass(name = "RemeIndexUpdate", module = "reme_engine", frozen)]
pub(crate) struct Update {
    batch: std::sync::Mutex<Option<crate::fulltext::IndexUpdate>>,
}

#[pymethods]
impl Update {
    fn document_ids(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        let batch = self
            .batch
            .lock()
            .map_err(|_| exception(py, RemeError::state("update lock poisoned")))?;
        batch
            .as_ref()
            .map(|batch| batch.document_ids())
            .ok_or_else(|| exception(py, RemeError::state("update already applied")))
    }
}

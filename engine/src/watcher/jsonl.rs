use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::ops::Bound::{Excluded, Unbounded};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use super::scanner::validate_path;
use super::{
    ChangeKind, FileCursor, JsonlChunk, RemeFileWatcher, ScanScope, WatchError, WatchOptions,
    check_cancel, invalid,
};

static NEXT_BATCH: AtomicU64 = AtomicU64::new(1);

/// Limits include the newline. A record must fit in an otherwise empty batch.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct JsonlLimits {
    pub max_scan_bytes: usize,
    pub max_record_bytes: usize,
    pub max_files: usize,
}

impl Default for JsonlLimits {
    fn default() -> Self {
        Self {
            max_scan_bytes: 32 << 20,
            max_record_bytes: 20 << 20,
            max_files: 256,
        }
    }
}

/// Persist this state alongside the source adapter's parser and delivery state.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct JsonlCheckpoint {
    pub root: PathBuf,
    pub files: BTreeMap<PathBuf, FileCursor>,
    /// Preserve round-robin ordering across restarts.
    pub resume_after: Option<PathBuf>,
}

/// The chunk list is immutable so acknowledgement can validate every boundary.
#[derive(Debug)]
pub struct JsonlBatch {
    id: u64,
    chunks: Vec<JsonlChunk>,
    pub errors: Vec<WatchError>,
    /// More work was deferred by a limit. An incomplete final line alone can wait for a write.
    pub has_more: bool,
}

impl JsonlBatch {
    pub fn id(&self) -> u64 {
        self.id
    }
    pub fn chunks(&self) -> &[JsonlChunk] {
        &self.chunks
    }

    pub fn end_offsets(&self) -> BTreeMap<PathBuf, u64> {
        self.chunks
            .iter()
            .map(|chunk| (chunk.path().to_owned(), chunk.end()))
            .collect()
    }
}

/// Incremental JSONL polling. By default the first poll reads existing records.
/// Call baseline() first to skip history, or restore() to resume a committed checkpoint.
pub struct RemeJsonlWatcher {
    watcher: RemeFileWatcher,
    limits: JsonlLimits,
    committed: JsonlCheckpoint,
    pending: BTreeSet<PathBuf>,
    last_path: PathBuf,
    outstanding: Option<u64>,
}

impl RemeJsonlWatcher {
    pub fn new(
        root: impl AsRef<Path>,
        options: WatchOptions,
        limits: JsonlLimits,
    ) -> io::Result<Self> {
        if limits.max_files == 0
            || limits.max_record_bytes == 0
            || limits.max_record_bytes > limits.max_scan_bytes
            || limits.max_scan_bytes > isize::MAX as usize
        {
            return Err(invalid(
                "expected positive limits and max_record_bytes <= max_scan_bytes",
            ));
        }
        let root = root.as_ref().canonicalize()?;
        let watcher = RemeFileWatcher::new(&root, options)?;
        Ok(Self {
            watcher,
            limits,
            committed: JsonlCheckpoint {
                root,
                files: BTreeMap::new(),
                resume_after: None,
            },
            pending: BTreeSet::new(),
            last_path: PathBuf::new(),
            outstanding: None,
        })
    }

    pub fn checkpoint(&self) -> &JsonlCheckpoint {
        &self.committed
    }

    /// Establish an all-or-nothing startup baseline. Never skip an incomplete tail.
    pub fn baseline(&mut self, cancelled: impl Fn() -> bool) -> io::Result<()> {
        if self.watcher.initialized {
            return Err(invalid("cannot baseline an active watcher"));
        }
        let scanner = &self.watcher.scanner;
        let scan = scanner.scan(ScanScope::Full, &cancelled)?;
        if let Some(failure) = scan.errors.into_iter().next() {
            return Err(failure.error);
        }
        let mut files = BTreeMap::new();
        for (path, stamp) in scan.files {
            check_cancel(&cancelled)?;
            let mut file = scanner.open(&path)?;
            let cursor =
                FileCursor::baseline(&mut file, stamp, self.limits.max_record_bytes, &cancelled)?;
            files.insert(path, cursor);
        }
        check_cancel(&cancelled)?;
        self.restore(JsonlCheckpoint {
            root: self.committed.root.clone(),
            files,
            resume_after: None,
        })
    }

    /// Restore before the first poll. Changed files are reconciled on the next full scan.
    pub fn restore(&mut self, checkpoint: JsonlCheckpoint) -> io::Result<()> {
        if self.watcher.initialized {
            return Err(invalid("cannot restore an active watcher"));
        }
        if checkpoint.root != self.committed.root {
            return Err(invalid("checkpoint belongs to another root"));
        }
        if let Some(path) = &checkpoint.resume_after {
            validate_path(path)?;
        }
        for (path, cursor) in &checkpoint.files {
            validate_path(path)?;
            if cursor.offset > cursor.stamp.size || !self.watcher.scanner.accepts(path, false) {
                return Err(invalid("invalid cursor or file outside watcher rules"));
            }
        }
        self.watcher.snapshot = checkpoint
            .files
            .iter()
            .map(|(p, c)| (p.clone(), c.stamp))
            .collect();
        self.pending = checkpoint
            .files
            .iter()
            .filter(|(_, c)| c.offset < c.stamp.size)
            .map(|(p, _)| p.clone())
            .collect();
        self.last_path = checkpoint.resume_after.clone().unwrap_or_default();
        self.committed = checkpoint;
        self.watcher.initialized = true;
        Ok(())
    }

    /// Read the complete record immediately before a cursor without advancing it.
    pub fn previous_record(&self, path: &Path, cursor: &FileCursor) -> io::Result<Option<Vec<u8>>> {
        validate_path(path)?;
        if cursor.offset > cursor.stamp.size || !self.watcher.scanner.accepts(path, false) {
            return Err(invalid("invalid cursor or file outside watcher rules"));
        }
        cursor.previous(
            self.watcher.scanner.open(path)?,
            self.limits.max_record_bytes,
        )
    }

    pub fn poll(&mut self) -> io::Result<JsonlBatch> {
        self.poll_scope(ScanScope::Full, || false)
    }

    /// Pending files are retried even if they fall outside this discovery pass.
    /// Polling again supersedes an earlier batch without implicitly acknowledging it.
    pub fn poll_scope(
        &mut self,
        scope: ScanScope<'_>,
        cancelled: impl Fn() -> bool,
    ) -> io::Result<JsonlBatch> {
        let delta = self.watcher.poll_changes(scope, &cancelled)?;
        self.outstanding = None;
        for change in delta.changes {
            if change.kind == ChangeKind::Deleted {
                self.pending.remove(&change.path);
            } else {
                self.pending.insert(change.path);
            }
        }
        let mut batch = JsonlBatch {
            id: NEXT_BATCH.fetch_add(1, Ordering::Relaxed),
            chunks: vec![],
            errors: delta.errors,
            has_more: false,
        };
        let mut budget = self.limits.max_scan_bytes;
        let mut last = None;
        let paths = self
            .pending
            .range::<PathBuf, _>((Excluded(&self.last_path), Unbounded))
            .chain(self.pending.range::<PathBuf, _>(..=&self.last_path));
        for (i, path) in paths.enumerate() {
            check_cancel(&cancelled)?;
            if i == self.limits.max_files || budget == 0 {
                batch.has_more = true;
                break;
            }
            let prior = self.committed.files.get(path);
            let result = self.watcher.scanner.open(path).and_then(|file| {
                JsonlChunk::read(
                    path,
                    file,
                    prior,
                    &mut budget,
                    self.limits.max_record_bytes,
                    &cancelled,
                )
            });
            match result {
                Ok(chunk) => {
                    batch.has_more |= chunk.retry;
                    if chunk.retry && chunk.bytes().is_empty() {
                        // A preceding file used the space needed by this one's
                        // first record. Give it a fresh budget on the next pass.
                        break;
                    }
                    batch.chunks.push(chunk);
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => return Err(error),
                Err(error) => {
                    batch.errors.push(WatchError {
                        path: path.clone(),
                        error,
                    });
                }
            }
            last = Some(path.clone());
        }
        check_cancel(&cancelled)?;
        if let Some(path) = last {
            self.last_path = path;
        }
        self.outstanding = Some(batch.id);
        Ok(batch)
    }

    fn updates<'a>(
        &self,
        batch: &'a JsonlBatch,
        offsets: &BTreeMap<PathBuf, u64>,
    ) -> io::Result<Vec<(&'a JsonlChunk, FileCursor)>> {
        if self.outstanding != Some(batch.id) {
            return Err(invalid("stale or foreign JSONL batch"));
        }
        let mut updates = Vec::new();
        for chunk in &batch.chunks {
            if let Some(&offset) = offsets.get(chunk.path()) {
                updates.push((chunk, chunk.cursor_at(offset)?));
            }
        }
        if updates.len() != offsets.len() {
            return Err(invalid("acknowledgement includes a file outside the batch"));
        }
        Ok(updates)
    }

    /// Preview the full checkpoint for atomic persistence before acknowledging.
    /// For incremental journals use individual chunk cursors instead.
    pub fn candidate(
        &self,
        batch: &JsonlBatch,
        offsets: &BTreeMap<PathBuf, u64>,
    ) -> io::Result<JsonlCheckpoint> {
        let updates = self.updates(batch, offsets)?;
        let mut state = self.committed.clone();
        state.resume_after = self.resume_after();
        for (chunk, cursor) in updates {
            state.files.insert(chunk.path().to_owned(), cursor);
        }
        Ok(state)
    }

    fn resume_after(&self) -> Option<PathBuf> {
        (!self.last_path.as_os_str().is_empty()).then(|| self.last_path.clone())
    }

    /// Validate every offset before changing any committed cursor. Omitted files
    /// and unconsumed suffixes stay pending. Persist candidate cursors before ack.
    pub fn ack(&mut self, batch: &JsonlBatch, offsets: &BTreeMap<PathBuf, u64>) -> io::Result<()> {
        for (chunk, cursor) in self.updates(batch, offsets)? {
            if !chunk.retry && cursor.offset == chunk.end() {
                self.pending.remove(chunk.path());
            }
            self.committed.files.insert(chunk.path().to_owned(), cursor);
        }
        self.committed.resume_after = self.resume_after();
        self.outstanding = None;
        Ok(())
    }
}

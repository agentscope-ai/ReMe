//! Synchronous polling within a caller-authorized directory.
//!
//! The caller chooses when and where to scan. No system event subscription,
//! timer, background worker, or on-disk watcher state is created.
mod cursor;
mod jsonl;
mod scanner;

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::ops::Bound::{Excluded, Unbounded};
use std::path::{Path, PathBuf};

pub use cursor::{FileCursor, JsonlChunk};
pub use jsonl::{JsonlBatch, JsonlCheckpoint, JsonlLimits, RemeJsonlWatcher};
pub use scanner::{FileStamp, ScanScope, WatchOptions};
use scanner::{Scan, Scanner};

/// A failed lookup is distinct from a confirmed deletion.
#[derive(Debug)]
pub struct WatchError {
    pub path: PathBuf,
    pub error: io::Error,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChangeKind {
    Added,
    Modified,
    Replaced,
    Deleted,
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub struct FileChange {
    pub path: PathBuf,
    pub kind: ChangeKind,
    pub before: Option<FileStamp>,
    pub after: Option<FileStamp>,
}

#[derive(Debug, Default)]
pub struct FileDelta {
    pub changes: Vec<FileChange>,
    pub errors: Vec<WatchError>,
}

/// An in-memory metadata snapshot. Paths in results are relative to the root.
pub struct RemeFileWatcher {
    scanner: Scanner,
    snapshot: BTreeMap<PathBuf, FileStamp>,
    initialized: bool,
}

impl RemeFileWatcher {
    pub fn new(root: impl AsRef<Path>, options: WatchOptions) -> io::Result<Self> {
        Ok(Self {
            scanner: Scanner::new(root.as_ref(), options)?,
            snapshot: BTreeMap::new(),
            initialized: false,
        })
    }

    pub fn snapshot(&self) -> &BTreeMap<PathBuf, FileStamp> {
        &self.snapshot
    }

    /// The first full poll establishes a baseline without emitting additions.
    pub fn poll(&mut self) -> io::Result<FileDelta> {
        self.poll_scope(ScanScope::Full, || false)
    }

    /// A scoped poll leaves all other entries alone. Cancellation never commits
    /// a partial scan. A failed directory retains its previously known children.
    pub fn poll_scope(
        &mut self,
        scope: ScanScope<'_>,
        cancelled: impl Fn() -> bool,
    ) -> io::Result<FileDelta> {
        if self.initialized {
            return self.poll_changes(scope, &cancelled);
        }
        if !matches!(scope, ScanScope::Full) {
            return Err(invalid("establish a full baseline before partial polling"));
        }
        let Scan { files, errors } = self.scanner.scan(scope, &cancelled)?;
        self.snapshot = files;
        self.initialized = true;
        Ok(FileDelta {
            errors,
            ..FileDelta::default()
        })
    }

    // JSONL may intentionally start with an empty snapshot to read history.
    fn poll_changes(
        &mut self,
        scope: ScanScope<'_>,
        cancelled: &impl Fn() -> bool,
    ) -> io::Result<FileDelta> {
        let Scan { files, errors } = self.scanner.scan(scope, cancelled)?;
        let mut changes = Vec::new();
        for (path, &stamp) in &files {
            let before = self.snapshot.get(path).copied();
            let kind = match before {
                None => ChangeKind::Added,
                Some(old) if old.identity != stamp.identity => ChangeKind::Replaced,
                Some(old) if old != stamp => ChangeKind::Modified,
                _ => continue,
            };
            changes.push(FileChange {
                path: path.clone(),
                kind,
                before,
                after: Some(stamp),
            });
        }
        // A failed subtree hides all its descendants. Avoid scanning the whole
        // error list for every missing file when many directories are offline.
        let failed: BTreeSet<_> = errors.iter().map(|e| e.path.as_path()).collect();
        let mut check_deleted = |path: &Path, stamp: &FileStamp| {
            if !files.contains_key(path)
                && (failed.is_empty() || !path.ancestors().any(|p| failed.contains(p)))
            {
                changes.push(FileChange {
                    path: path.to_owned(),
                    kind: ChangeKind::Deleted,
                    before: Some(*stamp),
                    after: None,
                });
            }
        };
        match scope {
            ScanScope::Full => {
                for (path, stamp) in &self.snapshot {
                    check_deleted(path, stamp);
                }
            }
            ScanScope::Files(paths) => {
                for path in paths {
                    if let Some(stamp) = self.snapshot.get(path) {
                        check_deleted(path, stamp);
                    }
                }
            }
            ScanScope::Subtrees(roots) => {
                for root in roots {
                    // The scan covers descendants only, never a file at the root itself.
                    let descendants = self
                        .snapshot
                        .range::<PathBuf, _>((Excluded(root), Unbounded));
                    for (path, stamp) in descendants {
                        if !path.starts_with(root) {
                            break;
                        }
                        check_deleted(path, stamp);
                    }
                }
            }
        }
        changes.sort_unstable_by(|a, b| a.path.cmp(&b.path));
        changes.dedup_by(|a, b| a.path == b.path);
        check_cancel(cancelled)?;
        self.initialized = true;
        for change in &changes {
            match change.after {
                Some(stamp) => {
                    self.snapshot.insert(change.path.clone(), stamp);
                }
                None => {
                    self.snapshot.remove(&change.path);
                }
            }
        }
        Ok(FileDelta { changes, errors })
    }
}

fn check_cancel(cancelled: &impl Fn() -> bool) -> io::Result<()> {
    if cancelled() {
        Err(io::Error::new(
            io::ErrorKind::Interrupted,
            "watch poll cancelled",
        ))
    } else {
        Ok(())
    }
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

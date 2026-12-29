use std::collections::BTreeMap;
use std::fs::File;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::time::UNIX_EPOCH;

use cap_tempfile::cap_std::{
    ambient_authority,
    fs::{Dir, Metadata},
};
use regex::Regex;
use serde::{Deserialize, Serialize};

use super::{WatchError, check_cancel, invalid};

#[derive(Debug, Clone)]
pub struct WatchOptions {
    pub recursive: bool,
    /// Slash-separated components. Each '*' matches within one component.
    pub pattern: Option<String>,
    /// Case-insensitive, with or without a leading dot.
    pub suffixes: Vec<String>,
    /// Exact base names. When supplied, both name and suffix must match.
    pub filenames: Vec<String>,
}

impl Default for WatchOptions {
    fn default() -> Self {
        Self {
            recursive: true,
            pattern: None,
            suffixes: vec![],
            filenames: vec![],
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum ScanScope<'a> {
    Full,
    /// Inspect only these relative file paths, without enumerating their parents.
    Files(&'a [PathBuf]),
    /// Discover files under the specified relative directories.
    Subtrees(&'a [PathBuf]),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileStamp {
    /// (device, inode) on Unix or (volume, file index) on Windows.
    pub identity: (u64, u64),
    pub size: u64,
    pub mtime_ns: i128,
}

impl FileStamp {
    fn from_metadata(meta: &Metadata, identity: (u64, u64)) -> io::Result<Self> {
        let mtime_ns = match meta.modified()?.into_std().duration_since(UNIX_EPOCH) {
            Ok(t) => t.as_nanos() as i128,
            Err(e) => -(e.duration().as_nanos() as i128),
        };
        Ok(Self {
            identity,
            size: meta.len(),
            mtime_ns,
        })
    }

    pub(super) fn opened(file: &File) -> io::Result<Self> {
        let meta = Metadata::from_file(file)?;
        if !meta.is_file() {
            return Err(invalid("expected a regular file"));
        }
        #[cfg(unix)]
        let identity = unix_id(&meta);
        #[cfg(windows)]
        let identity = {
            let info = winapi_util::file::information(file)?;
            (info.volume_serial_number(), info.file_index())
        };
        Self::from_metadata(&meta, identity)
    }
}

#[cfg(unix)]
fn unix_id(meta: &Metadata) -> (u64, u64) {
    use cap_tempfile::cap_std::fs::MetadataExt;
    (meta.dev(), meta.ino())
}

#[cfg(unix)]
fn regular_stamp(meta: Metadata) -> io::Result<Option<FileStamp>> {
    meta.is_file()
        .then(|| FileStamp::from_metadata(&meta, unix_id(&meta)))
        .transpose()
}

#[derive(Default)]
pub(super) struct Scan {
    pub files: BTreeMap<PathBuf, FileStamp>,
    pub errors: Vec<WatchError>,
}

impl Scan {
    // A failed lookup leaves the old snapshot intact for this path.
    fn capture<T>(&mut self, path: &Path, result: io::Result<T>) -> Option<T> {
        match result {
            Ok(value) => Some(value),
            Err(error) => {
                self.errors.push(WatchError {
                    path: path.to_owned(),
                    error,
                });
                None
            }
        }
    }
}

pub(super) struct Scanner {
    dir: Dir,
    options: WatchOptions,
    pattern: Vec<Regex>,
}

pub(super) fn validate_path(path: &Path) -> io::Result<()> {
    if path.as_os_str().is_empty()
        || path.starts_with("~")
        || path
            .components()
            .any(|part| !matches!(part, Component::Normal(_)))
    {
        return Err(invalid("expected a nonempty root-relative path"));
    }
    Ok(())
}

impl Scanner {
    pub fn new(root: &Path, mut options: WatchOptions) -> io::Result<Self> {
        let mut pattern = vec![];
        if let Some(value) = &options.pattern {
            for part in value.split('/') {
                validate_path(Path::new(part))?;
                if part.contains('\\') || part.contains("**") {
                    return Err(invalid(
                        "use slash-separated patterns with single '*' wildcards",
                    ));
                }
                let expr = part
                    .split('*')
                    .map(regex::escape)
                    .collect::<Vec<_>>()
                    .join(".*");
                pattern.push(
                    Regex::new(&format!(r"(?s)\A{expr}\z"))
                        .map_err(|_| invalid("invalid path pattern"))?,
                );
            }
        }
        for suffix in &mut options.suffixes {
            let normalized = suffix.trim_start_matches('.');
            if normalized.is_empty() {
                return Err(invalid("empty suffix"));
            }
            *suffix = format!(".{}", normalized.to_lowercase());
        }
        Ok(Self {
            dir: Dir::open_ambient_dir(root, ambient_authority())?,
            options,
            pattern,
        })
    }

    pub fn accepts(&self, path: &Path, directory: bool) -> bool {
        let depth = path.components().count();
        if path.starts_with("~") || (!self.options.recursive && (directory || depth > 1)) {
            return false;
        }
        let depth_matches = if directory {
            depth < self.pattern.len()
        } else {
            depth == self.pattern.len()
        };
        if !self.pattern.is_empty() && !depth_matches {
            return false;
        }
        for (name, rule) in path.iter().zip(&self.pattern) {
            if !name.to_str().is_some_and(|s| rule.is_match(s)) {
                return false;
            }
        }
        if directory {
            return true;
        }
        let Some(name) = path.file_name() else {
            return false;
        };
        if !self.options.filenames.is_empty()
            && !self.options.filenames.iter().any(|s| name == s.as_str())
        {
            return false;
        }
        self.options.suffixes.is_empty()
            || name.to_str().is_some_and(|name| {
                let lower = name.to_lowercase();
                self.options.suffixes.iter().any(|s| lower.ends_with(s))
            })
    }

    pub fn scan(&self, scope: ScanScope<'_>, cancelled: &impl Fn() -> bool) -> io::Result<Scan> {
        check_cancel(cancelled)?;
        let mut scan = Scan::default();
        match scope {
            ScanScope::Full => self.walk(Path::new(""), &mut scan, cancelled)?,
            ScanScope::Subtrees(paths) => {
                for path in paths {
                    validate_path(path)?;
                    if self.accepts(path, true) {
                        self.walk(path, &mut scan, cancelled)?;
                    }
                }
            }
            ScanScope::Files(paths) => {
                for path in paths {
                    check_cancel(cancelled)?;
                    validate_path(path)?;
                    if self.accepts(path, false) {
                        match self.stat(path) {
                            Ok(Some(stamp)) => {
                                scan.files.insert(path.clone(), stamp);
                            }
                            Ok(None) => (),
                            Err(e) if e.kind() == io::ErrorKind::NotFound => (),
                            Err(error) => scan.errors.push(WatchError {
                                path: path.clone(),
                                error,
                            }),
                        }
                    }
                }
            }
        }
        check_cancel(cancelled)?;
        Ok(scan)
    }

    fn walk(&self, start: &Path, scan: &mut Scan, cancelled: &impl Fn() -> bool) -> io::Result<()> {
        let mut stack = vec![start.to_owned()];
        while let Some(path) = stack.pop() {
            check_cancel(cancelled)?;
            let entries = match self.directory(&path).and_then(|dir| dir.entries()) {
                Ok(entries) => entries,
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(error) => {
                    scan.errors.push(WatchError { path, error });
                    continue;
                }
            };
            for entry in entries {
                check_cancel(cancelled)?;
                let Some(entry) = scan.capture(&path, entry) else {
                    continue;
                };
                let child = path.join(entry.file_name());
                let Some(kind) = scan.capture(&child, entry.file_type()) else {
                    continue;
                };
                if kind.is_dir() && self.accepts(&child, true) {
                    stack.push(child);
                } else if kind.is_file() && self.accepts(&child, false) {
                    #[cfg(unix)]
                    let result = entry.metadata().and_then(regular_stamp);
                    #[cfg(windows)]
                    let result = self.stat(&child);
                    if let Some(Some(stamp)) = scan.capture(&child, result) {
                        scan.files.insert(child, stamp);
                    }
                }
            }
        }
        Ok(())
    }

    // Resolve one component at a time. Even when an entry is swapped during
    // enumeration, a child lookup cannot leave the authorized directory.
    fn directory(&self, path: &Path) -> io::Result<Dir> {
        let mut dir = self.dir.try_clone()?;
        for part in path {
            #[cfg(unix)]
            {
                use rustix::fs::{Mode, OFlags, openat};
                let flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC;
                dir = Dir::from_std_file(openat(&dir, part, flags, Mode::empty())?.into());
            }
            #[cfg(windows)]
            {
                if !dir.symlink_metadata(part)?.is_dir() {
                    return Err(invalid("expected a directory without symlinks"));
                }
                dir = dir.open_dir(part)?;
            }
        }
        Ok(dir)
    }

    fn stat(&self, path: &Path) -> io::Result<Option<FileStamp>> {
        let parent = self.directory(path.parent().unwrap())?;
        let meta = parent.symlink_metadata(path.file_name().unwrap())?;
        #[cfg(unix)]
        return regular_stamp(meta);
        #[cfg(windows)]
        if meta.is_file() {
            FileStamp::opened(&self.open(path)?).map(Some)
        } else {
            Ok(None)
        }
    }

    pub fn open(&self, path: &Path) -> io::Result<File> {
        validate_path(path)?;
        let dir = self.directory(path.parent().unwrap())?;
        let name = path.file_name().unwrap();
        #[cfg(unix)]
        {
            use rustix::fs::{Mode, OFlags, openat};
            let flags = OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC;
            Ok(openat(&dir, name, flags, Mode::empty())?.into())
        }
        #[cfg(windows)]
        {
            if !dir.symlink_metadata(name)?.is_file() {
                return Err(invalid("expected a regular file without symlinks"));
            }
            Ok(dir.open(name)?.into_std())
        }
    }
}

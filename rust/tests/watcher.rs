use reme_engine::watcher::{ChangeKind, JsonlLimits, ScanScope, WatchOptions};
use reme_engine::{RemeFileWatcher, RemeJsonlWatcher};
use std::cell::Cell;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, UNIX_EPOCH};

struct Workspace(PathBuf);

impl Workspace {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "reme-watch-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        Self(root)
    }

    fn write(&self, name: &str, data: impl AsRef<[u8]>) -> PathBuf {
        let path = self.0.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, data).unwrap();
        path
    }

    fn jsonl(&self) -> RemeJsonlWatcher {
        RemeJsonlWatcher::new(&self.0, WatchOptions::default(), JsonlLimits::default()).unwrap()
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn append(path: &Path, data: &[u8]) {
    OpenOptions::new()
        .append(true)
        .open(path)
        .unwrap()
        .write_all(data)
        .unwrap();
}

fn fixed_timestamp(path: &Path) {
    File::options()
        .write(true)
        .open(path)
        .unwrap()
        .set_modified(UNIX_EPOCH + Duration::new(1_700_000_000, 123_456_789))
        .unwrap();
}

#[test]
fn file_delta_tracks_identity_size_and_nanosecond_metadata() {
    let ws = Workspace::new();
    let f = ws.write("a.md", "old");
    fixed_timestamp(&f);
    let mut watcher = RemeFileWatcher::new(&ws.0, WatchOptions::default()).unwrap();
    assert!(watcher.poll().unwrap().changes.is_empty());
    assert_eq!(watcher.snapshot().len(), 1);
    append(&f, b"!");
    fixed_timestamp(&f);
    let changes = watcher.poll().unwrap().changes;
    assert_eq!(changes[0].kind, ChangeKind::Modified);
    assert_eq!(
        changes[0].before.unwrap().mtime_ns,
        changes[0].after.unwrap().mtime_ns
    );
    let replacement = ws.write("tmp", "same");
    fixed_timestamp(&replacement);
    fs::rename(replacement, f).unwrap();
    assert_eq!(
        watcher.poll().unwrap().changes[0].kind,
        ChangeKind::Replaced
    );
    ws.write("b.md", "a");
    fs::remove_file(ws.0.join("a.md")).unwrap();
    let changes = watcher.poll().unwrap().changes;
    assert_eq!(
        changes.iter().map(|c| c.kind).collect::<Vec<_>>(),
        [ChangeKind::Deleted, ChangeKind::Added]
    );
    assert!(watcher.poll().unwrap().changes.is_empty());
}

#[test]
fn suffix_and_filename_filters_intersect_with_nonrecursive_scope() {
    let ws = Workspace::new();
    let mut w = RemeFileWatcher::new(
        &ws.0,
        WatchOptions {
            recursive: false,
            filenames: vec!["a.MD".into(), "b.txt".into()],
            suffixes: vec![".md".into()],
            ..Default::default()
        },
    )
    .unwrap();
    w.poll().unwrap();
    for name in ["a.MD", "sub/a.MD", "other.md", "b.txt"] {
        ws.write(name, "x");
    }
    let delta = w.poll().unwrap();
    assert_eq!(delta.changes.len(), 1);
    assert_eq!(delta.changes[0].path, Path::new("a.MD"));
    // A directory-only pass cannot invalidate a file with the same name.
    let delta = w
        .poll_scope(ScanScope::Subtrees(&["a.MD".into()]), || false)
        .unwrap();
    assert!(delta.changes.is_empty(), "{delta:?}");
    assert_eq!(w.snapshot().len(), 1);
}

#[test]
fn failed_directory_lookup_retains_children_until_a_successful_scan() {
    let ws = Workspace::new();
    ws.write("sub/one", "1");
    let mut w = RemeFileWatcher::new(&ws.0, Default::default()).unwrap();
    w.poll().unwrap();
    let dir = ws.0.join("sub");
    fs::rename(&dir, ws.0.join("saved")).unwrap();
    ws.write("sub", "temporarily unavailable");
    let roots = ["sub".into()];
    let delta = w.poll_scope(ScanScope::Subtrees(&roots), || false).unwrap();
    assert_eq!(delta.errors.len(), 1);
    assert!(delta.changes.is_empty());
    assert!(w.snapshot().contains_key(Path::new("sub/one")));
    fs::remove_file(&dir).unwrap();
    fs::create_dir(&dir).unwrap();
    let delta = w.poll_scope(ScanScope::Subtrees(&roots), || false).unwrap();
    assert!(delta.errors.is_empty());
    assert_eq!(delta.changes.len(), 1);
    assert_eq!(delta.changes[0].kind, ChangeKind::Deleted);
}

#[test]
fn partial_scans_do_not_consume_other_changes_or_delete_other_paths() {
    let ws = Workspace::new();
    let mut w = RemeFileWatcher::new(
        &ws.0,
        WatchOptions {
            pattern: Some("*/*/*/rollout-*.jsonl".into()),
            ..Default::default()
        },
    )
    .unwrap();
    let a = "2026/01/01/rollout-a.jsonl";
    let b = "2026/01/02/rollout-b.jsonl";
    let path = ws.write(a, "a");
    ws.write(b, "b");
    ws.write("2026/01/02/sub/rollout-c.jsonl", "c");
    ws.write("2026/01/02/rollout-xXjsonl", "d");
    w.poll().unwrap();
    assert_eq!(w.snapshot().len(), 2);
    fs::remove_file(path).unwrap();
    ws.write(b, "changed");
    let delta = w
        .poll_scope(ScanScope::Files(&[b.into(), b.into()]), || false)
        .unwrap();
    assert_eq!(delta.changes.len(), 1);
    assert_eq!(delta.changes[0].path, Path::new(b));
    assert_eq!(w.snapshot().len(), 2);
    let delta = w
        .poll_scope(ScanScope::Subtrees(&["2026/01/01".into()]), || false)
        .unwrap();
    assert_eq!(delta.changes[0].kind, ChangeKind::Deleted);
    assert_eq!(w.snapshot().len(), 1);
    assert!(w.poll().unwrap().changes.is_empty());
}

#[test]
fn cancellation_and_invalid_scopes_leave_snapshot_intact() {
    let ws = Workspace::new();
    let mut w = RemeFileWatcher::new(&ws.0, Default::default()).unwrap();
    w.poll().unwrap();
    ws.write("a", "1");
    ws.write("b", "1");
    for name in ["../a", "~/a", "/tmp/a", ""] {
        assert!(
            w.poll_scope(ScanScope::Files(&[name.into()]), || false)
                .is_err()
        );
    }
    let count = Cell::new(0);
    let err = w
        .poll_scope(ScanScope::Full, || {
            count.set(count.get() + 1);
            count.get() >= 4
        })
        .unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::Interrupted);
    assert!(w.snapshot().is_empty());
    assert_eq!(w.poll().unwrap().changes.len(), 2);
}

#[cfg(unix)]
#[test]
fn links_are_not_followed_even_for_explicit_paths_and_pending_reads() {
    use std::os::unix::fs::symlink;
    let ws = Workspace::new();
    let other = Workspace::new();
    other.write("x", "outside\n");
    let path = ws.write("nested/x", "inside\n");
    let mut w = ws.jsonl();
    let batch = w.poll().unwrap();
    assert_eq!(batch.chunks()[0].bytes(), b"inside\n");
    fs::remove_file(&path).unwrap();
    fs::remove_dir(ws.0.join("nested")).unwrap();
    symlink(&other.0, ws.0.join("nested")).unwrap();
    symlink(other.0.join("x"), ws.0.join("direct")).unwrap();
    let batch = w
        .poll_scope(
            ScanScope::Files(&["nested/x".into(), "direct".into()]),
            || false,
        )
        .unwrap();
    assert!(batch.chunks().is_empty());
    assert!(!batch.errors.is_empty());
    assert!(w.poll().unwrap().chunks().is_empty());
}

#[test]
fn baseline_preserves_partial_utf8_and_previous_record_across_restart() {
    let ws = Workspace::new();
    let path = ws.write("a", b"old\nprevious\n\"\xe4");
    let mut w = ws.jsonl();
    w.baseline(|| false).unwrap();
    let saved = serde_json::to_vec(w.checkpoint()).unwrap();
    let mut resumed = ws.jsonl();
    resumed
        .restore(serde_json::from_slice(&saved).unwrap())
        .unwrap();
    let prior = &resumed.checkpoint().files[Path::new("a")];
    assert_eq!(prior.offset, 13);
    assert_eq!(
        resumed
            .previous_record(Path::new("a"), prior)
            .unwrap()
            .unwrap(),
        b"previous\n"
    );
    append(&path, b"\xb8\xad\"\npartial");
    let batch = resumed.poll().unwrap();
    let chunk = &batch.chunks()[0];
    assert_eq!(chunk.start(), 13);
    assert_eq!(chunk.bytes(), "\"中\"\n".as_bytes());
    assert_eq!(chunk.records().next().unwrap().0, 13..19);
    assert!(!chunk.reset());
    resumed.ack(&batch, &batch.end_offsets()).unwrap();
    assert!(resumed.poll().unwrap().chunks().is_empty());
    append(&path, b" line\n");
    assert_eq!(
        resumed.poll().unwrap().chunks()[0].bytes(),
        b"partial line\n"
    );
}

#[test]
fn missing_ack_retries_and_partial_ack_commits_only_verified_boundaries() {
    let ws = Workspace::new();
    ws.write("one", "x\ny\n");
    ws.write("two", "1\n2\n");
    let mut w = ws.jsonl();
    let old = w.poll().unwrap();
    let b = w.poll_scope(ScanScope::Files(&[]), || false).unwrap();
    assert_eq!(b.chunks().len(), 2);
    assert!(w.ack(&old, &old.end_offsets()).is_err());
    let mut offsets = b.end_offsets();
    offsets.insert("two".into(), 3);
    assert!(w.ack(&b, &offsets).is_err());
    assert!(w.checkpoint().files.is_empty());
    offsets.remove(Path::new("two"));
    offsets.insert("one".into(), 2);
    w.ack(&b, &offsets).unwrap();
    assert!(w.ack(&b, &offsets).is_err());
    let retry = w.poll().unwrap();
    assert_eq!(retry.chunks()[0].bytes(), b"y\n");
    assert_eq!(retry.chunks()[1].bytes(), b"1\n2\n");
    w.ack(&retry, &retry.end_offsets()).unwrap();
    assert!(w.poll().unwrap().chunks().is_empty());
}

#[test]
fn truncation_replacement_and_rewrites_reset_the_parser() {
    let ws = Workspace::new();
    let file = ws.write("a", "old\n");
    let mut w = ws.jsonl();
    w.baseline(|| false).unwrap();
    for data in ["x\n", "different and longer\n"] {
        fs::write(&file, data).unwrap();
        let batch = w.poll().unwrap();
        assert!(batch.chunks()[0].reset());
        assert_eq!(batch.chunks()[0].bytes(), data.as_bytes());
        w.ack(&batch, &batch.end_offsets()).unwrap();
    }
    fs::rename(ws.write("tmp", "different and longer\nextra\n"), &file).unwrap();
    let batch = w.poll().unwrap();
    assert!(batch.chunks()[0].reset());
    assert_eq!(batch.chunks()[0].start(), 0);
}

#[test]
fn checkpoint_rejects_another_root_traversal_and_invalid_offsets() {
    let ws = Workspace::new();
    ws.write("f", "x\n");
    let mut w = ws.jsonl();
    w.baseline(|| false).unwrap();
    let mut cp = w.checkpoint().clone();
    assert!(Workspace::new().jsonl().restore(cp.clone()).is_err());
    let cursor = cp.files.get_mut(Path::new("f")).unwrap();
    cursor.offset = 3;
    assert!(ws.jsonl().restore(cp.clone()).is_err());
    let mut c = cp.files.remove(Path::new("f")).unwrap();
    c.offset = 2;
    cp.files.insert("../x".into(), c);
    assert!(ws.jsonl().restore(cp).is_err());
}

fn limited(ws: &Workspace, bytes: usize, record: usize, files: usize) -> RemeJsonlWatcher {
    RemeJsonlWatcher::new(
        &ws.0,
        Default::default(),
        JsonlLimits {
            max_scan_bytes: bytes,
            max_record_bytes: record,
            max_files: files,
        },
    )
    .unwrap()
}

#[test]
fn rotate_when_only_part_of_the_next_record_fits() {
    let ws = Workspace::new();
    let busy = ws.write("a", "a\n");
    ws.write("b", "second\n");
    let mut w = limited(&ws, 8, 8, 3);
    let batch = w.poll().unwrap();
    assert!(batch.has_more);
    assert_eq!(batch.chunks().len(), 1);
    assert_eq!(batch.chunks()[0].bytes(), b"a\n");
    w.ack(&batch, &batch.end_offsets()).unwrap();
    append(&busy, b"more\n");
    let next = w.poll().unwrap();
    assert_eq!(next.chunks()[0].bytes(), b"second\n");
    w.ack(&next, &next.end_offsets()).unwrap();
    let last = w.poll().unwrap();
    assert_eq!(last.chunks()[0].bytes(), b"more\n");
    assert!(!last.has_more);
}

#[test]
fn file_limit_and_restart_preserve_unread_records() {
    let ws = Workspace::new();
    ws.write("a", "aaaa\nbbbb\n");
    ws.write("b", "c\n");
    let mut w = limited(&ws, 7, 7, 1);
    let first = w.poll().unwrap();
    assert_eq!(first.chunks()[0].bytes(), b"aaaa\n");
    let saved = w.candidate(&first, &first.end_offsets()).unwrap();
    assert!(w.checkpoint().files.is_empty());
    w.ack(&first, &first.end_offsets()).unwrap();
    assert_eq!(&saved, w.checkpoint());
    // The busy first file must not starve the next file, even across a restart.
    let mut w = limited(&ws, 7, 7, 1);
    w.restore(saved).unwrap();
    let second = w.poll().unwrap();
    assert_eq!(second.chunks()[0].bytes(), b"c\n");
    w.ack(&second, &second.end_offsets()).unwrap();
    let mut resumed = ws.jsonl();
    resumed.restore(w.checkpoint().clone()).unwrap();
    let batch = resumed.poll().unwrap();
    assert_eq!(batch.chunks().len(), 1);
    assert_eq!(batch.chunks()[0].bytes(), b"bbbb\n");
}

#[test]
fn oversized_record_preserves_valid_prefix_and_does_not_block_another_file() {
    let ws = Workspace::new();
    ws.write("a", "ok\ntoo long\n");
    ws.write("b", "new\n");
    let mut w = limited(&ws, 32, 4, 2);
    let batch = w.poll().unwrap();
    assert_eq!(batch.chunks()[0].bytes(), b"ok\n");
    assert_eq!(batch.chunks()[1].bytes(), b"new\n");
    w.ack(&batch, &batch.end_offsets()).unwrap();
    let bad = w.poll().unwrap();
    assert_eq!(bad.errors.len(), 1);
    assert_eq!(bad.errors[0].path, Path::new("a"));
    assert_eq!(w.checkpoint().files[Path::new("a")].offset, 3);
    ws.write("a", "ok\nyes\n");
    let recovered = w.poll().unwrap();
    assert!(recovered.chunks()[0].reset());
    assert_eq!(recovered.chunks()[0].bytes(), b"ok\nyes\n");
}

#[test]
fn new_bytes_after_poll_are_excluded_from_ack_and_stale_batches_rejected() {
    let ws = Workspace::new();
    let path = ws.write("a", "hello\n");
    let mut w = ws.jsonl();
    let first = w.poll().unwrap();
    append(&path, b"next\n");
    let mut other = ws.jsonl();
    other.poll().unwrap();
    assert!(other.ack(&first, &first.end_offsets()).is_err());
    w.ack(&first, &first.end_offsets()).unwrap();
    let next = w.poll().unwrap();
    let cursor = next.chunks()[0].cursor_at(next.chunks()[0].end()).unwrap();
    assert_eq!(next.chunks()[0].bytes(), b"next\n");
    assert_eq!(
        w.previous_record(Path::new("a"), &cursor).unwrap().unwrap(),
        b"next\n"
    );
    assert!(w.previous_record(Path::new("../a"), &cursor).is_err());
}

#[test]
fn history_skip_and_read_cancellation_do_not_commit_partial_state() {
    let ws = Workspace::new();
    ws.write("a", "1\n".repeat(100_000));
    let mut w = ws.jsonl();
    assert!(w.baseline(|| true).is_err());
    assert!(w.checkpoint().files.is_empty());
    let n = Cell::new(0);
    let result = w.poll_scope(ScanScope::Full, || {
        n.set(n.get() + 1);
        n.get() >= 8
    });
    assert_eq!(result.unwrap_err().kind(), io::ErrorKind::Interrupted);
    assert!(w.checkpoint().files.is_empty());
    let k = w.poll().unwrap();
    assert_eq!(k.chunks()[0].records().count(), 100_000);
    assert!(w.baseline(|| false).is_err());
}

#[test]
fn same_size_rewrite_and_append_with_preserved_mtime_are_both_observed() {
    let ws = Workspace::new();
    let path = ws.write("a", "abc\n");
    fixed_timestamp(&path);
    let mut w = ws.jsonl();
    w.baseline(|| false).unwrap();
    let old = w.checkpoint().files[Path::new("a")].clone();
    fs::write(&path, b"xyz\n").unwrap();
    let rewrite = w.poll().unwrap();
    assert!(rewrite.chunks()[0].reset());
    assert!(w.previous_record(Path::new("a"), &old).is_err());
    w.ack(&rewrite, &rewrite.end_offsets()).unwrap();
    let mtime = path.metadata().unwrap().modified().unwrap();
    append(&path, b"last\n");
    File::options()
        .write(true)
        .open(path)
        .unwrap()
        .set_modified(mtime)
        .unwrap();
    let appended = w.poll().unwrap();
    assert!(!appended.chunks()[0].reset());
    assert_eq!(appended.chunks()[0].bytes(), b"last\n");
}

#[test]
fn an_empty_initial_scan_cannot_be_repeated_to_skip_new_data() {
    let ws = Workspace::new();
    let mut w = ws.jsonl();
    w.baseline(|| false).unwrap();
    let saved = w.checkpoint().clone();
    ws.write("new", "1\n");
    assert!(w.baseline(|| false).is_err());
    let batch = w.poll().unwrap();
    assert!(w.restore(saved).is_err());
    assert_eq!(batch.chunks()[0].bytes(), b"1\n");
    w.ack(&batch, &batch.end_offsets()).unwrap();
}

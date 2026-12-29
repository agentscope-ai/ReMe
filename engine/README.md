# ReMe Engine

[English](README.md) | [简体中文](README_ZH.md)

ReMe's in-memory engine for BM25 full-text search and streaming file operations. One Rust crate, `reme-engine`, also provides the Python package `reme-engine` with the import name `reme_engine`.

Rust and Python expose these independent entry points.

| Object | Responsibility |
| --- | --- |
| `RemeIndex` | Native tokenization, document-level inverted index, BM25 ranking, and index bytes import/export. |
| `RemeEngine` | Shared limits and lifecycle for `RemeStream`, which incrementally runs 21 file operations. |
| `RemeFileWatcher` | Detect additions, edits, replacements and removals by polling file metadata. |
| `RemeJsonlWatcher` | Read complete JSONL records incrementally and acknowledge processed byte ranges. |
| `parse_patch`, `apply_patch` | Parse edits for a caller-owned backend or apply them to a local workspace. |
| `view_image_bytes` | Prepare an image preview from bytes supplied by the caller. |

The index, stream and image APIs operate on supplied text or bytes. Watchers and `apply_patch` access files under a directory authorized by the caller.

## Installation

### Develop the ReMe application

From the repository root, install the application and its development dependencies. The [application package](../pyproject.toml) pins a published `reme-engine` version. On supported platforms pip installs the wheel without compiling this directory.

```bash
python -m pip install -e ".[core,dev]"
```

### Use the engine on its own

Install just the engine in a separate environment. Inspect the operations and features supported by that installation.

```bash
python -m pip install --only-binary=:all: reme-engine
```

```python
import reme_engine

info = reme_engine.engine_info()
assert info.package_version == reme_engine.__version__
print(info.supported_operations, info.supported_features)
```

The [Maturin configuration](pyproject.toml) enables the crate’s optional `python` feature. The `abi3-py311` wheels target standard CPython 3.11+ on Linux (glibc), macOS and Windows, each on x86_64 and ARM64. PyPy, free-threaded CPython and musl wheels are outside this matrix.

Changes to [Rust sources](src/lib.rs) or [Python bindings](src/bindings/mod.rs) require a new wheel. Follow [Development and release](#development-and-release) to test a wheel built from this checkout in an isolated environment.

## Polling from Python

Both watchers work independently of `RemeEngine`. Each synchronous `poll()` releases the GIL. The caller schedules scans and can interrupt a scan from another thread with `cancel()`. Watchers use no OS event subscriptions or background threads and never write to the source directory.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from reme_engine import RemeFileWatcher, RemeJsonlWatcher

with TemporaryDirectory() as directory:
    root = Path(directory)
    with RemeFileWatcher(root, suffixes=["md"]) as files:
        assert not files.poll().errors
        (root / "note.md").write_text("Hello", encoding="utf-8")
        delta = files.poll()
        assert not delta.errors
        change, = delta.changes
        assert (change.kind, change.path) == ("added", Path("note.md"))

    with RemeJsonlWatcher(root, suffixes=["jsonl"]) as sessions:
        sessions.baseline()
        (root / "chat.jsonl").write_bytes(b'{"id":1}\n')
        batch = sessions.poll()
        assert not batch.errors
        chunk, = batch.chunks
        assert chunk.data == b'{"id":1}\n'
        saved = sessions.candidate(batch)
        sessions.ack(batch)

    with RemeJsonlWatcher(root, suffixes=["jsonl"]) as resumed:
        resumed.restore(saved)
        assert not resumed.poll().chunks
```

- Supply an existing directory. Results use relative `pathlib.Path` objects. Use `/` between pattern components. Each `*` matches within one component. Combine `recursive`, `suffixes` and `filenames` to narrow the scan.
- The first full `RemeFileWatcher` poll only builds a snapshot. Then use `poll(files=[...])` for active files, `poll(subtrees=[...])` for directory discovery and periodic `poll()` calls for full scans. Check each result's `errors` to distinguish failed lookups from deletions.
- `RemeJsonlWatcher.root` is a `pathlib.Path` for the watched directory. `restore_files(files_json)` restores per-file cursors from JSON bytes. `restore(checkpoint)` also restores the scan position. `previous_record(path, cursor=None)` reads the preceding record at the supplied cursor or the last acknowledged position.
- `RemeJsonlWatcher` starts at byte zero by default. Each `chunk.data` holds raw newline-terminated bytes and can be empty. Reset parser state on `chunk.reset` before decoding JSON. The default limits are 256 files and 32 MiB of new data per poll, with at most 20 MiB per record including its newline. Override `max_files`, `max_scan_bytes` and `max_record_bytes` in `limits`. Check `batch.errors` and use `batch.has_more` to detect deferred work.
- For durable progress save the initial `sessions.checkpoint()` as JSON bytes. Set `offsets = {chunk.path: end}` to the last successfully handled line boundary. Persist `sessions.candidate(batch, offsets)` with the parser state before calling `sessions.ack(batch, offsets)`. Omit offsets from both calls for a complete batch. For per-file journals use `chunk.cursor_at(end)`. A new poll supersedes the previous batch and retries unacknowledged records. Resume from the committed state with `sessions.restore(saved_checkpoint)`.

## Polling from Rust

Create a watcher directly under a trusted root. Each call scans once on the calling thread. The caller schedules polls and owns the checkpoints. No native change notifications are required.

```rust
use reme_engine::{RemeFileWatcher, RemeJsonlWatcher, watcher::WatchOptions};

let mut files = RemeFileWatcher::new("notes", WatchOptions::default())?;
let baseline = files.poll()?; // Check baseline.errors before continuing.
let changes = files.poll()?.changes;

let rules = WatchOptions { pattern: Some("*/*/*/rollout-*.jsonl".into()), ..Default::default() };
let mut sessions = RemeJsonlWatcher::new("sessions", rules, Default::default())?;
sessions.baseline(|| false)?; // Skip history on first activation only.
let batch = sessions.poll()?;
// After processing and durably saving all returned records and their candidate cursors:
sessions.ack(&batch, &batch.end_offsets())?;
```

- Use `poll_scope` with `ScanScope::Files` for active files and `Subtrees` for selected directories. Periodic `Full` scans discover changes elsewhere. Check per-path errors. A file created and removed between scans or rewritten without changing any tracked metadata can escape detection.
- JSONL starts at byte zero unless you call `baseline` or `restore`. Each chunk yields byte ranges and newline-terminated bytes via `records()`. Handle `reset()` before parsing a truncated, replaced or rewritten file. JSON decoding belongs to the caller.
- Use `candidate(&batch, &offsets)` for a full checkpoint or `cursor_at(end)` for a per-file journal. Restore the last committed `JsonlCheckpoint` after a restart and start with a full scan.

## Workspace patches and image previews

```python
from base64 import b64decode
from pathlib import Path
from tempfile import TemporaryDirectory

from reme_engine import apply_patch, parse_patch, view_image_bytes

patch = "*** Begin Patch\n*** Add File: note.md\n+Hello\n*** End Patch"
edit, = parse_patch(patch)
assert edit.kind == "add"
with TemporaryDirectory() as workspace:
    apply_patch(workspace, patch)
    note = Path(workspace, edit.path)
    assert note.read_text(encoding="utf-8") == edit.render("")

gif = b64decode("R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw==")
preview = view_image_bytes(gif, detail="high")
assert (preview.width, preview.height) == (1, 1)
assert preview.image_url.startswith("data:image/png;base64,")
```

[`parse_patch(patch)`](src/tools/patch/mod.rs) returns an ordered list of `PatchEdit` objects without writing files. Each has `path`, `kind` and an optional move `destination`. For `add` and `update`, `render(original)` produces the new text. A `delete` has no text to render. A custom backend must check every source and destination before writing.

`apply_patch` accepts UTF-8 add, update, move (within an update), and delete instructions with workspace-relative paths. Updates support ordered context hunks (`@@`) and `*** End of File`. Both the patch and each text file are limited to 8 MiB. Changes run in order. A failure reports the affected path and previously completed changes. Existing file permissions and unchanged line endings are preserved. The function returns one A/M/D summary line per edit.

[`view_image_bytes(data, detail="high")`](src/tools/image.rs) accepts PNG, JPEG, GIF and WebP bytes and prepares the first frame with its display orientation. Input is limited to 32 MiB and 32 million pixels. The preview fits both a longest-edge limit and a budget of 32-pixel-square tiles (high: 2048 pixels / 2500 tiles, original: 6000 / 10000). Validated still PNG, JPEG and WebP bytes pass through when no rotation or resizing is needed. Resizing preserves the format. GIF previews use the first frame as a PNG. The caller owns file access and authorization; ReMe reads images through its scoped FileSystem backend.

`preview.width` and `preview.height` describe the returned image. `preview.image_url` is a data URL.

## Full-text search

```python
from reme_engine import RemeIndex

with RemeIndex(tokenizer="jieba", encoding="utf-8") as index:
    index.upsert("notes/a.md", "南京市长江大桥\nRust BM25 search")
    index.upsert("notes/b.md", b"Python storage\nRust indexing")
    hit = index.search("BM25", limit=5)[0]
    assert (hit.document, hit.lines) == ("notes/a.md", (2,))
    data = index.export_bytes()

with RemeIndex(tokenizer="jieba", encoding="utf-8") as restored:
    restored.import_bytes(data)
    assert restored.stats().documents == 2
    assert restored.delete("notes/b.md")
```

| Method | Behavior |
| --- | --- |
| `upsert(document, content)` | Add or replace an entire document. Accepts `bytes` or `str`; no effective tokens removes the previous record. Validation failures preserve the old record. |
| `delete(document) -> bool` | Remove a document and its postings; return `False` if absent. |
| `key in index`, `document_ids()` | Check membership or list the keys of indexed documents. |
| `is_indexable(text)` | Check whether the configured tokenizer emits any effective terms. |
| `search(query, limit=5, *, allowed_documents=None, window_lines=None, min_score=0.0)` | Return a tuple of read-only hits with `document`, `score`, `coverage`, `lines` and `lines_truncated`. |
| `export_bytes() -> bytes` | Encode the in-memory index, including analysis settings. |
| `import_bytes(data)` | Validate and replace the index atomically; settings must match the receiving instance. |
| `empty_like()` | Create a private staging index sharing its tokenizer and configuration. |
| `export_documents(keys)` | Encode selected postings with a configuration fingerprint. |
| `prepare_update(removed, snapshots)`, `apply_update(update)` | Validate a bounded batch against the global corpus, then install it on the originating index. |
| `window_lines=8`, `min_score=0.0` | Filter by BM25 score first. With a window, rank multi-term queries by distinct-term IDF coverage in the strongest window, then BM25 score and key. Evidence lines favor distinct terms in that window. |
| `stats()` | Read-only `documents`, `terms`, `tokens`, and accounted `allocated_bytes`. |
| `close()` / context manager | Release the instance; repeated close is safe. Existing results remain usable. |

`document` is an opaque caller-owned key, usually a workspace-relative logical path: 1–4128 UTF-8 bytes, without NUL. Rust assigns numeric document IDs internally. It stores shared terms, term frequencies, unique line numbers, and document lengths, without retaining source text or requiring Python to maintain a numeric ID map.

The Python binding accepts a list or tuple of keys in `allowed_documents`, `export_documents(keys)` and `prepare_update(removed, snapshots)`. Each key must satisfy the same rules as a single document key. Rust and Python check the entire batch before ignoring unknown keys or combining duplicates. The count is bounded by `max_documents` and the total UTF-8 size by `max_index_bytes`. An invalid batch leaves the index unchanged.

Stopwords have separate limits of 32,768 entries, 4096 bytes per word and 1 MiB in total. The byte limits also apply after normalization.

### Tokenization and scoring

Constructor options are keyword-only and fixed for the instance:

| Option | Default | Meaning |
| --- | --- | --- |
| `tokenizer` | `"regex"` | Unicode lexical scanning; `"jieba"` uses `jieba-rs` with HMM for Han runs. |
| `encoding` | `"utf-8"` | Strict decoding of `bytes`, using labels supported by `encoding_rs`. Already-decoded `str` bypasses this setting. |
| `lowercase` | `True` | Apply Unicode lowercase normalization to documents, queries, and stopwords. |
| `split_identifiers` | `True` | Index complete identifiers and camelCase, snake_case, and dotted subwords. |
| `stopwords` | `None` | Optional list or tuple; at most 32768 entries, 4096 UTF-8 bytes each, 1 MiB combined, before and after normalization. |
| `k1`, `b` | `1.2`, `0.75` | BM25 frequency saturation and length normalization; finite `k1 > 0`, `0 <= b <= 1`. |
| `index_limits` | `None` | Strict dictionary of limits listed below. |

`BaseFileSystem` remains searchable as a whole and by `base`, `file`, or `system`. `C++`, `C#`, and `R` are retained. The regex tokenizer emits individual Han characters; Jieba emits words. Repeated unchanged terms can borrow the input during analysis instead of allocating a new string for each occurrence.

A complete document is the BM25 scoring unit. Its length and term frequency count all emitted effective tokens, including identifier subwords. Three occurrences on one line count as frequency 3 and one line number. Query terms are deduplicated. IDF is `ln(1 + (N - df + 0.5) / (df + 0.5))`.

Queries retrieve documents matching any term. Scores accumulate only through matching postings; a bounded heap selects Top K. Ties sort by document key. With the default BM25 ordering, hits contain the sorted union of matching line numbers, counted from 1 using LF boundaries. This is neither phrase matching nor a guarantee that all query terms appear on the same line. Python reads source text to build snippets.

`allowed_documents=None` searches the whole index; an empty sequence searches none. Python can filter by paths, tags, or links before ranking. Filter keys are bounded by `max_documents` and, in total bytes, `max_index_bytes`. Filters retain whole-corpus IDF and average length; Python still enforces access permissions. `RemeIndex` has no built-in chunking, embedding, vector search, RRF, file watching or public document version parameter.

### Storage belongs to Python

The caller decides where to save index bytes. This example uses an in-memory store, replaces one document and checks that another survives the update.

```python
from reme_engine import RemeIndex

with RemeIndex() as index:
    index.upsert("a", "first draft")
    index.upsert("b", "unchanged")
    storage = {"fulltext.index": index.export_bytes()}

with RemeIndex() as live, live.empty_like() as staging:
    live.import_bytes(storage["fulltext.index"])
    staging.upsert("a", "final version")
    part = staging.export_documents(("a",))
    update = live.prepare_update(removed=(), snapshots=(part,))
    assert update.document_ids() == ["a"]
    live.apply_update(update)
    assert live.search("final")[0].document == "a"
    assert "b" in live and not live.search("draft")
```

`RemeIndexUpdate.document_ids()` lists the incoming keys. Read it before applying the update. Pass the update back to the same index only once. If the commit fails, prepare a new update before retrying.

No Python `json.dumps()`, dictionary conversion, physical path, file handle, or storage callback is needed. The binary cache includes an internal format marker and checksum; export order is independent of transient document IDs. A missing, incompatible, or corrupt cache can be rebuilt from source documents by Python. Python also coordinates source writes, index updates, tags, and Markdown links.

## Streaming file operations

```python
from reme_engine import RemeEngine

limits, _ = RemeEngine.resolve_limits()
chunk_size = limits["input_chunk_bytes"]
with RemeEngine(limits) as engine:
    with engine.open("digest", {"algorithm": "md5"}) as stream:
        output = bytearray()

        def collect(batch):
            while True:
                output.extend(batch.output)
                if not batch.busy:
                    return batch
                batch = stream.drain()

        batch = collect(stream.drain())
        source = b"abc"
        offset = 0
        while offset < len(source) and not batch.done:
            batch = stream.feed(source[offset:offset + chunk_size])
            offset += batch.consumed
            batch = collect(batch)
        batch = collect(stream.finish())
        assert batch.status == 0
        assert output == b"900150983cd24fb0d6963f7d28e17f72"
```

`engine.open(operation, configuration=None, operation_limits=None)` creates a stream. `engine.validate(...)` checks configuration and compiles embedded programs without running them. Dictionaries reject unknown keys; schemas and defaults are in [config.rs](src/api/config.rs) and [limits.rs](src/api/limits.rs).

| Operations | Main configuration |
| --- | --- |
| `search` | `pattern`, `fixed`, `ignore_case`, context, inversion, `only_matching`, count/quiet/file selection and `max_count`; emits match/context/file events, including `matched_parts` counts. |
| `line_select`, `head`, `tail` | Inclusive line ranges; line/byte counts; positive `tail` line offset through `from_start`. |
| `wc`, `cut`, `uniq`, `tr`, `nl` | LF/ASCII-word/byte counts, field ranges or Unicode code points (`characters=true`), adjacent grouping, byte translation, and line numbering. |
| `sort` | Numeric, reverse, unique and field keys. With `human_numeric=true`, compare sign, size unit and exact decimal prefix in order. |
| `diff` | Two labels and context; bounded UTF-8 unified diff. |
| `digest` | `algorithm="md5"` or `"sha256"`. |
| `paste`, `comm` | Multiple inputs, delimiters, serial mode, or suppressed columns. `comm` requires sorted inputs. |
| `base64`, `hex` | Encode/decode, wrapping, grouping, length and offset. |
| `format`, `sequence` | Format/arguments; arbitrary-precision integer start/step/end and separator. |
| `sed`, `jq`, `awk` | Bounded embedded language subsets described below. |

`RemeEngine.resolve_limits(engine_limits, operation_limits)` validates overrides and returns two dictionaries with effective numeric limits. The optional per-operation state limit inherits the engine limit when omitted. Use the returned `input_chunk_bytes` when splitting input.

Every `RemeBatch` has `consumed`, `output`, `events`, `status`, `busy`, `done`, and `stop_scope`. Supply at most `input_chunk_bytes` (64 KiB by default), advance by actual `consumed`, and drain while `busy=True` before sending more input. Inspect events separately from byte output. Byte output respects `output_chunk_bytes`; an indivisible event larger than this target occupies its own batch. Event sizes include native payload and overhead, without JSON escape expansion, and count toward state and total output limits. Search lines remain subject to `max_record_bytes`. A final status is available only after `finish` and all remaining work; search with no matches and differing diff inputs return status 1.

| Input form | Driving order |
| --- | --- |
| Single input | Initial `drain` → `feed/drain` → `finish/drain`. |
| Logical files for search/sed/awk/jq | Initial `drain`; per file: `begin_file(label)` → `drain` → `feed/drain` → `end_file/drain`; finally `finish/drain`. Labels grant no filesystem access. |
| Diff/paste/comm | Initial `drain`; use `wants()` to choose `feed_input/end_input`, drain after every step, then `finish/drain`. |
| Format/sequence/jq null input | Drain generated work, then `finish/drain`; supply no bytes. |

For `paste`, `comm`, and `diff`, use `stream.feed_inputs(chunks)` when several source buffers are already available. Pass a tuple with one `bytes` object per source, each within `input_chunk_bytes`. Rust follows `wants()` internally and returns `consumed, batch`. Advance each source by its own count in `consumed`, and drain while `batch.busy`. An empty buffer pauses consumption when that source is needed. Use `end_input(i)` for EOF when `wants()` requests it. The call borrows the buffers until it returns.

`done=True` identifies a stop request: `stop_scope="input"` stops the current file, and `"operation"` stops the operation. Still drain and close logical boundaries before finishing. `cancel()` releases native state and its stream slot, reports `CANCELLED` on further work, and skips awk `END`; close is idempotent.

Embedded languages are deliberately limited:

- `sed` supports numeric, regex and last-line (`$`) addresses, ranges, groups, `=`, `p/d/q`, substitutions, captures and global replacement. Line numbers span files.
- `jq`: `slurp` collects input values across logical files into an array subject to the JSON and state limits. Quoted field access supports `."key"`. JSON access, iteration, pipes, construction, arithmetic, conditionals, variables and fixed builtins; no imports, environment access or input callbacks.
- `awk`: BEGIN/END, patterns/actions, fields, variables/arrays, control flow, next/exit, print/printf and fixed builtins; no external processes, file I/O or user functions.

Within these subsets, jq comma outputs bind before pipes; commas separating object fields remain delimiters. `//` streams truthy results, and wide objects evaluate one field at a time without tying their width to VM stack depth. `%` truncates and saturates operands to signed 64-bit integers and rejects a divisor that becomes zero. AWK empty records have zero fields, and regex separators ignore empty matches. Empty or missing fields are empty strings; uninitialized variables and array entries also compare numerically as zero.

Numeric jq indexes, including `has`, truncate toward zero. JSON object keys are stored and traversed in sorted order. AWK `FS=""` splits Unicode characters. Regex alternatives follow Rust's first-matching-branch rule.

jq arithmetic and comparison operators evaluate the right-hand stream first and combine each result with the left-hand results in order. An empty right-hand stream skips the left-hand expression. Object construction evaluates fields in declaration order and stops when a field produces no results.

Regex matching uses Rust regex semantics, without lookaround or pattern backreferences. Replacement captures are supported. These are in-memory operations, not a shell or complete replacements for system sed/jq/awk. AWK strings are decoded once by its parser; the standalone `format` operation also handles shell-style backslash escapes. Diff uses LF boundaries consistently, treating a bare CR as content.

## Limits and concurrency

Index defaults:

| Limit | Default |
| --- | --- |
| `max_documents` | 1,000,000 searchable documents |
| `max_document_bytes` | 8 MiB, checked on input bytes and decoded UTF-8 text |
| `max_tokens_per_document` | 1,000,000 effective occurrences |
| `max_token_bytes` | 4096 bytes |
| `max_index_bytes` | 256 MiB of conservatively accounted state |
| `max_query_bytes` | 64 KiB |
| `max_results` | 1000 |
| `max_lines_per_hit` | 1000; BM25 keeps earliest matches, positional ranking prioritizes evidence from the best window and preserves distinct terms when space permits |
| `max_snapshot_bytes` | 256 MiB |

Index replacements account for the old and prepared document simultaneously; import accounts for both old and incoming index state. A near-full index may reject replacement even if the final state would fit. Empty updates can always remove old records. Input text, the process-shared Jieba dictionary, query scratch space, and Python results are outside `allocated_bytes`; it is not process RSS.

File computation defaults are 16 streams, 16 MiB per stream, 64 MiB shared state, 64 KiB input/output batches, and 20000 work units per step. Operation defaults include 8 MiB total output, 256 KiB records, 4 MiB/50000 records for sort, 2 MiB/20000 lines for diff, 32 KiB programs, and one million VM steps. [limits.rs](src/api/limits.rs) defines the complete contract. Resident indexes have a separate budget.

Native work releases the GIL. Calls on the same mutable index or stream handle are serialized by the caller; an overlapping call immediately raises `INVALID_STATE`. Different handles may run on different worker threads. Synchronous calls still wait for results: asyncio applications should use caller-managed bounded workers and coordinate per-handle ordering. This module creates no thread pool; Rust and Python share process CPU resources. A single operation is not automatically parallelized across cores.

Limits and cooperative steps cannot enforce hard deadlines or process memory usage. Some library calls run to completion. Cancelling a coroutine does not terminate a running native thread.

- Engine and index errors expose `RemeEngineError.code`, `message` and `details`. Results such as hits and batches remain readable after closing their handles.
- Polling can return per-path errors in `errors`. Invalid watcher input can raise `ValueError`. File operations, patches and invalid image bytes can raise `OSError`. An unsupported image `detail` raises `ValueError`.

Each stream call shares one cooperative work budget across input and pending VM/sort work. Records and results are batched inside Rust until this budget or the output target is reached, reducing Python boundary crossings while preserving partial consumption, backpressure, and stop boundaries. Batch boundaries are not record boundaries.

## Development and release

Use the [pinned Rust toolchain](rust-toolchain.toml) and a native linker for engine work. Start in the repository root in a POSIX shell. The native tests run from [tests/native/main.rs](tests/native/main.rs).

```bash
(
  set -e
  cd engine
  rustup component add rustfmt clippy
  cargo fmt --all -- --check
  cargo clippy --locked --all-targets --features python -- -D warnings
  cargo test --locked
)
```

Build and test the same checkout in a fresh virtual environment. Build the source distribution first. Use a fresh Cargo target directory for the wheel build to avoid reusing a binary from an earlier source distribution. The [Python suite](tests/python/) then runs against that installed wheel. An application environment may still have an older extension even when the version number matches.

```bash
(
  set -e
  work=$(mktemp -d)
  python -m venv "$work/venv"
  . "$work/venv/bin/activate"
  python -m pip install build 'pytest>=9.2'
  (cd engine && CARGO_TARGET_DIR="$work/target" python -m build --outdir "$work/dist")
  python -m pip install "$work"/dist/reme_engine-*.whl
  python -I -m pytest -c engine/pyproject.toml engine/tests/python -q
)
```

Rust tests cover the stream protocol, budgets, BM25 scoring and updates, watchers and embedded programs. Python tests check installed package metadata, type declarations, native calls and concurrency. Run `pre-commit run --all-files` from the repository’s development environment before submitting changes.

See [small-file read and search benchmarks](https://reme.agentscope.io/en/research/performance).

[Engine CI](../.github/workflows/ci-rust.yml) uses the [shared build](../.github/workflows/_build-engine.yml) to verify the crate, source distribution and wheels. The [release workflow](../.github/workflows/release-engine.yml) matches `engine-v<VERSION>` tags to [Cargo.toml](Cargo.toml). Manual runs can build only or select registries. Publishing uses the repository’s crates.io token and PyPI trusted publisher. Update the [application pin](../pyproject.toml) only after publishing the selected engine version.

## Source map

| Path | Responsibility |
| --- | --- |
| [`src/lib.rs`](src/lib.rs) | Public Rust modules and re-exports. |
| [`src/api/`](src/api/) | Operation configuration, limits, batches, errors and capabilities. |
| [`src/runtime/`](src/runtime/) | Stream lifecycle, budgets, input records and output backpressure. |
| [`src/ops/`](src/ops/) | Operation implementations, embedded languages and [multi-input handling](src/ops/merge/inputs.rs). |
| [AWK](src/ops/awk/vm/) and [jq](src/ops/jq/vm/) | AWK separates variable storage, builtins and pending output. jq separates expression evaluation and result collection. Both resume from the last completed step. |
| [`src/fulltext/`](src/fulltext/) | Tokenization, postings, BM25 and snapshots. |
| [`src/watcher/`](src/watcher/) | File scans, JSONL records and cursors. |
| [`src/tools/`](src/tools/) | Patch parsing, workspace edits and image previews. |
| [`src/bindings/mod.rs`](src/bindings/mod.rs) | Python exports. Sibling modules handle conversion, locking and GIL boundaries. |
| [`src/bindings/watcher/`](src/bindings/watcher/) | Shared metadata in `mod.rs`, file polling in `files.rs` and JSONL progress in `jsonl.rs`. |
| [`reme_engine.pyi`](reme_engine.pyi) | Public Python types. Maturin installs these as `reme_engine/__init__.pyi` alongside `py.typed`. |
| [Native integration tests](tests/native/) | Run operation, protocol, index and watcher tests from `main.rs`. |
| [Python binding tests](tests/python/) | Verify the public API, input validation and handle lifetime against the wheel built from this source. |

[Cargo.toml](Cargo.toml) declares dependencies and [Cargo.lock](Cargo.lock) pins their versions. Dependency licenses are listed in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).

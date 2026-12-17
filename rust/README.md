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

The index, stream and image APIs operate on supplied text or bytes. Watchers and `apply_patch` access files under a directory authorized by the caller.

## Polling from Python

Both watchers work independently of `RemeEngine`. Each synchronous `poll()` releases the GIL. The caller schedules scans and can interrupt a scan from another thread with `cancel()`. Watchers use no OS event subscriptions or background threads and never write to the source directory.

```python
from reme_engine import RemeFileWatcher, RemeJsonlWatcher

with RemeFileWatcher("notes", suffixes=["md"]) as files:
    baseline = files.poll()
    for change in files.poll().changes:
        print(change.kind, change.path)

with RemeJsonlWatcher("sessions", pattern="*/*/*/rollout-*.jsonl") as sessions:
    sessions.baseline()  # Skip history only on first activation.
    batch = sessions.poll()
    for chunk in batch.chunks:
        print(chunk.path, chunk.start, chunk.end, len(chunk.data))
    sessions.ack(batch)  # Printing counts as successful handling in this example.
```

- Supply an existing directory. Results use relative `pathlib.Path` objects. Use `/` between pattern components. Each `*` matches within one component. Combine `recursive`, `suffixes` and `filenames` to narrow the scan.
- The first full `RemeFileWatcher` poll only builds a snapshot. Then use `poll(files=[...])` for active files, `poll(subtrees=[...])` for directory discovery and periodic `poll()` calls for full scans. Check each result's `errors` to distinguish failed lookups from deletions.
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
from reme_engine import apply_patch, view_image_bytes

apply_patch(workspace, "*** Begin Patch\n*** Add File: notes/a.md\n+Hello\n*** End Patch")
# image_bytes comes from the caller's authorized storage read.
preview = view_image_bytes(image_bytes, detail="high")
# preview.image_url is a data URL. width and height describe the returned image.
```

`apply_patch` accepts UTF-8 add, update, move (within an update), and delete instructions with workspace-relative paths. Updates support ordered context hunks (`@@`) and `*** End of File`. Both the patch and each text file are limited to 8 MiB. Changes run in order. A failure reports the affected path and previously completed changes. Existing file permissions and unchanged line endings are preserved. The function returns one A/M/D summary line per edit.

[`view_image_bytes(data, detail="high")`](src/tools/image.rs) accepts PNG, JPEG, GIF and WebP bytes and prepares the first frame with its display orientation. Input is limited to 32 MiB and 32 million pixels. The preview fits both a longest-edge limit and a budget of 32-pixel-square tiles (high: 2048 pixels / 2500 tiles, original: 6000 / 10000). Validated still PNG, JPEG and WebP bytes pass through when no rotation or resizing is needed. Resizing preserves the format. GIF previews use the first frame as a PNG. The caller owns file access and authorization; ReMe reads images through its scoped FileSystem backend.

The path-based `view_image(workspace, path, ...)` API has been removed. Read authorized image bytes through the caller's storage backend and pass them to `view_image_bytes(data, ...)`.

## Installation

Standard CPython 3.11+ is supported. Matching prebuilt wheels require no Rust toolchain:

```bash
python -m pip install reme-engine
```

Maturin reads the engine version from `rust/Cargo.toml`. After publishing an engine release to PyPI, update the `reme-engine` dependency in the root `pyproject.toml` when ReMe is ready to use it.

To build from this repository, install Rust 1.100.1 with a native linker, then run from the repository root:

```bash
python -m pip install ./rust
```

`rust/pyproject.toml` uses Maturin to build the same crate with its optional `python` feature. `abi3-py311` enables one stable-ABI wheel per platform for standard CPython 3.11 and newer. The wheel configuration targets both x86_64 and ARM64 on Linux (glibc), macOS, and Windows. PyPy, free-threaded Python, and musl wheels are not configured.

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
| `search(query, limit=5, *, allowed_documents=None)` | Return a tuple of read-only hits: `document`, `score`, `coverage`, `lines`, `lines_truncated`. |
| `export_bytes() -> bytes` | Encode the in-memory index, including analysis settings. |
| `import_bytes(data)` | Validate and replace the index atomically; settings must match the receiving instance. |
| `empty_like()` | Create a private staging index sharing its tokenizer and configuration. |
| `export_documents(keys)` | Encode selected postings with a configuration fingerprint. |
| `prepare_update(removed, snapshots)`, `apply_update(update)` | Validate a bounded batch against the global corpus, then install it on the originating index. |
| `search(query, limit, allowed_documents=[uri], window_lines=8, min_score=0)` | Filter eligible files and BM25 scores. Rank multi-term queries by local distinct-term IDF coverage, file BM25 and key. Return lines in evidence order, favoring representatives of distinct terms from the strongest window, then earlier lines. |
| `stats()` | Read-only `documents`, `terms`, `tokens`, and accounted `allocated_bytes`. |
| `close()` / context manager | Release the instance; repeated close is safe. Existing results remain usable. |

`document` is an opaque caller-owned key, usually a workspace-relative logical path: 1–4128 UTF-8 bytes, without NUL. Rust assigns numeric document IDs internally. It stores shared terms, term frequencies, unique line numbers, and document lengths, without retaining source text or requiring Python to maintain a numeric ID map.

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

Rust only converts memory data. A Python-owned store can persist and reload the returned bytes directly:

```python
# These read/write methods belong to the caller's storage implementation.
storage.write("fulltext.index", index.export_bytes())
index.import_bytes(storage.read("fulltext.index"))
```

No Python `json.dumps()`, dictionary conversion, physical path, file handle, or storage callback is needed. The binary cache includes an internal format marker and checksum; export order is independent of transient document IDs. A missing, incompatible, or corrupt cache can be rebuilt from source documents by Python. Python also coordinates source writes, index updates, tags, and Markdown links.

## Streaming file operations

```python
from reme_engine import RemeEngine

with RemeEngine() as engine:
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
            batch = stream.feed(source[offset:offset + 65536])
            offset += batch.consumed
            batch = collect(batch)
        batch = collect(stream.finish())
        assert batch.status == 0
        assert output == b"900150983cd24fb0d6963f7d28e17f72"
```

`engine.open(operation, configuration=None, operation_limits=None)` creates a stream. `engine.validate(...)` checks configuration and compiles embedded programs without running them. Dictionaries reject unknown keys; schemas and defaults are in [config.rs](src/api/config.rs) and [limits.rs](src/api/limits.rs).

| Operations | Main configuration |
| --- | --- |
| `search` | `pattern`, `fixed`, `ignore_case`, context, inversion, count/quiet/file selection and `max_count`; emits match/context/file events. |
| `line_select`, `head`, `tail` | Inclusive line ranges; line/byte counts; positive `tail` line offset through `from_start`. |
| `wc`, `cut`, `uniq`, `tr`, `nl` | LF/ASCII-word/byte counts, field ranges or Unicode code points (`characters=true`), adjacent grouping, byte translation, and line numbering. |
| `sort` | Numeric, reverse, unique and field keys. With `human_numeric=true`, compare sign, size unit and exact decimal prefix in order. |
| `diff` | Two labels and context; bounded UTF-8 unified diff. |
| `digest` | `algorithm="md5"` or `"sha256"`. |
| `paste`, `comm` | Multiple inputs, delimiters, serial mode, or suppressed columns. `comm` requires sorted inputs. |
| `base64`, `hex` | Encode/decode, wrapping, grouping, length and offset. |
| `format`, `sequence` | Format/arguments; arbitrary-precision integer start/step/end and separator. |
| `sed`, `jq`, `awk` | Bounded embedded language subsets described below. |

Every `RemeBatch` has `consumed`, `output`, `events`, `status`, `busy`, `done`, and `stop_scope`. Supply at most 64 KiB, advance by actual `consumed`, and drain while `busy=True` before sending more input. Inspect events separately from byte output. Byte output respects `output_chunk_bytes`; an indivisible event larger than this target occupies its own batch. Event sizes include native payload and overhead, without JSON escape expansion, and count toward state and total output limits. Search lines remain subject to `max_record_bytes`. A final status is available only after `finish` and all remaining work; search with no matches and differing diff inputs return status 1.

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
- `jq`: JSON access, iteration, pipes, construction, arithmetic, conditionals, variables and fixed builtins; no imports, environment access or input callbacks.
- `awk`: BEGIN/END, patterns/actions, fields, variables/arrays, control flow, next/exit, print/printf and fixed builtins; no external processes, file I/O or user functions.

Within these subsets, jq comma outputs bind before pipes; commas separating object fields remain delimiters. `//` streams truthy results, and wide objects evaluate one field at a time without tying their width to VM stack depth. `%` truncates and saturates operands to signed 64-bit integers and rejects a divisor that becomes zero. AWK empty records have zero fields, and regex separators ignore empty matches. Empty or missing fields are empty strings; uninitialized variables and array entries also compare numerically as zero.

Numeric jq indexes, including `has`, truncate toward zero. JSON object keys are stored and traversed in sorted order. AWK `FS=""` splits Unicode characters. Regex alternatives follow Rust's first-matching-branch rule.

jq arithmetic and comparison operators evaluate the right-hand stream first and combine each result with the left-hand results in order. An empty right-hand stream skips the left-hand expression. Object construction evaluates fields in declaration order and stops when a field produces no results.

Regex matching uses Rust regex semantics, without lookaround or pattern backreferences. Replacement captures are supported. These are in-memory operations, not a shell or complete replacements for system sed/jq/awk. The unused `sed.extended` option is rejected; omit it, as all patterns use Rust regex syntax. AWK strings are decoded once by its parser; the standalone `format` operation also handles shell-style backslash escapes. Diff uses LF boundaries consistently, treating a bare CR as content.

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

Limits and cooperative steps are not hard deadlines or RSS enforcement. Some library calls cannot be interrupted mid-call. Coroutine cancellation does not terminate a running native thread. Errors use `RemeEngineError.code/message/details`; results are read-only and remain valid after their handle closes.

Each stream call shares one cooperative work budget across input and pending VM/sort work. Records and results are batched inside Rust until this budget or the output target is reached, reducing Python boundary crossings while preserving partial consumption, backpressure, and stop boundaries. Batch boundaries are not record boundaries.

## Development and release

Run from the repository root, with the toolchain pinned by `rust/rust-toolchain.toml`:

```bash
rustup component add --toolchain 1.100.1 rustfmt clippy
cargo +1.100.1 fmt --manifest-path rust/Cargo.toml --all -- --check
cargo +1.100.1 clippy --locked --manifest-path rust/Cargo.toml --all-targets --features python -- -D warnings
cargo +1.100.1 test --locked --manifest-path rust/Cargo.toml
pre-commit run --all-files

python -m pip install build pytest
python -m build rust --outdir rust/dist
python -m pip install --force-reinstall rust/dist/reme_engine-*.whl
python -I -m pytest -c rust/python_tests/pytest.ini rust/python_tests -q
```

The build first creates an sdist, then builds the wheel from that sdist. Rust tests cover operation behavior, stream lifecycle, budgets, independent BM25 scoring, tokenization, transactional updates, and cache validation. Python tests exercise the installed extension, package metadata/types, and threaded use. Engine CI checks rustfmt and Clippy. Run `cargo +1.100.1 fmt --manifest-path rust/Cargo.toml --all` to apply formatting.

The benchmark compares all 21 operations with local commands. Install a release wheel and the command-line tools listed in [run.py](benchmarks/run.py). On macOS the runner prefers the system binaries, including `openssl`, `seq`, `jq` and `xxd`.

```bash
python rust/benchmarks/run.py --output-dir /tmp/reme-engine-bench --repetitions 7 --chunks 512,4096,65536
cargo +1.100.1 run --release --locked --manifest-path rust/Cargo.toml --example benchmark -- /tmp/reme-engine-bench/cases.json 7 65536
```

The Python runner creates deterministic inputs and CLI references, verifies output/status, and records medians, hashes, input/output sizes, and API-call counts. The Rust example checks the same references without Python. Native runs load inputs before timing. Python timings include opening the stream, collecting events and rendering comparable output. CLI timings include process startup and pipes. For `diff`, `paste` and `comm`, the CLI reads two prepared files during timing. For `format` and `sequence`, both sides take their input from arguments. Only the VM step limit is raised to 100 million. Results depend on the host's tools: macOS/BSD measurements do not establish GNU/Linux performance. Generated inputs and results belong outside the repository; without `--output-dir`, the runner creates a temporary directory. Use `--prepare` to generate references without timing.

`ci-rust.yml` validates the native package. `_build-engine.yml` builds the crate, sdist and platform wheels for the independent `release-engine.yml` workflow. `engine-v<VERSION>` tags select the Cargo version; manual runs can select registry publication or build-only validation. Publishing requires the repository's crates.io token and PyPI trusted publisher setup.

| Path | Responsibility |
| --- | --- |
| `src/api/` | Public typed configurations, limits, batches, errors, and capability information. |
| `src/runtime/` | Stream lifecycle, shared budgets, input records, and output backpressure. |
| `src/ops/` | Fixed operation implementations; internal parsers/VMs for embedded languages. |
| `src/fulltext/` | Tokenization, document/posting state, BM25 and in-memory cache codec. |
| `src/bindings/` | Python conversion, shared handle locking, GIL boundaries and read-only results. |
| `tests/`, `python_tests/` | Rust tests and installed Python extension tests. |
| `reme_engine.pyi` | Python public type declarations, included by Maturin. |

The crate declares its dependencies in [Cargo.toml](Cargo.toml). Builds use Rust 1.100.1 and the versions in [Cargo.lock](Cargo.lock). Dependency licenses are listed in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).

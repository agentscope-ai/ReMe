# ReMe Engine

[English](README.md) | [简体中文](README_ZH.md)

ReMe's in-memory engine for BM25 full-text search and streaming file operations. One Rust crate, `reme-engine`, also provides the Python package `reme-engine` with the import name `reme_engine`.

The engine has two independent objects:

| Object | Responsibility |
| --- | --- |
| `RemeIndex` | Native tokenization, document-level inverted index, BM25 ranking, and index bytes import/export. |
| `RemeEngine` | Shared limits and lifecycle for `RemeStream`, which incrementally runs 21 file operations. |

Python owns source documents, authorization, storage, write ordering, and worker scheduling. Rust operates on supplied text or bytes; it does not open files, launch subprocesses, invoke storage callbacks, or create a background service. Indexes are derived data that can be rebuilt from source documents. The existing Python retrieval workflows have not yet switched to this API.

## Installation

Standard CPython 3.11+ is supported. Matching prebuilt wheels require no Rust toolchain:

```bash
python -m pip install reme-engine==0.1.0
```

ReMe installs this separate package as a dependency. Its version comes from `rust/Cargo.toml`; the ReMe application has its own version.

To build from this repository, install Rust 1.88 with a native linker, then run from the repository root:

```bash
python -m pip install ./rust
```

`rust/pyproject.toml` uses Maturin to build the same crate with its optional `python` feature. `abi3-py311` enables one stable-ABI wheel per platform for standard CPython 3.11 and newer. The wheel configuration targets Linux glibc x86_64/aarch64, macOS x86_64/arm64, and Windows x86_64. PyPy, free-threaded Python, and musl wheels are not configured.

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
| `search(query, limit=5, *, allowed_documents=None)` | Return a tuple of read-only hits: `document`, `score`, `lines`, `lines_truncated`. |
| `export_bytes() -> bytes` | Encode the in-memory index, including analysis settings. |
| `import_bytes(data)` | Validate and replace the index atomically; settings must match the receiving instance. |
| `stats()` | Read-only `documents`, `terms`, `tokens`, and accounted `allocated_bytes`. |
| `close()` / context manager | Release the instance; repeated close is safe. Existing results remain usable. |

`document` is an opaque caller-owned key, usually a workspace-relative logical path: 1–4096 UTF-8 bytes, without NUL. Rust assigns numeric document IDs internally. It stores shared terms, term frequencies, unique line numbers, and document lengths, without retaining source text or requiring Python to maintain a numeric ID map.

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

Queries retrieve documents matching any term. Scores accumulate only through matching postings; a bounded heap selects Top K. Ties sort by document key. Hits contain the sorted union of matching line numbers, counted from 1 using LF boundaries. This is neither phrase matching nor a guarantee that all query terms appear on the same line. Python reads source text to build snippets.

`allowed_documents=None` searches the whole index; an empty sequence searches none. Python can filter by paths, tags, or links before ranking. Filter keys are bounded by `max_documents` and, in total bytes, `max_index_bytes`. Filters retain whole-corpus IDF and average length; Python still enforces access permissions. There is no chunking, embedding, vector search, RRF, file watcher, or public document version parameter.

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
| `wc`, `cut`, `uniq`, `tr`, `nl` | LF/ASCII-word/byte counts, field ranges, adjacent grouping, byte translation, and line numbering. |
| `sort` | Numeric/reverse/unique options and field keys; exact decimal-prefix comparison. |
| `diff` | Two labels and context; bounded UTF-8 unified diff. |
| `digest` | `algorithm="md5"` or `"sha256"`. |
| `paste`, `comm` | Multiple inputs, delimiters, serial mode, or suppressed columns. `comm` requires sorted inputs. |
| `base64`, `hex` | Encode/decode, wrapping, grouping, length and offset. |
| `format`, `sequence` | Format/arguments; arbitrary-precision integer start/step/end and separator. |
| `sed`, `jq`, `awk` | Bounded embedded language subsets described below. |

Every `RemeBatch` has `consumed`, `output`, `events`, `status`, `busy`, `done`, and `stop_scope`. Supply at most 64 KiB, advance by actual `consumed`, and drain while `busy=True` before sending more input. Inspect events separately from byte output. A final status is available only after `finish` and all remaining work; search with no matches and differing diff inputs return status 1.

| Input form | Driving order |
| --- | --- |
| Single input | Initial `drain` → `feed/drain` → `finish/drain`. |
| Logical files for search/sed/awk/jq | Initial `drain`; per file: `begin_file(label)` → `drain` → `feed/drain` → `end_file/drain`; finally `finish/drain`. Labels grant no filesystem access. |
| Diff/paste/comm | Initial `drain`; use `wants()` to choose `feed_input/end_input`, drain after every step, then `finish/drain`. |
| Format/sequence/jq null input | Drain generated work, then `finish/drain`; supply no bytes. |

`done=True` identifies a stop request: `stop_scope="input"` stops the current file, and `"operation"` stops the operation. Still drain and close logical boundaries before finishing. `cancel()` releases native state and its stream slot, reports `CANCELLED` on further work, and skips awk `END`; close is idempotent.

Embedded languages are deliberately limited:

- `sed`: numeric/regex addresses and ranges, `p/d/q`, substitutions, captures and global replacement.
- `jq`: JSON access, iteration, pipes, construction, arithmetic, conditionals, variables and fixed builtins; no imports, environment access or input callbacks.
- `awk`: BEGIN/END, patterns/actions, fields, variables/arrays, control flow, next/exit, print/printf and fixed builtins; no external processes, file I/O or user functions.

Regex matching uses Rust regex semantics, without lookaround or pattern backreferences. Replacement captures are supported. These are in-memory operations, not a shell or complete replacements for system sed/jq/awk.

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
| `max_lines_per_hit` | 1000; retain earliest lines and mark truncation |
| `max_snapshot_bytes` | 256 MiB |

Index replacements account for the old and prepared document simultaneously; import accounts for both old and incoming index state. A near-full index may reject replacement even if the final state would fit. Empty updates can always remove old records. Input text, the process-shared Jieba dictionary, query scratch space, and Python results are outside `allocated_bytes`; it is not process RSS.

File computation defaults are 16 streams, 16 MiB per stream, 64 MiB shared state, 64 KiB input/output batches, and 20000 work units per step. Operation defaults include 8 MiB total output, 256 KiB records, 4 MiB/50000 records for sort, 2 MiB/20000 lines for diff, 32 KiB programs, and one million VM steps. [limits.rs](src/api/limits.rs) defines the complete contract. Resident indexes have a separate budget.

Native work releases the GIL. Calls on the same mutable index or stream handle are serialized by the caller; an overlapping call immediately raises `INVALID_STATE`. Different handles may run on different worker threads. Synchronous calls still wait for results: asyncio applications should use caller-managed bounded workers and coordinate per-handle ordering. This module creates no thread pool; Rust and Python share process CPU resources. A single operation is not automatically parallelized across cores.

Limits and cooperative steps are not hard deadlines or RSS enforcement. Some library calls cannot be interrupted mid-call. Coroutine cancellation does not terminate a running native thread. Errors use `RemeEngineError.code/message/details`; results are read-only and remain valid after their handle closes.

## Development and release

Run from the repository root, with the toolchain pinned by `rust/rust-toolchain.toml`:

```bash
rustup component add --toolchain 1.88.0 rustfmt clippy
cargo +1.88.0 fmt --manifest-path rust/Cargo.toml --all -- --check
cargo +1.88.0 clippy --locked --manifest-path rust/Cargo.toml --all-targets --features python -- -D warnings
cargo +1.88.0 test --locked --manifest-path rust/Cargo.toml
pre-commit run --all-files

python -m pip install build pytest
python -m build rust --outdir rust/dist
python -m pip install --force-reinstall rust/dist/reme_engine-*.whl
python -I -m pytest -c rust/python_tests/pytest.ini rust/python_tests -q
```

The build first creates an sdist, then builds the wheel from that sdist. Rust tests cover operation behavior, stream lifecycle, budgets, independent BM25 scoring, tokenization, transactional updates, and cache validation. Python tests exercise the installed extension, package metadata/types, and threaded use. Pre-commit and CI check rustfmt and Clippy; run `cargo +1.88.0 fmt --manifest-path rust/Cargo.toml --all` to apply formatting.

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

Direct dependencies serve these capabilities: `regex`, `memchr`, and `jieba-rs` for matching/tokenization; `encoding_rs` for decoding; `serde`/`serde_json` for typed configuration and JSON operations; `base64`, `md-5`, and `sha2` for codecs/digests/cache integrity; `num-bigint`/`num-traits` for exact integer sequences; `similar` for diff; optional `pyo3` for Python bindings. Cargo owns `Cargo.lock`; builds use `--locked` and Rust 1.88-compatible versions. [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) includes dependency license notices. Mirage informed architecture and test scenarios; its source files were not copied.

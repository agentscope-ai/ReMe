# Rust engine and Python bindings

Trace `head -n 1` to separate file access, byte processing and command status. ReMe’s file layer checks paths and permissions. The [Python bindings](../../engine/reme_engine.pyi) pass authorized data to `reme-engine`. For a Shell operation, the engine takes byte chunks and returns bytes or events.

![The file layer supplies two lines after authorization. Head consumes six bytes and finish returns the status.](../figure/reme5/stream.svg)

## Why consume only six bytes? {#head}

Run this in the ReMe environment. The input lives entirely in memory, so the service can stay offline.

```python
from reme_engine import RemeEngine

with RemeEngine() as engine:
    with engine.open("head", {"count": 1}) as stream:
        batch = stream.feed(b"first\nsecond\n")
        print(batch.output, batch.consumed, batch.done)
        print(stream.finish().status)
```

```text
b'first\n' 6 True
0
```

The first line takes six bytes including the newline. `done` means the operation needs no more input. `finish()` returns the final status. Whether an upstream reader can stop also depends on [writes and exit status in the Shell pipeline](./shell_engine.md).

## Drive a stream of arbitrary length {#protocol}

The example fits in one tiny chunk. A general caller handles every `RemeBatch` according to the [stream protocol](../../engine/README.md#streaming-file-operations).

1. Call `resolve_limits` and split input at the effective `input_chunk_bytes` boundary. After `open`, drain any initial output.
2. After `feed`, advance by `consumed` only and retain the rest of the input. Collect `output` and `events`. While `busy` is true, call `drain()` to collect pending output before deciding whether to feed more input.
3. At EOF or `done`, call `finish()`, collect the remaining output and check `status`. For multi-file searches, mark file boundaries to preserve paths and line numbers.

## Where to investigate {#source}

| Symptom | Trace |
| --- | --- |
| A path is denied or the wrong bytes arrive | [Authorization and file reads](../../reme/plugins/file_system/runtime/files.py) → [storage backend](../../reme/plugins/file_system/components/storage/) |
| Bytes are correct but output or stopping is wrong | [Async driver](../../reme/plugins/file_system/components/file_system/engine.py) → [bindings](../../engine/src/bindings/stream.rs) → [stream state](../../engine/src/runtime/stream.rs) → [line operations](../../engine/src/ops/lines.rs) |
| `search` ranks candidates incorrectly | [Full-text index](./indexes/full_text.md) and [Rust scoring](../../engine/src/fulltext/search.rs) |
| A new JSONL record is missing from a session | [Incremental reads and cursors](../../engine/src/watcher/jsonl.rs) and [turn assembly](./data_collection.md) |

The app pins the engine in [pyproject.toml](../../pyproject.toml). After changing Rust, [run native tests and test the new wheel](../../engine/README.md#development-and-release) in isolation. A service restart alone will load the previously installed extension.

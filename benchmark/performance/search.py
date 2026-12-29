"""Measure BM25 updates, filtered queries and retrieval quality."""

import json
import random
import re
import string
from collections import Counter, defaultdict
from importlib.resources import files as package_files
from time import perf_counter

from reme_engine import RemeIndex

from reme.core.schema import RemePath
from reme.plugins.file_system.components.index.source import SourceDocument
from reme.plugins.file_system.schema.file_system import FileBlob

from .common import latency, rounds


def matches(index, query):
    """Compare both evidence and ranking for the same query."""
    return [(hit.document, hit.score, hit.lines) for hit in index.search(query)]


def updates(size, repeats, *, changed=1, delete=False):
    """Apply the same edit batch to a populated index and a fresh rebuild."""
    docs = {f"remefs://project/{i}.md": f"# Section {i}\nobservations for day {i}" for i in range(size)}
    paths = list(docs)[:changed]
    final = docs.copy()
    for path in paths:
        docs[path] += "\nprevious"
        if delete:
            del final[path]
        else:
            final[path] += "\nreplacement"

    samples = {"rebuild": [], "incremental": []}
    for trial in range(repeats + 1):
        with RemeIndex() as full, RemeIndex() as delta:
            for key, text in docs.items():
                delta.upsert(key, text)
            for strategy in reversed(samples) if trial % 2 else samples:
                start = perf_counter()
                if strategy == "incremental":
                    for path in paths:
                        if delete:
                            delta.delete(path)
                        else:
                            delta.upsert(path, final[path])
                else:
                    for key, text in final.items():
                        full.upsert(key, text)
                elapsed = (perf_counter() - start) * 1000
                if trial:
                    samples[strategy].append(elapsed)
            for query in ("previous", "replacement", "observations"):
                if matches(delta, query) != matches(full, query):
                    raise ValueError(f"Index update disagrees with rebuild for {query}")
            if delta.search("previous") or delta.stats().documents != len(final):
                raise ValueError("Stale postings or incorrect indexed document count")
            if not delete and not delta.search("replacement"):
                raise ValueError("Replacement is missing from the index")
    return {
        "files": size,
        "changed": len(paths),
        "operation": "delete" if delete else "replace",
        **{name: latency(times) for name, times in samples.items()},
    }


def filters(size, repeats):
    paths = [f"remefs://project/{i}.md" for i in range(size)]
    with RemeIndex(index_limits={"max_results": max(size, 10)}) as index:
        for i, path in enumerate(paths):
            index.upsert(path, "alpha beta " * (i % 5 + 1))
        for count in sorted({min(size, n) for n in (1, 100, 1000, size)}):
            candidates = paths[:count]
            allowed = set(candidates)

            def filter_after_search():
                hits = index.search("alpha", size)
                return [(hit.document, hit.score, hit.lines) for hit in hits if hit.document in allowed][:10]

            def filter_in_search():
                hits = index.search("alpha", 10, allowed_documents=candidates)
                return [(hit.document, hit.score, hit.lines) for hit in hits]

            methods = {"post_filter": filter_after_search, "native_filter": filter_in_search}
            samples = {key: [] for key in methods}
            expected = filter_after_search()
            for trial, name in rounds(methods, repeats):
                start = perf_counter()
                hits = methods[name]()
                elapsed = (perf_counter() - start) * 1000
                if hits != expected:
                    raise ValueError(f"{name} disagrees with full ranking for {count} allowed documents")
                if trial:
                    samples[name].append(elapsed)
            yield {"files": size, "allowed": count, **{name: latency(times) for name, times in samples.items()}}


def build(workspace, sample=False):
    words = (
        package_files("reme.plugins.file_system.components.index.keyword")
        .joinpath("stopwords.txt")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    options = dict(
        k1=1.5, b=0.75, split_identifiers=False, stopwords=words + list(string.ascii_lowercase + "0123456789_")
    )
    files, rows = RemeIndex(**options), RemeIndex(**options)
    offsets, sample_words = {}, {}
    stopwords = set(words)
    word_pattern = re.compile(r"[a-zA-Z]{3,22}|[\u4e00-\u9fff]{2,6}")
    directory = workspace / "project"
    if directory.is_symlink():
        raise ValueError("Expected a project directory, not a symlink")
    for path in sorted(directory.rglob("*.md")):
        if path.is_symlink() or not path.is_file():
            continue
        uri = str(RemePath.from_relative(path.relative_to(workspace).as_posix()))
        document = SourceDocument.parse(FileBlob.from_bytes(RemePath.parse(uri), path.read_bytes()))
        body, offsets[uri] = document.body, document.offset
        files.upsert(uri, body)
        for line, content in enumerate(body.split("\n"), offsets[uri] + 1):
            if sample:
                sample_words.setdefault(uri, {})[line] = [
                    w for w in word_pattern.findall(content.lower()) if w not in stopwords
                ]
            if content.strip():
                rows.upsert(f"{line}\n{uri}", content)
    return files, rows, offsets, sample_words


def sample_queries(documents):
    """Deterministic weak labels, alternating same-line and nearby-line pairs in project notes."""
    rng = random.Random(1641)
    frequency = Counter()
    for lines in documents.values():
        frequency.update({word for words in lines.values() for word in words})
    paths = list(documents)
    rng.shuffle(paths)
    queries = []
    for path in paths:
        rows = {
            n: [w for w in words if 2 <= frequency[w] <= len(documents) * 0.4] for n, words in documents[path].items()
        }
        same_line = len(queries) % 2 == 0
        pairs = [
            (i, j)
            for i, words in rows.items()
            if words
            for j in ([i] if same_line else range(i + 1, i + 8))
            if rows.get(j) and len(set(words + rows[j])) > 1
        ]
        rng.shuffle(pairs)
        for i, j in pairs:
            first = rng.choice(rows[i])
            others = [w for w in rows[j] if w != first]
            if others:
                queries.append(
                    {
                        "query": first + " " + rng.choice(others),
                        "path": RemePath.parse(path).relative,
                        "lines": sorted({i, j}),
                    }
                )
                break
        if len(queries) == 64:
            break
    return queries


def measure(index, queries, offsets, mode, window=None):
    found = covered = total_lines = 0
    times = []
    for sample in queries:
        query = sample["query"]
        expected = str(RemePath.from_relative(sample["path"]))
        labels = set(sample["lines"])
        start = perf_counter()
        hits = index.search(query, 5, window_lines=window)
        times.append(1000 * (perf_counter() - start))
        evidence = defaultdict(set)
        for hit in hits:
            if mode == "line":
                number, uri = hit.document.split("\n", 1)
                evidence[uri].add(int(number))
            else:
                evidence[hit.document].update(offsets[hit.document] + n for n in hit.lines)
        found += expected in evidence
        covered += len(labels & evidence[expected])
        total_lines += len(labels)
    return dict(
        file_hit_at_5=round(found / len(queries), 3),
        evidence_recall_at_5=round(covered / total_lines, 3),
        **{key: round(value, 3) for key, value in latency(times).items()},
    )


def labelled_queries(path):
    """Read one JSON value per physical line with one-based evidence coordinates."""
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            lines = row.get("lines") if isinstance(row, dict) else None
            if not isinstance(lines, list) or not lines or any(type(n) is not int or n < 1 for n in lines):
                raise ValueError(f"{path}:{number}: expected lines to be a non-empty list of positive integers")
            yield row


def retrieval(workspace, labels, windows):
    files, rows, offsets, samples = build(workspace, sample=labels is None)
    with files, rows:
        if not files.stats().documents:
            raise ValueError("no indexed Markdown files under project/")
        queries = list(labelled_queries(labels)) if labels is not None else sample_queries(samples)
        if not queries:
            raise ValueError("provide at least one query with a source path and an original line")
        return {
            "labels": "supplied" if labels else "sampled from source text",
            "source_files": len(offsets),
            "indexed_files": files.stats().documents,
            "queries": len(queries),
            "indexed_lines": rows.stats().documents,
            "file_index_bytes": len(files.export_bytes()),
            "line_index_bytes": len(rows.export_bytes()),
            "line": measure(rows, queries, offsets, "line"),
            "file": measure(files, queries, offsets, "file"),
            **{f"positional_{n}": measure(files, queries, offsets, "positional", n) for n in windows},
        }

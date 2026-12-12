"""Compare retrieval units against labelled Markdown files without modifying the workspace.

Usage: python -m scripts.benchmark_file_search WORKSPACE [QUERIES.jsonl] [--windows 4 8 16]
One query per line: {"query":"SQLite rollback","path":"daily/release.md","lines":[10,12]}.
Reports file and evidence recall at five results and native query latency in milliseconds.
"""

import argparse
import json
import math
import random
import re
import statistics
import string
from collections import Counter, defaultdict
from importlib.resources import files as package_files
from pathlib import Path
from time import perf_counter

from reme_engine import RemeIndex

from reme.components.index.source import SourceDocument
from reme.schema.file_path import RemePath
from reme.schema.file_system import FileBlob


def build(workspace, sample=False):
    words = (
        package_files("reme.components.index.keyword")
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
    for root in ("daily", "digest"):
        directory = workspace / root
        if directory.is_symlink():
            continue
        for path in sorted(directory.rglob("*.md")):
            if path.is_symlink() or not path.is_file():
                continue
            uri = str(RemePath.from_relative(path.relative_to(workspace).as_posix()))
            document = SourceDocument.parse(FileBlob(path.read_bytes(), version=None, mtime=None))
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
    """Deterministic weak labels, alternating same-line and nearby-line pairs in each source tree."""
    rng = random.Random(1641)
    frequency = Counter()
    for lines in documents.values():
        frequency.update({word for words in lines.values() for word in words})
    queries = []
    for root in ("daily", "digest"):
        paths = [path for path in documents if RemePath.parse(path).parts[0] == root]
        rng.shuffle(paths)
        samples = []
        for path in paths:
            rows = {
                n: [w for w in words if 2 <= frequency[w] <= len(documents) * 0.4]
                for n, words in documents[path].items()
            }
            same_line = len(samples) % 2 == 0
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
                    samples.append(
                        {
                            "query": first + " " + rng.choice(others),
                            "path": RemePath.parse(path).relative,
                            "lines": sorted({i, j}),
                        }
                    )
                    break
            if len(samples) == 64:
                break
        queries.extend(samples)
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
        median_ms=round(statistics.median(times), 3),
        p95_ms=round(sorted(times)[math.ceil(len(times) * 0.95) - 1], 3),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("queries", type=Path, nargs="?", help="labelled JSONL, otherwise sample source text")
    parser.add_argument("--windows", type=int, nargs="+", default=[8], help="positional ranking widths to compare")
    args = parser.parse_args()
    files, rows, offsets, samples = build(args.workspace, sample=args.queries is None)
    queries = (
        [json.loads(row) for row in args.queries.read_text().splitlines() if row.strip()]
        if args.queries
        else sample_queries(samples)
    )
    if not queries or any(not row["lines"] for row in queries):
        parser.error("provide at least one query with a source path and an original line")
    with files, rows:
        print(
            json.dumps(
                {
                    "labels": "supplied" if args.queries else "sampled from source text",
                    "source_files": len(offsets),
                    "indexed_files": files.stats().documents,
                    "queries": len(queries),
                    "indexed_lines": rows.stats().documents,
                    "file_index_bytes": len(files.export_bytes()),
                    "line_index_bytes": len(rows.export_bytes()),
                    "line": measure(rows, queries, offsets, "line"),
                    "file": measure(files, queries, offsets, "file"),
                    **{f"positional_{n}": measure(files, queries, offsets, "positional", n) for n in args.windows},
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()

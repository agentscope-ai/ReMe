"""Compare incremental BM25 updates with rebuilding the same file corpus.

Run with python -m scripts.benchmark_keyword_upsert_delta --repeats 9 --sections 20 80.
The measured operation excludes fixture creation, disk I/O and result verification.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

from reme_engine import RemeIndex


def matches(index, query):
    """Compare both evidence and ranking for the same query."""
    return [(hit.document, hit.score, hit.lines) for hit in index.search(query)]


def benchmark(sections, repeats):
    """Alternate the order of both strategies and check changed and unchanged postings."""
    docs = {f"remefs://daily/{i}.md": f"# Section {i}\nobservations for day {i}" for i in range(sections)}
    path = next(iter(docs))
    docs[path] += "\nprevious"
    changed = docs[path].replace("previous", "replacement")
    samples = {"rebuild": [], "incremental": []}
    for trial in range(repeats + 1):
        with RemeIndex() as full, RemeIndex() as delta:
            for key, text in docs.items():
                delta.upsert(key, text)
            for strategy in reversed(samples) if trial % 2 else samples:
                start = time.perf_counter()
                if strategy == "incremental":
                    delta.upsert(path, changed)
                else:
                    for key, text in docs.items():
                        full.upsert(key, changed if key == path else text)
                elapsed = (time.perf_counter() - start) * 1000
                if trial:
                    samples[strategy].append(elapsed)
            for query in ("previous", "replacement", "observations"):
                assert matches(delta, query) == matches(full, query)
            assert not delta.search("previous") and delta.search("replacement")[0].document == path
    return {"files": sections, "median_ms": {name: statistics.median(data) for name, data in samples.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--sections", type=int, nargs="+", default=[20, 80])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or min(args.sections) < 1:
        parser.error("repeats and section counts must be positive")
    results = [benchmark(count, args.repeats) for count in args.sections]
    report = json.dumps({"repeats": args.repeats, "results": results}, indent=2)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

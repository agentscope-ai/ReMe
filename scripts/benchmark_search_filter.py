"""Measure filtered file search against a full-corpus ranking followed by Python filtering.

Run with python -m scripts.benchmark_search_filter --sizes 20000 100000 --repeats 7.
"""

import argparse
import json
import math
import statistics
import time

from reme_engine import RemeIndex


def measure(operation, repeats):
    """Exclude warmup and report end-to-end latency per call."""
    result = operation()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        hits = operation()
        samples.append((time.perf_counter() - start) * 1000)
        assert hits == result
    return result, {
        "median_ms": statistics.median(samples),
        "p95_ms": sorted(samples)[math.ceil(len(samples) * 0.95) - 1],
    }


def benchmark(size, repeats):
    paths = [f"remefs://daily/{i}.md" for i in range(size)]
    with RemeIndex(index_limits={"max_results": max(size, 10)}) as index:
        for i, path in enumerate(paths):
            index.upsert(path, "alpha beta " * (i % 5 + 1))
        for count in sorted({min(size, n) for n in (1, 100, 1000)}):
            candidates = paths[:count]
            allowed = set(candidates)

            def filter_after_search():
                hits = index.search("alpha", size)
                return [(hit.document, hit.score) for hit in hits if hit.document in allowed][:10]

            def filter_in_search():
                hits = index.search("alpha", 10, allowed_documents=candidates)
                return [(hit.document, hit.score) for hit in hits]

            expected, baseline = measure(filter_after_search, repeats)
            result, filtered = measure(filter_in_search, repeats)
            assert result == expected
            yield {"files": size, "allowed": count, "post_filter": baseline, "native_filter": filtered}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[20000, 100000])
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if min(args.sizes) < 1 or args.repeats < 1:
        parser.error("sizes and repeats must be positive")
    rows = [row for size in args.sizes for row in benchmark(size, args.repeats)]
    print(json.dumps({"repeats": args.repeats, "results": rows}, indent=2))


if __name__ == "__main__":
    main()

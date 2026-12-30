"""Score the first five files returned by the search Job."""

from statistics import mean


def evidence_rank(hits, path, line):
    """Context around a match is not evidence that the labelled line matched."""
    for rank, hit in enumerate(hits, 1):
        if hit["path"] == path and any(line in passage["matched_lines"] for passage in hit["passages"]):
            return rank
    return None


def summarize(ranks, baseline):
    """Compare each query to the same query and scope without sibling files."""
    unchanged = [ranks[q] == rank for q, rank in baseline.items() if rank is not None]
    return {
        "hit_at_1": mean(rank == 1 for rank in ranks.values()),
        "hit_at_5": mean(rank is not None for rank in ranks.values()),
        "mrr_at_5": mean(1 / rank if rank is not None else 0 for rank in ranks.values()),
        "stable_rank": mean(unchanged) if unchanged else None,
    }

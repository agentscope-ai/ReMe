"""Keep evidence coverage separate from the order of conflicting notes."""

from unittest.mock import patch

from benchmark.paired_retrieval.__main__ import measure, rank, score
from reme import ReMe


def test_evidence_needs_the_correct_path_and_matched_line():
    hits = [
        {"path": "other", "passages": [{"matched_lines": [2]}]},
        {"path": "target", "passages": [{"start_line": 1, "end_line": 3, "matched_lines": [1]}]},
    ]
    assert rank(hits, "target", 2) is None
    hits[1]["passages"].append({"matched_lines": [2]})
    assert rank(hits, "target", 2) == 2


def test_same_top_hit_for_both_queries_and_missing_versions():
    # A ranker that always prefers the latest version can retrieve both but fail the pair.
    same_top_hit = ((2, 1), (1, 2))
    correct = ((1, 2), (1, 2))
    missing = ((None, 1), (1, None))
    assert score([same_top_hit, correct, missing]) == {
        "queries": 6,
        "target_at_5": 5,
        "target_first": 4,
        "previous_first": 1,
        "current_first": 3,
        "both_at_5": 4,
        "target_before_other": 3,
        "pairs": 3,
        "pairs_both_first": 1,
    }


async def test_month_control_selects_the_matching_source(tmp_path):
    async with ReMe(plugins=["file-system"], workspace={"root": str(tmp_path)}) as app:
        with patch.object(app, "call", wraps=app.call) as calls:
            results = await measure(app, "travel budget", "3000 USD", "2000 USD", repeat=0, swap=True)
        queries = [c.kwargs["query"] for c in calls.await_args_list if c.args == ("search",)]
        assert queries == [
            "previous travel budget",
            "current travel budget",
            "previous travel budget March",
            "current travel budget September",
        ]
        all_matches = await app.call("search", query="travel budget", limit=7)
        assert all_matches.success and len(all_matches.metadata["results"]) == 7
    assert [target for target, _ in results["with_month"]] == [1, 1]
    assert len(results["without_month"]) == 2

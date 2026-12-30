"""Check evidence scoring independently of the engine's current ranking policy."""

import pytest

from benchmark.cross_project_retrieval.experiment import measure_corpus, notes
from benchmark.cross_project_retrieval.metrics import evidence_rank, summarize


def test_rank_requires_both_the_project_file_and_the_matched_line():
    target = "remefs://project/alpha/database.md"
    sibling = "remefs://project/alpha-archive/database.md"
    hits = [
        {"path": sibling, "passages": [{"matched_lines": [2]}]},
        {"path": target, "passages": [{"start_line": 1, "end_line": 3, "matched_lines": [1]}]},
    ]
    assert evidence_rank(hits, target, 2) is None
    hits[1]["passages"].append({"matched_lines": [2]})
    assert evidence_rank(hits, target, 2) == 2


def test_paired_scores_count_lost_evidence_and_skip_baseline_misses():
    before = {"a": 1, "b": 2, "c": 1, "d": None}
    after = {"a": 1, "b": 3, "c": None, "d": 2}
    scores = summarize(after, before)
    assert scores["hit_at_1"] == 0.25
    assert scores["hit_at_5"] == 0.75
    assert scores["mrr_at_5"] == pytest.approx(11 / 24)
    assert scores["stable_rank"] == pytest.approx(1 / 3)
    assert summarize(after, dict.fromkeys(before))["stable_rank"] is None


def test_equal_size_controls_keep_the_target_project_fixed():
    target = dict(notes("baseline", 0))
    corpora = [dict(notes(condition, 25)) for condition in ("unrelated", "same", "conflicting")]
    for corpus in corpora:
        assert target.items() <= corpus.items()
        assert len(corpus) == len(target) + 100
        assert corpus.keys() == corpora[0].keys()
    sibling = "remefs://project/alpha-archive/0/database.md"
    assert [corpus[sibling] for corpus in corpora] == [
        "calendar reminders 120",
        "postgres port 5432",
        "postgres port 6432",
    ]


async def test_sibling_is_searchable_only_in_the_workspace_control():
    observations = await measure_corpus("local", "conflicting", 1)
    for kind in ("specific", "broad"):
        for scope in ("path", "grant", "workspace"):
            ranks, other = observations[scope, kind]
            assert len(ranks) == 4
            assert all(rank is not None for rank in ranks.values())
            assert other == (1 if scope == "workspace" else 0)

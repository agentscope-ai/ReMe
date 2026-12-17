"""Incremental ranking stays equal to a fresh index of live documents."""

import random
from pathlib import Path

import pytest

from reme.components.index.keyword import BM25Index


@pytest.mark.asyncio
async def test_incremental_scores_match_full_rebuild(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = random.Random(417)
    Path("notes").mkdir()
    roots = ["remefs://notes"]
    async with BM25Index(source_dirs=roots) as index, BM25Index(name="reference", source_dirs=roots) as reference:
        for iteration in range(40):
            path = Path("notes") / f"doc-{rng.randrange(12)}.md"
            if iteration % 4 == 0:
                path.unlink(missing_ok=True)
            else:
                path.write_text(" ".join(rng.choices(["alpha", "beta", "gamma"], k=rng.randrange(8))))
            await index.reconcile()
            await reference.rebuild()
            assert index.document_ids == reference.document_ids
            actual = await index.ranked_files("alpha beta", 30, scope=index.source_scope)
            expected = await reference.ranked_files("alpha beta", 30, scope=reference.source_scope)
            assert {r.path: r.score for r in actual} == pytest.approx({r.path: r.score for r in expected})

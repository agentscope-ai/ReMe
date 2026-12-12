"""Incremental ranking stays equal to a fresh index of live documents."""

import random

import pytest

from reme.components.index.keyword import BM25Index


@pytest.mark.asyncio
async def test_incremental_scores_match_full_rebuild(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = random.Random(417)
    docs = {}
    async with BM25Index() as index, BM25Index(name="reference") as reference:
        for iteration in range(40):
            key = f"doc-{rng.randrange(12)}"
            if iteration % 4 == 0:
                docs.pop(key, None)
                await index.delete_docs([key, key, "absent"])
            else:
                docs[key] = " ".join(rng.choices(["alpha", "beta", "gamma"], k=rng.randrange(8)))
                await index.add_docs({key: docs[key]})
            await reference.reset_index(docs)
            assert index.document_ids == reference.document_ids
            assert await index.retrieve("alpha beta", 30) == pytest.approx(await reference.retrieve("alpha beta", 30))

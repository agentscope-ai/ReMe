"""Regression tests for embedding store cache reporting in HealthCheckStep."""

# pylint: disable=protected-access

import asyncio
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np

from reme.components.embedding_store.local_embedding_store import LocalEmbeddingStore
from reme.core.context import ApplicationContext
from reme.enumeration import ComponentEnum
from reme.steps.common.health_check import HealthCheckStep, _embedding_status


class _FakeAsEmbedding:
    """Minimal embedding provider stub for offline LocalEmbeddingStore tests."""

    dimensions = 512 * 1024  # 524,288 float16 elements == 1.00 MiB per vector
    vector_space_id = "fakespace881"

    def initialize_model(self):
        """No-op provider initialization."""

    async def __call__(self, texts: list[str], **_kwargs):
        return [np.ones(self.dimensions, dtype=np.float16).tolist() for _ in texts]


def test_embedding_status_reads_local_embedding_store_cache():
    """_embedding_status reflects LocalEmbeddingStore._cache count and ndarray memory."""
    dims = 512 * 1024
    store = SimpleNamespace(
        _cache=OrderedDict(),
        enable_cache=True,
        max_cache_size=10,
        dimensions=dims,
        is_started=True,
        is_healthy=True,
    )

    before = _embedding_status(store)
    assert before["cache_size"] == 0
    assert before["memory"] == "0.00 MB"

    LocalEmbeddingStore._cache_put(store, "demo", np.ones(dims, dtype=np.float16))
    assert LocalEmbeddingStore._cache_get(store, "demo") is not None

    after = _embedding_status(store)
    assert after["cache_size"] == 1
    assert float(after["memory"].removesuffix(" MB")) >= 1.0


def test_embedding_status_falls_back_to_legacy_embedding_cache_attr():
    """Custom components exposing _embedding_cache without _cache remain supported."""
    legacy_store = SimpleNamespace(
        _embedding_cache={"k1": np.ones(4, dtype=np.float16)},
        dimensions=4,
        is_started=True,
        is_healthy=True,
    )

    status = _embedding_status(legacy_store)
    assert status["cache_size"] == 1


def test_health_check_step_reports_populated_local_embedding_store(tmp_path):
    """HealthCheckStep reports nonzero cache_size and memory for a real LocalEmbeddingStore."""
    context = ApplicationContext(workspace_dir=str(tmp_path))
    store = LocalEmbeddingStore(name="default", app_context=context)
    store.as_embedding = _FakeAsEmbedding()
    store._is_started = True
    context.components = {
        ComponentEnum.EMBEDDING_STORE: {"default": store},
    }

    initial = asyncio.run(HealthCheckStep(app_context=context)())
    initial_emb = initial.metadata["health"]["components"]["embedding_store"]["default"]
    assert initial_emb["cache_size"] == 0

    store._cache_put("entry-1", np.ones(store.dimensions, dtype=np.float16))

    populated = asyncio.run(HealthCheckStep(app_context=context)())
    populated_emb = populated.metadata["health"]["components"]["embedding_store"]["default"]
    assert populated_emb["cache_size"] == 1
    assert float(populated_emb["memory"].removesuffix(" MB")) >= 1.0

"""Offline coverage for LongMemEval session selection and ingestion."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from benchmark.longmemeval import run as longmemeval

pytestmark = pytest.mark.external_plugin


@pytest.fixture
def benchmark_case(tmp_path, monkeypatch):
    """Use out-of-order synthetic sessions and a stub application boundary."""
    dates = ["2025/01/04 (Sat) 09:00", "2025/01/02 (Thu) 09:00", "2025/01/01 (Wed) 09:00", "2025/01/03 (Fri) 09:00"]
    session_ids = ["future", "second", "first", "third"]
    item = {
        "question_id": "offline-question",
        "question_type": "multi-session",
        "question": "Which sessions were observed?",
        "answer": "synthetic answer",
        "question_date": "2025/01/03 (Fri) 12:00",
        "haystack_dates": dates,
        "haystack_session_ids": session_ids,
        "haystack_sessions": [[{"role": "user", "content": session_id}] for session_id in session_ids],
    }
    config = {
        "dataset": {"workspace_root": str(tmp_path / "workspaces")},
        "evaluation": {"filter_future_sessions": True},
        "reme": {"config": "benchmark"},
        "output": {"log_to_file": False},
    }

    async def run_job(name, **_kwargs):
        """Record real runner calls without starting providers or memory jobs."""
        answer = "yes" if name == "answer_judge" else "synthetic answer"
        return SimpleNamespace(success=True, answer=answer, metadata={})

    app = SimpleNamespace(
        context=SimpleNamespace(metadata={}, get_job_count=lambda _name: 0),
        start=AsyncMock(),
        close=AsyncMock(),
        run_job=AsyncMock(side_effect=run_job),
    )
    monkeypatch.setattr(longmemeval, "create_reme_app", lambda **_kwargs: app)
    return item, config, app


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "limit,filter_future,expected",
    [
        (1, True, ["first"]),
        (2, True, ["first", "second"]),
        (10, True, ["first", "second", "third"]),
        (0, True, ["first", "second", "third"]),
        (None, True, ["first", "second", "third"]),
        (2, False, ["first", "second"]),
        (0, False, ["first", "second", "third", "future"]),
    ],
)
async def test_session_limit_controls_ingestion_after_chronological_selection(
    benchmark_case, limit, filter_future, expected
):
    """A positive cap selects the earliest eligible sessions without losing their IDs."""
    item, config, app = benchmark_case
    original = deepcopy(item)
    if limit is not None:
        config["dataset"]["max_sessions"] = limit
    config["evaluation"]["filter_future_sessions"] = filter_future

    result = await longmemeval.evaluate_item(item, config, item_index=0)

    ingestions = [call.kwargs for call in app.run_job.await_args_list if call.args == ("auto_memory",)]
    assert [call["session_id"] for call in ingestions] == expected
    assert [call["messages"][0]["content"] for call in ingestions] == expected
    assert [call["date"] for call in ingestions] == sorted(call["date"] for call in ingestions)
    assert result["sessions_ingested"] == len(expected)
    assert item == original
    app.start.assert_awaited_once()
    app.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_eval_only_does_not_truncate_or_rebuild_existing_memory(benchmark_case):
    """Changing the ingestion cap cannot prune an eval-only workspace."""
    item, config, app = benchmark_case
    config["dataset"]["max_sessions"] = 1
    workspace = Path(config["dataset"]["workspace_root"]) / "item_0" / ".reme"
    workspace.mkdir(parents=True)
    note = workspace / "preserved.md"
    note.write_text("existing memory", encoding="utf-8")

    await longmemeval.evaluate_item(item, config, item_index=0, eval_only=True)

    assert [call.args[0] for call in app.run_job.await_args_list] == ["agentic_answer", "answer_judge"]
    assert note.read_text(encoding="utf-8") == "existing memory"
    app.close.assert_awaited_once()

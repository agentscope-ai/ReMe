"""Compose the installed benchmark plugins in their own ReMe environment."""

import pytest

from reme import Application
from reme.config import resolve_app_config
from reme.enumeration import ComponentEnum


@pytest.mark.external_plugin
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("candidate", "judge_backend"),
    [
        ("lme", "lme_answer_judge_step"),
        ("beam", "beam_rubric_judge_step"),
    ],
)
async def test_benchmark_candidate_and_judge_plugins_compose(candidate, judge_backend, tmp_path):
    config = resolve_app_config(
        config="benchmark",
        plugins=[candidate, f"{candidate}-judge"],
        workspace_dir=str(tmp_path),
        log_to_file=False,
        enable_logo=False,
    )
    async with Application(**config) as app:
        assert {"auto_memory", "search", "agentic_answer", "answer_judge"} <= app.context.jobs.keys()
        assert app.context.registry.get(ComponentEnum.STEP, judge_backend) is not None
        assert "judge" in app.context.components["as_llm"]
        assert "judge" in app.context.components["agent_wrapper"]

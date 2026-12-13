"""Tests for the server-owned ``injected_job_kwargs`` wrapper mechanism.

Each agent wrapper merges these kwargs into every job tool call after
receiving the model's arguments, rejects model-supplied conflicts, and hides
the injected keys from the tool schema exposed to the model.
"""

# pylint: disable=protected-access,missing-function-docstring
import pytest

from reme.components.agent.agent_wrapper import AsAgentWrapper, CcAgentWrapper
from reme.core.context import ApplicationContext
from reme.core.job_scope import tool_arguments, tool_parameters
from reme.schema import Response


class _Job:
    result_kind = "auto"
    enabled = enable_serve = True
    step_specs = []
    """Minimal job double recording every call."""

    def __init__(self, name="write"):
        self.name = name
        self.description = "Write a note"
        self.parameters = {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "date": {"type": "string"},
            },
            "required": ["path", "content", "date"],
        }
        self.calls: list[dict] = []

    async def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return Response(answer="done")


# -- base helpers ---------------------------------------------------------------


def test_merge_rejects_model_supplied_conflicts():
    injected = {"_allowed_paths": ["daily/a.md"], "date": "2025-06-01"}
    merged = tool_arguments({"path": "daily/a.md"}, injected)
    assert merged == {"path": "daily/a.md", "_allowed_paths": ["daily/a.md"], "date": "2025-06-01"}

    with pytest.raises(ValueError, match="Private tool arguments"):
        tool_arguments(
            {"_allowed_paths": ["anywhere"], "date": "1999-01-01"},
            injected,
        )


def test_strip_injected_parameters_hides_keys_from_schema():
    job = _Job()
    stripped = tool_parameters(job, {"date": "2025-06-01"})
    assert "date" not in stripped["properties"]
    assert stripped["required"] == ["path", "content"]
    # Underscore keys never appear in schemas; stripping is a no-op then.
    untouched = tool_parameters(job, {"_allowed_paths": ["x"]})
    assert untouched["properties"].keys() == job.parameters["properties"].keys()
    # The original job schema is never mutated.
    assert "date" in job.parameters["properties"]


def test_search_injection_exposes_only_query():
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "limit": {"type": "integer"},
            "min_score": {"type": "number"},
            "start_date": {"type": "string"},
            "end_date": {"type": "string"},
        },
        "required": ["query"],
    }
    injected = {
        "limit": 20,
        "min_score": 0.0,
        "start_date": None,
        "end_date": "2026-07-20",
    }

    job = _Job()
    job.parameters = parameters
    stripped = tool_parameters(job, injected)

    assert stripped["properties"] == {"query": {"type": "string"}}
    assert stripped["required"] == ["query"]


# -- AgentScope wrapper -----------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("injected", [{}, {"_allowed_paths": ["daily/a.md"], "date": "2025-06-01"}])
async def test_as_mcp_tools_enforce_server_owned_arguments(tmp_path, injected):
    context = ApplicationContext(workspace_dir=str(tmp_path))
    job = _Job()
    context.jobs[job.name] = job
    wrapper = AsAgentWrapper(as_llm="", app_context=context)
    kwargs = {"job_tools": [job.name], "tool_context_id": "ctx-1", "injected_job_kwargs": injected}
    (tool,) = wrapper._job_tools(kwargs)
    args = {"path": "daily/a.md", "content": "hi"}
    if "date" not in injected:
        args["date"] = "2025-06-01"
    assert set(tool.input_schema["required"]) == args.keys()
    assert (await tool(**args)).content[0].text == "done"
    assert job.calls == [{**args, **injected, "tool_context_id": "ctx-1"}]
    with pytest.raises(ValueError):
        await tool(**args, tool_context_id="another-session")
    assert len(job.calls) == 1


# -- Claude Code wrapper ----------------------------------------------------------


@pytest.mark.asyncio
async def test_cc_tool_injects_kwargs_and_rejects_conflicts():
    job = _Job()
    tool = CcAgentWrapper._make_tool(job, "ctx-1", {"_allowed_paths": ["daily/a.md"]})

    assert "_allowed_paths" not in tool.input_schema["properties"]

    result = await tool.handler({"path": "daily/a.md", "content": "hi", "date": "2025-06-01"})
    assert result["is_error"] is False
    assert job.calls == [
        {
            "path": "daily/a.md",
            "content": "hi",
            "date": "2025-06-01",
            "_allowed_paths": ["daily/a.md"],
            "tool_context_id": "ctx-1",
        },
    ]

    with pytest.raises(ValueError, match="Private tool arguments"):
        await tool.handler({"path": "daily/a.md", "content": "hi", "_allowed_paths": ["everything"]})
    assert len(job.calls) == 1


# -- AutoMemoryStep ---------------------------------------------------------------

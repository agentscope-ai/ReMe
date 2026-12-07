"""One shared source can independently admit directory slices to project runtimes."""

# pylint: disable=missing-function-docstring,redefined-outer-name

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from reme.schema import Event
from reme.schema.proactive_agent import ManageProactiveRuntimeRequest
from .proactive_helpers import running_system, runtime_config


@pytest.mark.parametrize("keywords", [None, "workspace/ReMe", [1], [""], ["   "]])
def test_path_keywords_require_a_list_of_nonblank_strings(keywords):
    with pytest.raises(ValidationError):
        ManageProactiveRuntimeRequest(action="update", agent_name="auto_project_reme", path_keywords=keywords)


def test_project_presets_index_project_markdown():
    from reme.config import resolve_app_config

    for name in ("proactive", "proactive_cc", "proactive_as"):
        config = resolve_app_config(config=name, log_config=False)
        assert "project_dir" in config["jobs"]["index_update_loop"]["watch_dirs"]
        project = config["components"]["agent_runtime"]["auto_project_reme"]
        assert project["project_name"] == "reme" and project["path_keywords"] == ["workspace/ReMe"]


@pytest.mark.asyncio
async def test_project_filter_happens_before_inbox_admission_and_can_be_cleared(tmp_path):
    config = runtime_config("auto_project_reme", "auto_project_reme")
    async with running_system(tmp_path, runtimes=[config]) as (manager, _, _):

        def event(identifier, directory):
            return Event(
                id=identifier,
                source="codex_dialogue",
                event_ts=datetime.now(timezone.utc),
                description="New dialogue",
                metadata={"working_directory": directory},
            )

        result = await manager.deliver_events(
            ["auto_project_reme"],
            [event("yes", "/Users/me/WORKSPACE/reme2"), event("no", "/workspace/Other")],
        )
        assert result["deliveries"] == {"auto_project_reme": ["yes"]}
        assert not result["errors"] and not result["rejected"]
        runtime = await manager.resolve("auto_project_reme")
        assert await runtime.inbox.pending_ids() == {"yes"}
        result = await manager.deliver_events(["auto_project_reme"], [event("none", "/workspace/Other")])
        assert result["deliveries"] == {"auto_project_reme": []}
        await manager.update("auto_project_reme", {"path_keywords": []})
        await manager.append_events("auto_project_reme", [event("all", "/workspace/Other")])
        assert set(await runtime.inbox.pending_ids()) == {"yes", "all"}


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["codex_dialogue", "claude_code_dialogue", "codex_trace", "claude_code_trace"])
async def test_project_rejects_missing_native_directory_without_retrying_or_blocking_other_targets(tmp_path, source):
    runtimes = [
        runtime_config("auto_project_reme", "auto_project_reme"),
        {"agent_name": "unfiltered", "agent_type": "event", "task_description": "Read incoming events."},
    ]
    async with running_system(tmp_path, runtimes=runtimes) as (manager, _, _):
        event = Event(id="missing-cwd", source=source, event_ts=datetime.now(timezone.utc), description="Incomplete")
        result = await manager.deliver_events(["auto_project_reme", "unfiltered"], [event])
        assert result["deliveries"] == {"unfiltered": [event.id]}
        assert "working_directory" in result["rejected"]["auto_project_reme"]
        assert not result["errors"]
        runtime = await manager.resolve("auto_project_reme")
        assert not await runtime.inbox.pending_ids()
        await manager.update(runtime.name, {"path_keywords": []})
        assert (await manager.append_events(runtime.name, [event]))["event_ids"] == [event.id]

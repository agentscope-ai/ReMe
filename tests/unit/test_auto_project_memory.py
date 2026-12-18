"""Project routing, persisted mapping and independent memory-session receipts."""

# pylint: disable=missing-function-docstring,protected-access,redefined-outer-name

import asyncio
import json

import frontmatter
import pytest
from pydantic import ValidationError

from reme.components.job import BaseJob
from reme.schema import Event
from reme.schema.auto_project import ManageProjectsRequest, match_project, source_path, validate_projects
from reme.schema.proactive_agent import ProactiveRuntimeConfig
from .proactive_helpers import running_system, runtime_config
from .test_manage_connector import preset
from .test_memory_dream import reply_end


@pytest.mark.parametrize(
    "directory,expected",
    [
        ("/work/ReMe", "reme"),
        ("/work/ReMe/tests/unit", "reme"),
        ("/work/ReMe/../ReMe2", "reme"),
        ("/work/ReMe3", None),
        ("/work/reme", None),
        ("/work/ReMe/mobile/ios", "mobile"),
        (r"C:\Work\ReMe\tests", "windows"),
        ("c:/WORK/reme/", "windows"),
        (r"C:\Work\ReMe2", None),
        (r"\\server\share\repo\tests", "unc"),
        ("relative/path", None),
        ("~/work/ReMe", None),
        (None, None),
    ],
)
def test_source_paths_use_directory_boundaries_and_deepest_root(directory, expected):
    projects = validate_projects(
        {
            "reme": ["/work/ReMe/", "/work/ReMe2"],
            "mobile": ["/work/ReMe/mobile"],
            "windows": [r"C:\Work\ReMe"],
            "unc": [r"\\server\share\repo"],
        },
    )
    assert match_project(directory, projects) == expected


@pytest.mark.parametrize("value", ["relative", "~/repo", "C:repo", "", "repo\x00", 4])
def test_source_paths_reject_nonabsolute_values(value):
    with pytest.raises(ValueError):
        source_path(value)


@pytest.mark.parametrize(
    "projects",
    [
        {"a": ["/repo"], "b": ["/repo/."]},
        {"a": ["C:/REPO"], "b": [r"c:\repo"]},
        {"bad/name": []},
        {"CON": []},
        {"..": []},
        {"a": "repo"},
        {"": []},
        {"A": [], "a": []},
    ],
)
def test_ambiguous_roots_and_unsafe_project_names_fail(projects):
    with pytest.raises(ValueError):
        validate_projects(projects)


def test_mapping_uses_shared_project_directory_names_and_explicit_memory_scope():
    from reme.schema.notebook import normalize_project

    values = validate_projects({" 我的项目 ": ["/repo", "/repo/."]})
    assert values == {normalize_project(" 我的项目 "): ["/repo"]}
    with pytest.raises(ValidationError):
        ProactiveRuntimeConfig(agent_name="x", agent_type="event", projects={"a": ["/repo"]})
    with pytest.raises(ValidationError):
        ManageProjectsRequest(action="delete", project_name="a", paths=[])


def event(manager, identifier, cwd, source="custom"):
    return Event(
        id=identifier,
        event_ts=manager.now(),
        source=source,
        description=identifier,
        metadata={"working_directory": cwd} if cwd is not None else {},
    )


@pytest.mark.asyncio
async def test_management_is_atomic_persistent_and_retains_memory(tmp_path):
    config = runtime_config("auto_project", "auto_project")
    async with running_system(tmp_path, runtimes=[config]) as (manager, context, _):
        job = context.jobs["manage_projects"]
        assert (await job(action="list")).answer["projects"] == {}
        results = await asyncio.gather(
            job(action="upsert", project_name="REME", paths=["/work/ReMe"]),
            job(action="upsert", project_name="中文", paths=[r"C:\work\demo"]),
        )
        assert all(result.success for result in results)
        projects = (await job(action="list")).answer["projects"]
        assert projects == {"reme": ["/work/ReMe"], "中文": ["c:/work/demo"]}
        stale = await job(action="upsert", project_name="other", paths=["/other"], expected_projects={})
        assert not stale.success
        runtime = await manager.resolve("auto_project")
        root = tmp_path / "project/reme"
        runtime.files.write(root / "PROJECT.md", "User-owned memory")
        assert (await job(action="delete", project_name="reme", expected_projects=projects)).success
        assert (root / "PROJECT.md").read_text() == "User-owned memory"
    async with running_system(tmp_path, runtimes=[config]) as (manager, context, _):
        assert (await context.jobs["manage_projects"](action="list")).answer["projects"] == {
            "中文": ["c:/work/demo"],
        }
        runtime = await manager.resolve("auto_project")
        assert (await runtime.definition()).projects == {"中文": ["c:/work/demo"]}


@pytest.mark.parametrize("provider", ["codex", "claude_code"])
@pytest.mark.asyncio
async def test_remy_can_create_project_memory_and_connect_harness_dialogues(tmp_path, provider):
    async with preset(tmp_path) as (manager, context, _, connector):
        created = await context.jobs["manage_proactive_runtime"](
            action="create",
            agent_name="auto_project",
            agent_type="event",
            memory_scope="project",
            skills=["memory-dream"],
            job_tools=["list_memory", "search_workspace", "submit_summary"],
            event_trigger={"pending_turns_threshold": 20, "max_interval_hours": 6},
            task_description="Maintain the current project's long-term memory from relevant Harness conversations.",
        )
        assert created.success, created.answer
        projects = context.jobs["manage_projects"]
        listed = await projects(action="list")
        changed = await projects(
            action="upsert",
            project_name="reme",
            paths=["/work/ReMe"],
            expected_projects=listed.answer["projects"],
        )
        assert changed.success and changed.answer["projects"] == {"reme": ["/work/ReMe"]}

        name = f"{provider}_dialogue_cron"
        steps = [step.model_dump() for step in context.app_config.jobs[name].steps]
        steps[0]["runtime_names"] = ["first"]
        steps[1]["runtime_names"] = ["second"]
        job = BaseJob(name=name, app_context=context, steps=steps)
        context.jobs[name] = job
        async with job:
            sources = (await connector(action="list")).answer["items"]
            source = next(item for item in sources if item["source_id"] == f"preset:{name}")
            dialogue = next(item for item in source["outputs"] if item["kind"] == "dialogue")
            updated = await connector(
                action="update",
                source_id=source["source_id"],
                outputs={dialogue["source"]: [*dialogue["runtime_names"], "auto_project"]},
                enabled=True,
            )
            assert updated.success, updated.answer
            assert [output["runtime_names"] for output in updated.answer["outputs"]] == [
                ["first"],
                ["second", "auto_project"],
            ]
            assert updated.answer["available"] and updated.answer["enabled"]
            delivered = await connector(
                action="send",
                runtime_names=["auto_project"],
                events=[
                    event(manager, "related", "/work/ReMe/src", source=dialogue["source"]).model_dump(mode="json"),
                    event(manager, "unrelated", "/work/other", source=dialogue["source"]).model_dump(mode="json"),
                ],
            )
            assert delivered.success, delivered.answer
            runtime = await manager.resolve("auto_project")
            assert await runtime.inbox.pending_ids() == {"related"}
            result = await context.jobs["run_proactive_agent"](agent_name="auto_project")
            assert result.success, result.answer
            assert (tmp_path / "project/reme/PROJECT.md").is_file()
            assert not await runtime.inbox.pending_ids()
            assert (await runtime.inbox.receipts())[-1].metadata["project_name"] == "reme"


@pytest.mark.asyncio
async def test_empty_mapping_and_all_sources_skip_unrelated_events(tmp_path):
    config = runtime_config("auto_project", "auto_project")
    async with running_system(tmp_path, runtimes=[config]) as (manager, context, wrapper):
        await manager.append_events("auto_project", [event(manager, "empty", "/repo")])
        await context.jobs["run_proactive_agent"](agent_name="auto_project")
        assert not wrapper.created
        await manager.update("auto_project", {"projects": {"reme": ["/repo"]}})
        for source in ("codex_dialogue", "claude_code_dialogue", "codex_trace", "screenshot", "custom"):
            result = await manager.append_events(
                "auto_project",
                [
                    event(manager, source + "-yes", "/repo/tests", source),
                    event(manager, source + "-no", "/repo2", source),
                    event(manager, source + "-missing", None, source),
                ],
            )
            assert result["event_ids"] == [source + "-yes"]


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["en", "zh"])
async def test_project_sessions_use_only_their_events_and_shared_tools(tmp_path, monkeypatch, language):
    config = {
        **runtime_config("auto_project", "auto_project"),
        "projects": {"reme": ["/repo", "/repo2"], "mobile": ["/repo/mobile"]},
    }
    async with running_system(tmp_path, language=language, runtimes=[config]) as (manager, context, wrapper):
        runtime = await manager.resolve("auto_project")
        observed = []

        async def generate(query, **options):
            bound = options["injected_job_kwargs"]
            target = bound["_memory_target"]
            name = target["project_name"]
            observed.append(name)
            assert [skill["name"] for skill in options["skills"]] == ["memory-dream"]
            assert "manage_notebook" not in options["job_tools"]
            listing = await context.jobs["list_memory"](**bound)
            assert listing.success, listing.answer
            directory = json.loads(listing.answer)["directory"]
            assert directory == "project/" + name
            (skill,) = options["skills"]
            document = frontmatter.loads((tmp_path / skill["path"]).read_text(encoding="utf-8"))
            assert document["description"] == skill["description"] and name in skill["description"]
            assert name in document.content.splitlines()[0] and f"`{directory}`" in document.content
            for project in ("mobile", "reme"):
                assert (f"`project/{project}`" in document.content) == (name == project)
            root = tmp_path / directory
            assert (root / "PROJECT.md").read_text() == ""
            assert {path.name for path in root.iterdir()} == {"PROJECT.md"}
            assert ("event-reme-1" in query and "event-reme-2" in query) == (name == "reme")
            assert ("event-mobile" in query) == (name == "mobile")
            runtime.files.write(root / "PROJECT.md", "# " + name + "\nConfirmed project facts.\n")
            check = await context.jobs["check_markdown"](**bound)
            assert check.success and check.answer["valid"]
            yield reply_end(options["resume"])

        monkeypatch.setattr(wrapper, "reply_stream", generate)
        await manager.append_events(
            "auto_project",
            [
                event(manager, "event-reme-1", "/repo"),
                event(manager, "event-reme-2", "/repo2"),
                event(manager, "event-mobile", "/repo/mobile/ios"),
            ],
        )
        result = await context.jobs["run_proactive_agent"](agent_name="auto_project")
        assert result.success, result.answer
        assert result.answer["processed"] == 3
        assert {item["project_name"] for item in result.answer["projects"]} == {"reme", "mobile"}
        assert set(observed) == {"reme", "mobile"} and len(wrapper.created) == 2
        receipts = await runtime.inbox.receipts()
        assert {receipt.metadata["project_name"] for receipt in receipts} == {"reme", "mobile"}
        assert not await runtime.inbox.pending_ids()
        assert not (tmp_path / "daily").exists()


@pytest.mark.asyncio
async def test_failed_project_retries_frozen_target_after_restart_and_mapping_changes(tmp_path, monkeypatch):
    config = {**runtime_config("auto_project", "auto_project"), "projects": {"a": ["/a"], "b": ["/b"]}}
    async with running_system(tmp_path, runtimes=[config]) as (manager, context, wrapper):
        seen = []

        async def generate(_query, **options):
            name = options["injected_job_kwargs"]["_memory_target"]["project_name"]
            seen.append(name)
            yield reply_end(options["resume"], status="failed" if name == "b" else "completed")

        monkeypatch.setattr(wrapper, "reply_stream", generate)
        await manager.append_events("auto_project", [event(manager, "1", "/a"), event(manager, "2", "/b")])
        result = await context.jobs["run_proactive_agent"](agent_name="auto_project")
        assert not result.success and seen == ["a", "b"]
        await manager.update("auto_project", {"projects": {"a": ["/a"], "c": ["/b"]}})
        await manager.append_events("auto_project", [event(manager, "3", "/a")])
    async with running_system(tmp_path, runtimes=[config]) as (manager, context, wrapper):
        seen = []

        async def finish(_query, **options):
            seen.append(options["injected_job_kwargs"]["_memory_target"]["project_name"])
            yield reply_end(options["resume"])

        monkeypatch.setattr(wrapper, "reply_stream", finish)
        result = await context.jobs["run_proactive_agent"](agent_name="auto_project")
        assert result.success, result.answer
        assert seen == ["b", "a"]
        assert not await (await manager.resolve("auto_project")).inbox.pending_ids()


@pytest.mark.asyncio
async def test_project_search_filters_before_ranking_and_link_expansion(tmp_path):
    from reme.core.context import RuntimeContext
    from reme.steps.index import SearchStep
    from .test_search_step import TaggedFakeSearchStore, _chunk

    store = TaggedFakeSearchStore(
        chunks=[
            _chunk("outside", "project/other/topic.md", "Other", "keyword", 100),
            _chunk("prefix", "project/reme2/topic.md", "Prefix", "keyword", 90),
            _chunk("inside", "project/reme/topic.md", "Bound", "keyword", 1),
        ],
    )
    async with running_system(tmp_path) as (_, context, _):
        result = await SearchStep(app_context=context, file_store=store)(
            RuntimeContext(
                query="memory",
                limit=1,
                _memory_target={"scope": "project", "project_name": "reme"},
                search_filter={"path_prefix": "project/other/"},
                expand_links=False,
            ),
        )
        assert [item["path"] for item in result.metadata["results"]] == ["project/reme/topic.md"]
        assert all(call[-1]["path_prefix"] == "project/reme/" for call in store.calls)


@pytest.mark.parametrize(
    "content",
    [
        "[source](../../resource/input.md)",
        '<img src="../../resource/input.md">',
        'Preview <img alt="release *preview*" src="../../resource/input.md">',
        "---\nname: topic\ndescription: useful\nsources: [../../resource/input.md]\n---\nUseful facts.",
    ],
)
@pytest.mark.asyncio
async def test_project_rejects_temporary_evidence_and_retains_failed_inputs(tmp_path, monkeypatch, content):
    config = {**runtime_config("auto_project", "auto_project"), "projects": {"reme": ["/repo"]}}
    async with running_system(tmp_path, runtimes=[config]) as (manager, context, wrapper):
        runtime = await manager.resolve("auto_project")
        runtime.files.write(tmp_path / "resource/input.md", "temporary")

        async def generate(_query, **options):
            root = tmp_path / "project/reme"
            runtime.files.write(root / ("topic.md" if content.startswith("---") else "PROJECT.md"), content)
            yield reply_end(options["resume"])

        monkeypatch.setattr(wrapper, "reply_stream", generate)
        await manager.append_events("auto_project", [event(manager, "input", "/repo")])
        result = await context.jobs["run_proactive_agent"](agent_name="auto_project")
        assert not result.success and "temporary resources" in str(result.answer)
        assert await runtime.inbox.pending_ids() == {"input"}


@pytest.mark.asyncio
async def test_pause_between_projects_preserves_remaining_input_and_existing_files(tmp_path, monkeypatch):
    config = {**runtime_config("auto_project", "auto_project"), "projects": {"a": ["/a"], "b": ["/b"]}}
    async with running_system(tmp_path, runtimes=[config]) as (manager, context, wrapper):
        runtime = await manager.resolve("auto_project")
        root = tmp_path / "project/a"
        runtime.files.write(root / "PROJECT.md", "User-owned memory")
        runtime.files.write(root / "todos.json", "Unrelated Notebook content")

        async def generate(_query, **options):
            assert (root / "PROJECT.md").read_text() == "User-owned memory"
            await manager.update("auto_project", {"enabled": False})
            yield reply_end(options["resume"])

        monkeypatch.setattr(wrapper, "reply_stream", generate)
        await manager.append_events("auto_project", [event(manager, "a", "/a"), event(manager, "b", "/b")])
        result = await asyncio.wait_for(context.jobs["run_proactive_agent"](agent_name="auto_project"), 5)
        assert result.success and result.answer["processed"] == 1
        assert await runtime.inbox.pending_ids() == {"b"}
        assert (root / "todos.json").read_text() == "Unrelated Notebook content"


@pytest.mark.asyncio
async def test_failed_project_does_not_block_other_projects(tmp_path, monkeypatch):
    config = {**runtime_config("auto_project", "auto_project"), "projects": {"a": ["/a"], "b": ["/b"]}}
    async with running_system(tmp_path, runtimes=[config]) as (manager, context, wrapper):
        observed = []

        async def generate(_query, **options):
            name = options["injected_job_kwargs"]["_memory_target"]["project_name"]
            observed.append(name)
            failed = name == "a" and observed.count("a") <= 2
            yield reply_end(options["resume"], status="failed" if failed else "completed")

        monkeypatch.setattr(wrapper, "reply_stream", generate)
        await manager.append_events("auto_project", [event(manager, "a", "/a"), event(manager, "b", "/b")])
        result = await context.jobs["run_proactive_agent"](agent_name="auto_project")
        runtime = await manager.resolve("auto_project")
        assert not result.success
        assert observed == ["a", "b"]
        assert await runtime.inbox.pending_ids() == {"a"}
        assert [receipt.metadata["project_name"] for receipt in await runtime.inbox.receipts()] == ["b"]
        await manager.append_events("auto_project", [event(manager, "b2", "/b")])
        assert not (await context.jobs["run_proactive_agent"](agent_name="auto_project")).success
        assert observed == ["a", "b", "a", "b"]
        assert await runtime.inbox.pending_ids() == {"a"}
        assert [receipt.metadata["project_name"] for receipt in await runtime.inbox.receipts()] == ["b", "b"]
        retry = await context.jobs["run_proactive_agent"](agent_name="auto_project")
        assert retry.success, retry.answer
        assert observed == ["a", "b", "a", "b", "a"]
        assert not await runtime.inbox.pending_ids()

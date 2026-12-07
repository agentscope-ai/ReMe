"""Project Runtimes maintain memory without daily records or approval state machines."""

# pylint: disable=missing-function-docstring,protected-access,redefined-outer-name

import pytest

from reme.schema import StreamChunk
from reme.core.context import RuntimeContext
from reme.steps.index import SearchStep
from reme.utils.documents.markdown_validation import MarkdownRun
from .proactive_helpers import running_system, runtime_config, queue_event
from .test_search_step import TaggedFakeSearchStore, _chunk
from .test_memory_dream import reply_end


@pytest.mark.asyncio
@pytest.mark.parametrize("notify", [False, True])
async def test_project_round_reads_empty_description_updates_memory_and_submits_summary(tmp_path, monkeypatch, notify):
    config = runtime_config("auto_project_reme", "auto_project_reme")
    async with running_system(tmp_path, runtimes=[config]) as (manager, context, wrapper):
        runtime = await manager.resolve("auto_project_reme")
        root = tmp_path / "project/reme"
        assert (root / "PROJECT.md").read_text() == ""
        job = context.jobs["manage_notebook"]
        task = (await job(kind="todo", action="create", project="reme", text="Validate release")).answer

        async def generate(query, **options):
            bound = options["injected_job_kwargs"]
            assert bound["_project_name"] == "reme"
            assert [skill["name"] for skill in options["skills"]] == ["project-memory", "manage-notebook"]
            assert "project/reme" in query and "TASK" not in (root / "PROJECT.md").read_text()
            listing = await context.jobs["list_project_memory"](**bound)
            assert listing.success and listing.answer["project_empty"]
            result = await job(kind="todo", action="update", id=task["id"], progress_text="Tests passed", **bound)
            assert result.success
            runtime.files.write(root / "PROJECT.md", "# ReMe\n\nA file-native memory system.\n")
            check = await context.jobs["check_markdown"](**bound)
            assert check.success and check.answer["valid"]
            summary = await context.jobs["submit_summary"](
                messages="Release validation passed" if notify else "",
                **bound,
            )
            assert summary.success and summary.answer["submitted"] == notify
            yield StreamChunk(
                chunk_type="reply_end",
                status="completed",
                chunk={
                    "status": "completed",
                    "result": "Maintained",
                    "session_id": options["resume"],
                    "structured_output": None,
                    "usage": None,
                    "error": None,
                    "raw": {},
                },
            )

        monkeypatch.setattr(wrapper, "reply_stream", generate)
        await queue_event(manager, name="auto_project_reme")
        response = await context.jobs["run_proactive_agent"](agent_name="auto_project_reme")
        assert response.success, response.answer
        assert not list((tmp_path / "daily").rglob("*.md"))
        assert not await runtime.inbox.pending_ids()
        await runtime.recover_handoffs()
        assert len(await context.components["agent_runtime"]["Remy"].inbox.pending_ids()) == int(notify)
        saved = (await job(kind="todo", action="get", id=task["id"])).answer
        assert saved["progress"][0]["text"] == "Tests passed"


@pytest.mark.asyncio
async def test_project_binding_survives_restore_and_notebook_decisions_have_no_extra_permission_gate(tmp_path):
    config = runtime_config("auto_project_reme", "auto_project_reme")
    async with running_system(tmp_path, runtimes=[config]) as (manager, context, _):
        runtime = await manager.resolve("auto_project_reme")
        bound = runtime.session_options()["injected_job_kwargs"]
        task = await context.jobs["manage_notebook"](kind="todo", action="create", text="Decision applied", **bound)
        assert task.success and task.answer["project"] == "reme"
        assert (
            await context.jobs["manage_notebook"](
                kind="todo",
                action="update",
                id=task.answer["id"],
                status="closed",
                **bound,
            )
        ).success
        await manager.delete(runtime.name)
        await manager.create({"agent_name": runtime.name, "agent_type": "event"})
        restored = await manager.resolve(runtime.name)
        assert restored.initial_config.project_name == "reme"
        assert restored.task_path.read_text() == runtime.task_path.read_text()
        with pytest.raises(ValueError, match="one active Runtime"):
            await manager.create({**config, "agent_name": "other_project"})


@pytest.mark.asyncio
async def test_project_markdown_allows_empty_description_and_validates_records_and_topics(tmp_path):
    async with running_system(tmp_path, runtimes=[runtime_config("auto_project_reme")]) as (manager, _, _):
        runtime = await manager.resolve("monitor")
        check = MarkdownRun(runtime.files, runtime.project_directory, profile="project")
        assert check.check()["valid"]
        topic = runtime.project_directory / "design.md"
        topic.write_text("---\nname: design\ndescription: Project design.\n---\n# Design\n\n[Missing](missing.md)\n")
        assert not check.check()["valid"]
        topic.unlink()
        assert check.check()["valid"]
        (runtime.project_directory / "todo.jsonl").write_text("{}\n")
        assert not check.check()["valid"]


@pytest.mark.asyncio
async def test_project_round_can_repair_a_missing_description_before_ack(tmp_path, monkeypatch):
    config = runtime_config("auto_project_reme", "auto_project_reme")
    async with running_system(tmp_path, runtimes=[config]) as (manager, context, wrapper):
        runtime = await manager.resolve("auto_project_reme")
        description = runtime.project_directory / "PROJECT.md"
        description.unlink()

        async def repair(_query, **options):
            bound = options["injected_job_kwargs"]
            report = await context.jobs["check_markdown"](**bound)
            assert report.success and not report.answer["valid"]
            description.write_text("# ReMe\n\nProject description restored from evidence.\n")
            assert (await context.jobs["check_markdown"](**bound)).answer["valid"]
            yield reply_end(options["resume"])

        monkeypatch.setattr(wrapper, "reply_stream", repair)
        await queue_event(manager, name="auto_project_reme")
        response = await context.jobs["run_proactive_agent"](agent_name="auto_project_reme")
        assert response.success, response.answer
        assert not await runtime.inbox.pending_ids()


@pytest.mark.asyncio
async def test_project_search_scopes_before_ranking_and_uses_custom_directory(tmp_path):
    chunks = [
        _chunk("outside", "projects/other/topic.md", "Other project", "keyword", 100),
        _chunk("prefix", "projects/reme-extra/topic.md", "Similar prefix", "keyword", 90),
        _chunk("inside", "projects/reme/topic.md", "Bound project", "keyword", 1),
    ]
    store = TaggedFakeSearchStore(chunks=chunks)
    async with running_system(tmp_path) as (_, context, _):
        context.app_config.project_dir = "projects"
        response = await SearchStep(app_context=context, file_store=store)(
            RuntimeContext(
                query="memory",
                limit=1,
                _search_scope="project",
                _project_name="reme",
                search_filter={"path_prefix": "projects/other/"},
                expand_links=False,
            ),
        )
        assert [item["path"] for item in response.metadata["results"]] == ["projects/reme/topic.md"]
        assert all(call[-1]["path_prefix"] == "projects/reme/" for call in store.calls)

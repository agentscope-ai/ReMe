"""Runtime ownership, configuration and task lifecycle contracts."""

# pylint: disable=missing-function-docstring,protected-access,redefined-outer-name

import asyncio
import json

import frontmatter
import pytest

from reme.core.context import RuntimeContext
from reme.components.proactive import ChatAgentRuntime, ProactiveAgentRuntime, LocalAgentManager
from reme.config import resolve_app_config
from reme.core.registry import R
from reme.enumeration import ComponentEnum
from reme.schema.proactive_agent import ManageProactiveRuntimeRequest
from reme.schema.application_config import ApplicationConfig
from reme.schema.auto_project import MemoryTarget
from reme.steps.proactive.agent_api import AgentListStep, AgentSessionStep, AskAgentStep
from reme.steps.proactive.tools import ManageProactiveRuntimeStep
from .proactive_helpers import running_system, queue_event, runtime_config


@pytest.mark.asyncio
async def test_manager_defaults_can_create_a_task_with_mandatory_validation(tmp_path):
    async with running_system(tmp_path) as (_, context, wrapper):
        manager = LocalAgentManager(
            app_context=context,
            agent_wrapper=wrapper,
            notification_target=context.components["agent_runtime"]["Remy"],
        )
        async with manager:
            await manager.create({"agent_name": "default_task", "agent_type": "event"})
            runtime = await manager.resolve("default_task")
            assert runtime.binding.job_tools == ["check_markdown"]
        with pytest.raises(ValueError, match="disallowed Job tools"):
            LocalAgentManager(
                app_context=context,
                agent_wrapper=wrapper,
                notification_target=context.components["agent_runtime"]["Remy"],
                allowed_job_tools=(),
            )


@pytest.mark.parametrize("name", ["proactive", "proactive_cc", "demo"])
def test_builtin_configuration_has_domain_and_memory_runtimes_and_private_execution_jobs(name):
    config = resolve_app_config(config=name, log_config=False)
    components, jobs = config["components"], config["jobs"]
    assert set(components["agent_runtime"]) == {
        "Remy",
        "auto_memory",
        "notebook_follow_up",
        "auto_fin",
        "tech_news",
        "auto_dream_personal",
        "auto_dream_procedural",
        "auto_dream_wiki",
        "auto_project",
    }
    assert not {"agent_inbox", "proactive_manager"} & components.keys()
    manager = components["agent_manager"]["default"]
    assert set(manager["runtimes"]) == set(components["agent_runtime"]) - {"Remy"}
    assert all(components["agent_runtime"][name]["effort"] == "low" for name in manager["runtimes"])
    assert manager["runtime_defaults"]["effort"] == "low"
    wrapper = components["agent_wrapper"]["default"]
    assert wrapper["sandbox"] == "workspace-write"
    assert wrapper["sandbox_network_access"] is False
    assert components["agent_runtime"]["Remy"]["sandbox_network_access"] is True
    for runtime in [manager["runtime_defaults"], *(components["agent_runtime"][name] for name in manager["runtimes"])]:
        assert runtime.get("sandbox_network_access", wrapper["sandbox_network_access"]) is False
    for job in jobs.values():
        for step in job.get("steps", []) + job.get("init_steps", []):
            assert R.get(ComponentEnum.STEP, step["backend"]) is not None
    for job in [
        "run_chat_agent",
        "process_chat_notifications",
        "chat_notifications_loop",
        "agent_manager_loop",
        "run_proactive_agent",
        "submit_chat_reply",
        "list_memory",
        "submit_summary",
    ]:
        assert jobs[job]["enable_serve"] is False
    for agent_name, bucket in (
        ("auto_dream_personal", "personal"),
        ("auto_dream_procedural", "procedure"),
        ("auto_dream_wiki", "wiki"),
    ):
        runtime = components["agent_runtime"][agent_name]
        assert runtime["agent_type"] == "event" and runtime["skills"] == ["memory-dream"]
        assert runtime["memory_scope"] == bucket
        assert set(runtime["job_tools"]) == {"list_memory", "search_workspace", "submit_summary"}
        assert runtime["max_batch_events"] == 30
    assert "daily_memory_cron" not in jobs
    assert not any(name.startswith("auto_dream_") and name.endswith("_cron") for name in jobs)
    assert components["agent_runtime"]["auto_dream_procedural"]["enabled"] is False
    assert components["agent_runtime"]["auto_dream_personal"]["event_trigger"] == {
        "pending_turns_threshold": 20,
        "max_interval_hours": 6,
    }
    assert (
        not {
            "todo",
            "idea",
            "append_task_events",
            "manage_proactive_agent",
            "run_memory_agent",
            "run_notebook_agent",
            "run_finance_agent",
            "run_news_agent",
        }
        & jobs.keys()
    )


@pytest.mark.parametrize("name", ["proactive", "proactive_cc", "demo"])
def test_builtin_proactive_timezone_respects_deployment_and_explicit_override(name, monkeypatch):
    monkeypatch.setenv("TZ", "Europe/London")
    config = resolve_app_config(config=name, log_config=False)
    assert ApplicationConfig.model_validate(config).timezone == "Europe/London"
    overridden = resolve_app_config(config=name, timezone="America/New_York", log_config=False)
    assert ApplicationConfig.model_validate(overridden).timezone == "America/New_York"


@pytest.mark.asyncio
async def test_distinct_owners_and_create_only_memory(tmp_path):
    async with running_system(tmp_path, initial_memory="Original") as (manager, context, wrapper):
        chat = context.components["agent_runtime"]["Remy"]
        assert isinstance(chat, ChatAgentRuntime) and not manager.runtimes
        response = await ManageProactiveRuntimeStep(app_context=context)(
            agent_type="event",
            action="create",
            agent_name="monitor",
            task_description="Track market changes of 3% or more.",
        )
        assert response.success, response.answer
        task = await manager.resolve("monitor")
        assert isinstance(task, ProactiveAgentRuntime)
        assert task.agent_wrapper is chat.agent_wrapper is wrapper
        assert task.inbox is not chat.inbox and task.outbox.target is chat
        assert "3%" in task.task_path.read_text()
        assert task.is_started and task.inbox.is_started and task.outbox.is_started
        assert not wrapper.turns
        chat.memory_path.write_text("User edited")
    assert not task.is_started and not chat.is_started
    async with running_system(tmp_path, initial_memory="Changed") as (manager, context, _):
        assert context.components["agent_runtime"]["Remy"].memory_path.read_text() == "User edited"


@pytest.mark.asyncio
async def test_delete_cancels_active_and_waiting_work_and_restore_preserves_role_and_files(tmp_path):
    async with running_system(
        tmp_path,
        runtimes=[
            {
                "agent_type": "event",
                "agent_name": "monitor",
                "task_description": "Keep this",
            },
        ],
    ) as (manager, _, wrapper):
        runtime = await manager.resolve("monitor")
        await queue_event(manager)
        entered = asyncio.Event()

        async def work():
            async with runtime.execution():
                entered.set()
                await asyncio.Event().wait()

        active = asyncio.create_task(work())
        await entered.wait()
        waiting = asyncio.create_task(work())
        await asyncio.sleep(0)
        await manager.delete("monitor")
        assert active.cancelled() and waiting.cancelled() and not runtime.is_started
        assert runtime.task_path.read_text() == "Keep this"
        result = await manager.create({"agent_type": "event", "agent_name": "monitor"})
        restored = await manager.resolve("monitor")
        assert result["restored"] and restored.binding == runtime.binding
        assert (await restored.inbox.snapshot())["pending_count"] == 1
        assert restored.task_path.read_text() == "Keep this" and wrapper.is_started


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["release", "cancellation"])
async def test_restore_after_interrupted_delete_starts_a_fresh_runtime(tmp_path, monkeypatch, failure):
    async with running_system(
        tmp_path,
        runtimes=[{"agent_type": "event", "agent_name": "monitor", "task_description": "Keep this"}],
    ) as (manager, _, wrapper):
        runtime = await manager.resolve("monitor")
        await queue_event(manager)
        await runtime.ensure_session({"skills": []}, new=True)
        entered, release = asyncio.Event(), asyncio.Event()

        async def release_session(_identifier):
            entered.set()
            await release.wait()
            if failure == "release":
                raise OSError("Native release failed")

        with monkeypatch.context() as patch:
            patch.setattr(wrapper, "release_session", release_session)
            deletion = asyncio.create_task(manager.delete("monitor"))
            try:
                await asyncio.wait_for(entered.wait(), 2)
                if failure == "cancellation":
                    deletion.cancel("Delete cancelled")
                    await asyncio.sleep(0)
                    assert not deletion.done()
            finally:
                release.set()
                expected = OSError if failure == "release" else asyncio.CancelledError
                with pytest.raises(expected):
                    await deletion
        assert "monitor" not in manager.runtimes and "monitor" not in manager._dynamic
        assert runtime.closed and not runtime.is_started
        result = await manager.create({"agent_type": "event", "agent_name": "monitor"})
        restored = await manager.resolve("monitor")
        assert result["restored"] and restored is not runtime and restored.is_started
        assert (await manager.status("monitor"))["pending_events"] == 1
        assert restored.task_path.read_text() == "Keep this"


@pytest.mark.asyncio
async def test_identity_and_trigger_contracts_and_disk_edits(tmp_path):
    async with running_system(tmp_path, runtimes=[{"agent_type": "event", "agent_name": "monitor"}]) as (manager, _, _):
        for values in ({"run_job": "run_news_agent"}, {"schedule": "0 8 * * *"}, {"max_batch_events": 4}):
            with pytest.raises(ValueError):
                await manager.update("monitor", values)
        for name in ("Remy", "MONITOR", "../outside", "CON"):
            with pytest.raises(ValueError):
                await manager.create({"agent_type": "event", "agent_name": name})
        path = (await manager.resolve("monitor")).config_path
        saved = json.loads(path.read_text())
        saved["enabled"] = False
        path.write_text(json.dumps(saved))
        assert (await manager.status("monitor"))["config"]["enabled"] is False
        with pytest.raises(ValueError):
            ManageProactiveRuntimeRequest(action="update", agent_name="monitor", run_job="run_news_agent")


@pytest.mark.asyncio
async def test_chat_internal_job_preserves_one_service_response_and_formal_binding(tmp_path):
    async with running_system(tmp_path) as (_, context, wrapper):
        queue = asyncio.Queue()
        step = AskAgentStep(app_context=context, agent_runtime="Remy")
        response = await step(RuntimeContext(stream_queue=queue), query="Hello")
        assert response.success and response.answer == "Processed"
        assert wrapper.turns[-1][1]["job_tools"] == [
            "manage_proactive_runtime",
            "manage_connector",
            "manage_notebook",
            "manage_projects",
            "location_list",
        ]
        assert [item["name"] for item in wrapper.turns[-1][1]["skills"]] == [
            "manage-proactive-runtime",
            "manage-connector",
            "manage-notebook",
            "manage-projects",
        ]
        assert not any(chunk.chunk_type == "done" for chunk in list(queue._queue))
        listing = (await AgentListStep(app_context=context, agent_runtime="Remy")()).answer
        assert listing["total"] == 1 and listing["items"][0]["agent_type"] == "chat"
        assert (await AgentSessionStep(app_context=context, agent_runtime="Remy")()).answer["agent"]["session_id"]


@pytest.mark.asyncio
async def test_task_document_defaults_are_created_without_model_calls(tmp_path):
    async with running_system(tmp_path) as (manager, context, wrapper):
        await manager.create(
            {"agent_type": "time", "agent_name": "brief", "schedule": "0 8 * * *"},
        )
        status = await context.jobs["manage_proactive_runtime"](action="status", agent_name="brief")
        response = await context.jobs["load_file"](path=status.answer["task_path"])
        assert response.success and response.answer and response.metadata["mtime"]
        assert not wrapper.turns


@pytest.mark.parametrize("language", ["en", "zh"])
@pytest.mark.parametrize("owner", ["notes", "实验观察", "a" * 80])
@pytest.mark.asyncio
async def test_bound_skills_live_for_one_chat_session_or_background_use(tmp_path, language, owner, monkeypatch):
    """The same template can be loaded concurrently without changing logical session bindings."""
    async with running_system(tmp_path, language=language, runtimes=[runtime_config("notebook_follow_up", owner)]) as (
        manager,
        context,
        wrapper,
    ):
        chat = context.components["agent_runtime"]["Remy"]
        runtime = await manager.resolve(owner)
        first = chat.session_options()["skills"]
        second = runtime.session_options()["skills"]
        assert len(first) == 4 and len(second) == 2
        assert first[-2]["name"] == second[-1]["name"] == "manage-notebook"
        foreground = tmp_path / first[-2]["path"]
        background = tmp_path / second[-1]["path"]
        assert foreground.is_relative_to(chat.directory) and background.is_relative_to(runtime.directory)
        assert not foreground.exists() and not background.exists()
        writes = []
        write = chat.files.write

        def observe(path, content, **kwargs):
            if path.name == "SKILL.md":
                writes.append(path)
            return write(path, content, **kwargs)

        monkeypatch.setattr(chat.files, "write", observe)
        async with runtime.skills.use(daily_dir="daily", record_path="daily/example.md"):
            for _ in range(2):
                response = await AskAgentStep(app_context=context, agent_runtime="Remy")(
                    RuntimeContext(stream_queue=asyncio.Queue()),
                    query="Hello",
                )
                assert response.success
                assert foreground.read_bytes() == background.read_bytes()
            assert len(wrapper.created) == 1 and writes.count(foreground) == 1
        assert not background.exists() and foreground.is_file()
        await chat.ensure_session(new=True)
        assert len(wrapper.created) == 2 and writes.count(foreground) == 2
        assert not list(tmp_path.glob("**/.agents/skills"))
        assert not list(tmp_path.glob("**/.claude/skills"))
    assert all(not (tmp_path / spec["path"]).exists() for spec in first + second)


@pytest.mark.parametrize("language", ["en", "zh"])
@pytest.mark.parametrize(
    "preset,skill",
    [("notebook_follow_up", "proactive-record"), ("auto_dream_personal", "memory-dream")],
)
@pytest.mark.asyncio
async def test_memory_skills_render_the_current_resource_directory(tmp_path, language, preset, skill):
    async with running_system(tmp_path, language=language, runtimes=[runtime_config(preset)]) as (manager, context, _):
        runtime = await manager.resolve("monitor")
        if skill == "memory-dream":
            runtime.memory_target = MemoryTarget(scope="personal")
        for directory in ("resource", "captures/原始资料", ""):
            context.app_config.resource_dir = directory
            record = {"daily_dir": "daily", "record_path": "daily/example.md"} if skill == "proactive-record" else {}
            async with runtime.skills.use(**record):
                reference = next(value for value in runtime.skills.active_references if value.name == skill)
                text = (tmp_path / reference.path).read_text(encoding="utf-8")
                assert f"`{directory or 'resource'}`" in text and "{resource_dir}" not in text


@pytest.mark.parametrize("language", ["en", "zh"])
@pytest.mark.asyncio
async def test_memory_skill_renders_one_target_per_use(tmp_path, language):
    from reme.steps.index import SearchStep
    from .test_search_step import FakeSearchStore

    async with running_system(tmp_path, language=language, runtimes=[runtime_config("auto_project")]) as (
        manager,
        context,
        _,
    ):
        runtime = await manager.resolve("monitor")
        context.app_config.digest_dir = "knowledge/长期记忆"
        context.app_config.project_dir = "projects/项目"
        runtime.initial_config.max_local_search_calls = 17
        (unbound,) = runtime.skills.references()
        assert "{memory_subject}" not in unbound.description
        with pytest.raises(ValueError, match="bound memory target"):
            async with runtime.skills.use():
                pytest.fail("An unbound memory skill must not be published")
        assert runtime.skills.active_references is None
        assert not list(runtime.directory.rglob("SKILL.md"))

        previous = None
        for scope, name, label in (
            ("personal", None, "Personal"),
            ("procedure", None, "Procedural"),
            ("wiki", None, "Wiki"),
            ("project", "reme", "reme"),
            ("project", "知识库", "知识库"),
        ):
            target = MemoryTarget(scope=scope, project_name=name)
            runtime.memory_target = target
            # Even a reference captured before claiming a target must be refreshed at publication.
            runtime.skills.prepare(references=[unbound])
            try:
                (reference,) = runtime.session_options()["skills"]
                path = tmp_path / reference["path"]
                document = frontmatter.loads(path.read_text(encoding="utf-8"))
                heading = document.content.splitlines()[0]
                directory = target.directory(context.app_config)
                assert document["name"] == reference["name"] == "memory-dream"
                assert document["description"] == reference["description"]
                assert label in reference["description"] and label in heading
                assert f"`{directory}`" in document.content
                assert f"`{tmp_path.resolve().as_posix()}`" in document.content
                assert "17" in document.content
                assert not any(
                    key in document.content
                    for key in (
                        "{memory_",
                        "{workspace_dir}",
                        "{project_name}",
                        "{resource_dir}",
                        "{max_local_search_calls}",
                    )
                )
                # Native search instructions must name the same root as the actual scoped search Job.
                store = FakeSearchStore()
                response = await SearchStep(app_context=context, file_store=store, expand_links=False)(
                    RuntimeContext(query="related memory", _memory_target=target.model_dump()),
                )
                assert response.success and store.calls
                prefixes = {call[-1]["path_prefix"].rstrip("/") for call in store.calls}
                assert len(prefixes) == 1
                (search_directory,) = prefixes
                assert f"`{search_directory}`" in document.content
                if previous is not None:
                    description, old_heading, old_directory = previous
                    assert description != reference["description"]
                    assert old_heading not in document.content and f"`{old_directory}`" not in document.content
                previous = reference["description"], heading, directory
            finally:
                runtime.skills.close()
            assert not path.exists()


@pytest.mark.asyncio
async def test_skill_recovery_finishes_when_a_listed_render_disappears(tmp_path, monkeypatch):
    async with running_system(tmp_path) as (_, context, _wrapper):
        chat = context.components["agent_runtime"]["Remy"]
        skills = chat.skills
        skills.prepare()
        path = tmp_path / skills.active_references[0].path
        marker = path.with_name(".reme-generated")
        read = chat.files.read

        def read_after_removal(target):
            if target == path:
                target.unlink()
            return read(target)

        with monkeypatch.context() as patch:
            patch.setattr(chat.files, "read", read_after_removal)
            skills.recover()
        assert not path.exists() and not marker.exists()
        skills.close()
        skills.prepare()
        assert path.is_file() and marker.is_file()


@pytest.mark.asyncio
async def test_edited_generated_skill_survives_session_rotation_and_restart(tmp_path):
    async with running_system(tmp_path) as (_, context, _):
        chat = context.components["agent_runtime"]["Remy"]
        session_id = await chat.ensure_session()
        edited = tmp_path / chat.skills.active_references[0].path
        edited.write_text("User edits", encoding="utf-8")
        replacement = await chat.ensure_session(new=True)
        rendered = tmp_path / chat.skills.active_references[0].path
        assert replacement != session_id
        assert rendered != edited and rendered.is_file()
    assert not rendered.exists() and edited.read_text(encoding="utf-8") == "User edits"

    async with running_system(tmp_path) as (_, context, _):
        chat = context.components["agent_runtime"]["Remy"]
        assert await chat.ensure_session() == replacement
        assert rendered.is_file()
        assert edited.read_text(encoding="utf-8") == "User edits"


@pytest.mark.asyncio
async def test_failed_rotation_preserves_primary_session_and_its_skills(tmp_path, monkeypatch):
    async with running_system(tmp_path) as (_, context, wrapper):
        chat = context.components["agent_runtime"]["Remy"]
        session = await chat.ensure_session()
        original = chat.session_options()["skills"]
        chat.binding.skills = ["plan-next-wakeup"]

        async def fail(**options):
            (skill,) = options["skills"]
            assert skill["name"] == "plan-next-wakeup" and (tmp_path / skill["path"]).is_file()
            raise RuntimeError("Cannot create native session")

        with monkeypatch.context() as patch:
            patch.setattr(wrapper, "create_session", fail)
            with pytest.raises(RuntimeError, match="Cannot create native session"):
                await chat.ensure_session(new=True)
        assert await chat.ensure_session() == session
        assert chat.session_options()["skills"] == original
        assert all((tmp_path / spec["path"]).is_file() for spec in original)
        assert not list(chat.directory.rglob("plan-next-wakeup/SKILL.md"))
        assert await chat.ensure_session(new=True) != session
        assert [spec["name"] for spec in chat.session_options()["skills"]] == ["plan-next-wakeup"]
        assert all(not (tmp_path / spec["path"]).exists() for spec in original)


@pytest.mark.asyncio
async def test_application_orders_static_runtimes_and_manager_and_closes_dynamic_children(tmp_path, monkeypatch):
    """Exercise the real Application dependency graph without an SDK process or external service."""
    from reme.core.application import Application
    from reme.core.registry import create_application_registry
    from reme.plugin.manager import PluginRuntime
    from .proactive_helpers import FakeWrapper

    config = resolve_app_config(config="proactive", log_config=False)
    config.update(workspace_dir=str(tmp_path), enable_logo=False, log_to_file=False)
    config["service"] = {"backend": "cli"}
    config["components"] = {
        name: value for name, value in config["components"].items() if name in {"agent_runtime", "agent_manager"}
    }
    config["components"]["agent_wrapper"] = {"default": {"backend": "test_native"}}
    config["jobs"] = {
        name: value
        for name, value in config["jobs"].items()
        if name
        in {
            "run_chat_agent",
            "run_proactive_agent",
            "agent_manager_loop",
            "chat_notifications_loop",
            "process_chat_notifications",
            "manage_connector",
            "manage_proactive_runtime",
            "manage_notebook",
            "submit_chat_reply",
        }
    }
    registry = create_application_registry()
    registry.register(FakeWrapper, "test_native")
    monkeypatch.setattr(
        "reme.core.application.resolve_plugin_runtime",
        lambda _: PluginRuntime(config=config, registry=registry),
    )
    app = Application()
    async with app:
        runtimes = app.context.components["agent_runtime"]
        manager = app.context.components["agent_manager"]["default"]
        assert set(manager.runtimes) == set(runtimes) - {"Remy"}
        assert all(manager.runtimes[name] is runtimes[name] for name in manager.static_names)
        assert all(runtime.inbox.is_started and runtime.outbox.is_started for runtime in runtimes.values())
        await manager.create({"agent_type": "event", "agent_name": "extra"})
        dynamic = await manager.resolve("extra")
    assert not dynamic.is_started and all(not runtime.is_started for runtime in runtimes.values())


@pytest.mark.parametrize(
    "patch",
    [{"job_tools": ["manage_notebook"]}, {"skills": []}, {"agent_type": "time", "schedule": "0 8 * * *"}],
)
@pytest.mark.asyncio
async def test_discovery_rejects_changed_wiring_before_scheduling_or_accepting_inputs(tmp_path, patch):
    async with running_system(tmp_path, runtimes=[{"agent_type": "event", "agent_name": "monitor"}]) as (manager, _, _):
        runtime = await manager.resolve("monitor")
        value = json.loads(runtime.config_path.read_text())
        runtime.config_path.write_text(json.dumps({**value, **patch}))
        with pytest.raises(ValueError, match="wiring"):
            await manager.resolve("monitor")
        assert not await runtime.inbox.pending_ids()


@pytest.mark.asyncio
async def test_retired_static_runtime_rejects_already_resolved_query_calls(tmp_path):
    async with running_system(tmp_path) as (manager, context, wrapper):
        runtime = ProactiveAgentRuntime(
            agent_type="event",
            name="monitor",
            agent_wrapper=wrapper,
            notification_target=context.components["agent_runtime"]["Remy"],
            app_context=context,
        )
        async with runtime:
            manager.runtimes["monitor"] = runtime
            await runtime.ensure_session({})
            await manager.delete("monitor")
            assert runtime.is_started
            with pytest.raises(RuntimeError, match="retir"):
                async with runtime.query_session():
                    pytest.fail("A previously resolved static Runtime ran after deletion")
            assert len(wrapper.created) == 1


@pytest.mark.asyncio
async def test_runtime_initializes_without_jobs_and_restores_its_own_binding(tmp_path):
    """Task files and capabilities are component-owned before any inference runs."""
    async with running_system(tmp_path) as (manager, context, wrapper):
        context.app_config.jobs.clear()
        config = runtime_config("notebook_follow_up")
        config.update(task_description="Original task", recent_history_hours=12, max_local_search_calls=3)
        await manager.create(config)
        runtime = await manager.resolve("monitor")
        assert runtime.task_path.read_text() == "Original task"
        runtime.task_path.write_text("User edited {requirements}")
        await runtime.initialize_task()
        options = runtime.session_options()
        assert runtime.task_path.read_text() == "User edited {requirements}"
        assert options["job_tools"] == ["manage_notebook", "check_markdown"]
        assert options["injected_job_kwargs"]["_automatic_notebook"] is True
        assert runtime.initial_config.recent_history_hours == 12
        assert not wrapper.created and not wrapper.turns
        expected = options
    async with running_system(tmp_path) as (manager, _, wrapper):
        runtime = await manager.resolve("monitor")
        assert runtime.task_path.read_text() == "User edited {requirements}"
        restored = runtime.session_options()
        assert {key: value for key, value in restored.items() if key != "system_prompt"} == {
            key: value for key, value in expected.items() if key != "system_prompt"
        }
        assert runtime.initial_config.max_local_search_calls == 3
        assert not wrapper.created


@pytest.mark.asyncio
async def test_public_creation_selects_capabilities_under_trusted_tool_constraints(tmp_path):
    async with running_system(tmp_path) as (manager, context, _):
        tool = ManageProactiveRuntimeStep(app_context=context)
        response = await tool(
            action="create",
            agent_name="notes",
            agent_type="event",
            task_description="Track progress",
            skills=["proactive-record", "manage-notebook"],
            job_tools=["manage_notebook"],
        )
        assert response.success, response.answer
        runtime = await manager.resolve("notes")
        assert runtime.binding.job_tools == ["manage_notebook", "check_markdown"]
        assert runtime.session_options()["injected_job_kwargs"]["_automatic_notebook"] is True
        with pytest.raises(ValueError, match="disallowed"):
            await tool(action="create", agent_name="unsafe", agent_type="event", job_tools=["manage_connector"])
        assert not (manager.registry.directory / "unsafe").exists()
        with pytest.raises(ValueError):
            ManageProactiveRuntimeRequest(
                action="create",
                agent_name="unsafe",
                agent_type="event",
                injected_job_kwargs={"_automatic_notebook": False},
            )


@pytest.mark.parametrize(
    "values",
    [
        {"skills": ["../outside"]},
        {"skills": ["proactive-record", "proactive-record"]},
        {"job_tools": "manage_notebook"},
        {"skills": [False]},
        {"skills": ["MixedCase"]},
        {"skills": ["a" * 65]},
        {"skills": ["_invalid"]},
        {"run_job": "run_proactive_agent"},
    ],
)
def test_runtime_bindings_reject_paths_duplicates_and_invalid_types(values):
    from reme.schema.proactive_agent import ProactiveRuntimeConfig

    with pytest.raises(ValueError):
        ProactiveRuntimeConfig(agent_name="monitor", agent_type="event", **values)


@pytest.mark.parametrize("skill", ["proactive-record-project", "manage_notebook"])
@pytest.mark.asyncio
async def test_runtime_reads_agent_local_custom_skill_frontmatter(tmp_path, skill):
    async with running_system(tmp_path) as (manager, _, _):
        relative = f"reme_agents/monitor/skills/{skill}/SKILL.md"
        path = tmp_path / relative
        path.parent.mkdir(parents=True)
        path.write_text(f"---\nname: {skill}\ndescription: Read my notes\n---\nFollow notes.md.")
        await manager.create({"agent_name": "monitor", "agent_type": "event", "skills": [skill]})
        runtime = await manager.resolve("monitor")
        assert runtime.session_options()["skills"] == [
            {"name": skill, "description": "Read my notes", "path": relative},
        ]

        async with runtime.skills.use():
            assert path.is_file()
        assert path.read_text().endswith("Follow notes.md.")


@pytest.mark.asyncio
async def test_creation_preserves_requirements_when_definition_publication_is_interrupted(tmp_path, monkeypatch):
    """A durable definition must never outlive the user's initial requirements."""
    async with running_system(tmp_path) as (manager, _, _):
        save = manager.registry.save

        def interrupted(definition):
            save(definition)
            raise OSError("Lost result after publishing the definition")

        monkeypatch.setattr(manager.registry, "save", interrupted)
        with pytest.raises(OSError):
            await manager.create(
                {
                    "agent_name": "monitor",
                    "agent_type": "event",
                    "task_description": "Keep exact user requirements",
                },
            )
        assert (manager.registry.directory / "monitor/TASK.md").read_text() == "Keep exact user requirements"
        assert "monitor" not in manager.runtimes
    async with running_system(tmp_path) as (manager, _, _):
        runtime = await manager.resolve("monitor")
        assert runtime.task_path.read_text() == "Keep exact user requirements"


@pytest.mark.asyncio
async def test_task_write_failure_leaves_identity_available_for_retry(tmp_path, monkeypatch):
    async with running_system(tmp_path) as (manager, _, _):

        async def failed_write(*_args):
            raise OSError("Task write failed")

        with monkeypatch.context() as patch:
            patch.setattr(ProactiveAgentRuntime, "initialize_task", failed_write)
            with pytest.raises(OSError):
                await manager.create({"agent_name": "monitor", "agent_type": "event"})
        assert not (manager.registry.directory / "monitor/config.json").exists()
        assert "monitor" not in manager.runtimes
        await manager.create({"agent_name": "monitor", "agent_type": "event", "task_description": "Retry"})
        assert (await manager.resolve("monitor")).task_path.read_text() == "Retry"


@pytest.mark.asyncio
async def test_skill_validation_failure_does_not_publish_or_reserve_task(tmp_path):
    async with running_system(tmp_path) as (manager, _, _):

        with pytest.raises(FileNotFoundError, match="missing"):
            await manager.create({"agent_name": "monitor", "agent_type": "event", "skills": ["missing"]})
        assert not (manager.registry.directory / "monitor").exists()
        await manager.create({"agent_name": "monitor", "agent_type": "event"})
        assert (await manager.resolve("monitor")).is_started


@pytest.mark.asyncio
async def test_closed_manager_rejects_mutations_before_writing_files(tmp_path):
    async with running_system(tmp_path, runtimes=[{"agent_name": "monitor", "agent_type": "event"}]) as (manager, _, _):
        runtime = await manager.resolve("monitor")
        before = runtime.config_path.read_bytes()
        await manager.close()
        with pytest.raises(RuntimeError, match="closed"):
            await manager.create({"agent_name": "another", "agent_type": "event"})
        with pytest.raises(RuntimeError, match="closed"):
            await manager.update("monitor", {"enabled": False})
        assert runtime.config_path.read_bytes() == before
        assert not (manager.registry.directory / "another").exists()

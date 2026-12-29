"""Connector delivery, context recovery and reminders without model calls."""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from native_cases import invoke, restart, storage_components

from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.context.schema import FetchRequest, Page


async def test_reminder_inbox_loads_only_remy_and_storage(make_app):
    async with make_app("default", lazy_components=True) as app:
        result = await app.call("reminder_inbox", action="list")
        assert result.success
        assert set(app.graph.items) == {
            ("context_agent", "remy"),
            ("file_system", "default"),
            ("storage", "local"),
            ("local_workspace", "default"),
        }


async def test_default_context_agents(make_app):
    async with make_app("default", resource_dir="assets") as app:
        components = {
            kind: {key: await app.component(kind, key) for key in app.component_names(kind)}
            for kind in app.config.components
        }
        project = components["context_agent"]["auto_project"]
        assert project.is_started and project.projects == {}
        assert "inbox" not in components
        assert project.inbox.control is project.control
        assert project.inbox.root == project.root
        assert project.inbox.resource.relative == "assets"
        remy = components["context_agent"]["remy"]
        assert components["context_agent"]["auto_dream"].personal is remy
        assert remy.inbox.root == remy.root
        assert not hasattr(remy, "agent_wrapper")
        assert "context_remy" not in components["agent_wrapper"]

        agents = (await invoke(app, "manage_agent")).answer
        assert (await invoke(app, "manage_agent", action="list")).answer == agents
        assert {agent["agent_name"] for agent in agents} == {"auto_memory", "auto_project", "auto_dream"}
        for job, name in (("run_auto_project", "auto_project"), ("run_auto_dream", "auto_dream")):
            result = await invoke(app, job)
            assert result.success and result.answer == {"agent_name": name, "status": "skipped"}


@pytest.mark.parametrize("allowed", [[], ["auto_memory"]])
async def test_manage_agent_respects_explicit_step_scope(make_app, allowed):
    step = {"backend": "manage_agent_step", "agent_names": allowed}
    project = {"backend": "manage_project_step", "agent_names": allowed}
    jobs = {"manage_agent": {"steps": [step]}, "manage_project": {"steps": [project]}}
    async with make_app("default", jobs=jobs) as app:
        result = await invoke(app, "manage_agent", action="list")
        assert result.success and [row["agent_name"] for row in result.answer] == allowed
        for action in ("list", "get_task", "disable"):
            response = await invoke(app, "manage_agent", action=action, agent_name="auto_dream")
            assert not response.success
        assert not (await invoke(app, "manage_project", action="list")).success
        denied = await invoke(app, "manage_project", action="bind", project_name="mailer", paths=["/work/mail"])
        assert not denied.success
        assert (await app.component("context_agent", "auto_dream")).control.enabled


async def test_manage_agent_requires_full_workspace_and_a_background_agent(make_app):
    async with make_app("default") as app:
        for action in ("list", "disable"):
            result = await invoke(
                app, "manage_agent", action=action, agent_name="auto_memory", _allowed_paths=["remefs://project"]
            )
            assert not result.success and "full workspace" in result.metadata["error"]["message"]
        task = await invoke(app, "manage_agent", action="get_task", agent_name="auto_project")
        assert task.metadata["error"]["code"] == "invalid_request"
        assert "manage_project" in task.metadata["error"]["message"]
        # Remy accepts reminders, but has no background task to manage.
        assert not (await invoke(app, "manage_agent", action="list", agent_name="remy")).success
        assert not (await invoke(app, "manage_agent", action="disable")).success
        assert (await app.component("context_agent", "auto_memory")).control.enabled


@pytest.mark.parametrize("options, directory", [({}, "global"), ({"global_dir": "shared"}, "shared")])
@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
async def test_global_summary_uses_configured_directory(make_app, tmp_path, options, directory, newline):
    note = tmp_path / "workspace" / directory / "SUMMARY.md"
    note.parent.mkdir(parents=True)
    summary = f"Use Chinese.{newline}{newline}Keep the API terms in English."
    note.write_bytes(f"  {summary}{newline}".encode())
    async with make_app("default", **options) as app:
        agent = await app.component("context_agent", "auto_dream")
        assert str(agent.memory_dir([])) == f"remefs://{directory}"
        result = await invoke(app, "list_context", type="global")
        assert result.success, result.answer
        assert result.answer["global"]["items"] == [{"path": f"remefs://{directory}", "summary": summary}]
        assert not (
            await invoke(
                app, "update_frontmatter", path=f"remefs://{directory}/SUMMARY.md", key="description", value="ignored"
            )
        ).success


@pytest.mark.parametrize("preset", [None, "default"], ids=["file-system", "default"])
async def test_four_summary_roots_and_isolated_filters(make_app, storage, preset):
    components = storage_components(storage)
    notes = {
        "global": "Shared guideline",
        "project/mailer": "Mailer guideline",
        "project/admin": "Admin guideline",
        "plugin/weather": "Forecast",
        "session/codex/s1": "First",
        "session/claude_code/s1": "Second",
        "session/codex/s2": "   ",
        "session/codex/s3": "---\ndescription: invalid\n---\nnot plain",
        "plugin/weather/extra": "Too deep",
        "session/only": "Too shallow",
    }
    async with make_app(preset, components=components) as app:
        for folder, content in notes.items():
            command = f"mkdir -p remefs://{folder} && echo '{content}' > remefs://{folder}/SUMMARY.md"
            saved = await invoke(app, "shell", cmd=command)
            assert saved.success, saved.answer
        for folder in ("global", "project/mailer", "plugin/weather", "session/codex/s1"):
            edit = await invoke(app, "update_frontmatter", path=f"remefs://{folder}/SUMMARY.md", key="test", value=1)
            assert not edit.success
            assert edit.metadata["error"]["code"] == "invalid_request"
            assert "SUMMARY.md" in edit.metadata["error"]["message"]
        # A Markdown file with this name at a different depth remains an ordinary note.
        assert (
            await invoke(
                app, "update_frontmatter", path="remefs://plugin/weather/extra/SUMMARY.md", key="note", value=1
            )
        ).success
        assert (await invoke(app, "shell", cmd="echo guideline > remefs://project/mailer/detail.md")).success
        assert (await invoke(app, "reconcile_indexes")).success
        page = (await invoke(app, "list_context")).answer
        assert {k: v["total"] for k, v in page.items()} == {"global": 1, "session": 2, "project": 2, "plugin": 1}
        assert page["plugin"]["items"] == [
            {"agent_name": "weather", "path": "remefs://plugin/weather", "summary": "Forecast"}
        ]
        assert (await invoke(app, "list_context", type="plugin", agent_name="other")).answer["plugin"]["total"] == 0
        by_project = await invoke(app, "list_context", type="project", project_name="mailer")
        assert by_project.answer["project"]["items"] == [
            {"project_name": "mailer", "path": "remefs://project/mailer", "summary": "Mailer guideline"}
        ]
        # An embedded caller can edit its page without changing the index or another response.
        by_project.answer["project"]["items"][0]["summary"] = "edited by caller"
        fresh = await invoke(app, "list_context", type="project", project_name="mailer")
        assert fresh.answer["project"]["items"][0]["summary"] == "Mailer guideline"
        for args in [
            {"project_name": "mailer"},
            {"type": "session", "project_name": "mailer"},
            {"agent_name": "weather"},
            {"type": "global", "agent_name": "weather"},
            {"type": "plugin", "harness": "codex"},
        ]:
            assert not (await invoke(app, "list_context", **args)).success
        allowed = ["remefs://project/mailer", "remefs://global"]
        results = (await invoke(app, "list_context", _allowed_paths=allowed)).answer
        assert {k: v["total"] for k, v in results.items()} == {
            "global": 1,
            "session": 0,
            "project": 1,
            "plugin": 0,
        }
        hits = await invoke(app, "search", query="guideline", _allowed_paths=allowed)
        expected = {
            "remefs://global/SUMMARY.md",
            "remefs://project/mailer/SUMMARY.md",
            "remefs://project/mailer/detail.md",
        }
        assert {hit["path"] for hit in hits.metadata["results"]} == expected
        index = await app.component("context_index")
        assert len(index.sources) == 8
        await index.rebuild()
        assert (await invoke(app, "list_context")).answer == page
    async with make_app(preset, components=components) as app:
        assert (await invoke(app, "list_context")).answer == page


async def test_project_routing_is_independent_of_session_visibility(make_app, tmp_path):
    root = tmp_path / "workspace/resource/codex"
    (root / "unwritten").mkdir(parents=True)
    (root / "unwritten/meta.json").write_text('{"change_token":"v"}')
    async with make_app("default") as app:
        for name, path in (("mailer", "/work/mailer"), ("admin", "/work/mailer/admin")):
            bound = await invoke(app, "manage_project", action="bind", project_name=name, paths=[path])
            assert bound.success, bound.answer
        agent = await app.component("context_agent", "auto_project")
        folder = agent.memory_dir({"working_directory": "/work/mailer/admin/src"})
        assert str(folder) == "remefs://project/admin"
        assert agent.match_project("/work/mailer-archive") is None
        assert (await invoke(app, "list_context", type="session")).answer["session"]["total"] == 0
        result = await invoke(
            app, "manage_project", action="unbind", project_name="admin", paths=["/work/mailer/admin"]
        )
        assert result.success and agent.match_project("/work/mailer/admin/src") == "mailer"


async def test_agent_project_bindings_and_tasks(make_app, tmp_path):
    root = tmp_path / "workspace/agents/auto_project"
    settings = root / "agent.json"
    override = root / "mailer/TASK.md"

    async def project(action, name="mailer", **args):
        return await invoke(app, "manage_project", action=action, project_name=name, **args)

    async with make_app("default") as app:
        assert not settings.exists()
        assert (await project("bind", paths=["/work/mail", "/other", "/third"])).success
        assert not (await project("unbind", paths=["/other", "/missing"])).success
        removed = await project("unbind", paths=["/other", "/third"])
        assert removed.success and removed.answer["paths"] == ["/work/mail"]
        assert (await project("bind", paths=["/work/mail/"])).answer["paths"] == ["/work/mail"]
        assert (await project("bind", "admin", paths=[r"C:\Admin"])).success
        assert not (await project("bind", paths=["/new", r"c:\admin"])).success
        assert not (await project("replace", paths=["/new", "relative"])).success
        assert not (await project("bind", "../escape", paths=["/new"])).success
        assert not (await project("bind", "Agent.json", paths=["/new"])).success
        assert json.loads(settings.read_text()) == {
            "enabled": True,
            "projects": {"mailer": ["/work/mail"], "admin": [r"C:\Admin"]},
        }
        allowed = ["remefs://project/mailer"]
        scoped = await invoke(app, "manage_project", action="list", _allowed_paths=allowed)
        assert scoped.answer == [{"project_name": "mailer", "path": "/work/mail"}]
        assert not (await project("bind", paths=["/new"], _allowed_paths=allowed)).success
        assert not (await project("get_task", _allowed_paths=allowed)).success
        assert not (await invoke(app, "manage_agent", action="get_task", agent_name="auto_project")).success
        default = (await project("get_task")).answer
        assert default["source"] == "default" and default["task"] and not override.exists()
        assert (await project("update_task", task="Track deliveries.")).success
        assert override.read_text() == "Track deliveries." and not (root / "TASK.md").exists()
        assert (await project("get_task", "admin")).answer["source"] == "default"

    async with make_app("default") as app:
        assert (await project("get_task")).answer["task"] == "Track deliveries."
        assert (await project("unbind", paths=["/work/mail"])).success
        assert override.exists() and not (await project("get_task")).success
        assert (await project("bind", paths=["/new"])).success
        assert (await project("reset_task")).answer == default and not override.exists()
        assert (await project("unbind", paths=["/new"])).success
        assert (await project("unbind", "admin", paths=[r"C:\Admin"])).success
        assert json.loads(settings.read_text()) == {"enabled": True, "projects": {}}


async def test_agent_settings_are_separate_from_tasks_and_inbox(make_app, tmp_path):
    root = tmp_path / "workspace/agents/auto_memory"
    async with make_app("default") as app:
        result = await invoke(app, "manage_agent", action="update_task", agent_name="auto_memory", task="Summarize.")
        assert result.success and (root / "TASK.md").read_text() == "Summarize."
        assert not (root / "agent.json").exists()
        assert (await invoke(app, "manage_agent", action="disable", agent_name="auto_memory")).success
        assert json.loads((root / "agent.json").read_text()) == {"enabled": False}
        assert {p.name for p in root.iterdir()} == {"agent.json", "TASK.md"}


@pytest.mark.parametrize("sqlite", [False, True])
async def test_project_switch_and_bindings_share_settings(make_app, tmp_path, sqlite):
    components = {}
    if sqlite:
        components = {"storage": {"db": {"backend": "sqlite"}}, "file_system": {"default": {"storage": "db"}}}

    async with make_app("default", components=components) as app:
        switch, bind = await asyncio.gather(
            invoke(app, "manage_agent", action="disable", agent_name="auto_project"),
            invoke(app, "manage_project", action="bind", project_name="mailer", paths=["/work/mail"]),
        )
        assert switch.success and bind.success
        if not sqlite:
            root = tmp_path / "workspace/agents/auto_project"
            assert {p.name for p in root.iterdir()} == {"agent.json"}
            assert json.loads((root / "agent.json").read_text()) == {
                "enabled": False,
                "projects": {"mailer": ["/work/mail"]},
            }

    async with make_app("default", components=components) as app:
        agent = await app.component("context_agent", "auto_project")
        assert not agent.control.enabled and agent.match_project("/work/mail/src") == "mailer"
        assert (await invoke(app, "manage_agent", action="enable", agent_name="auto_project")).success

    async with make_app("default", components=components) as app:
        agent = await app.component("context_agent", "auto_project")
        assert agent.control.enabled and agent.projects == {"mailer": ["/work/mail"]}


async def test_project_switch_validates_and_publishes_external_bindings(make_app, tmp_path):
    settings = tmp_path / "workspace/agents/auto_project/agent.json"
    async with make_app("default") as app:
        agent = await app.component("context_agent", "auto_project")
        settings.parent.mkdir(parents=True, exist_ok=True)
        settings.write_text(json.dumps({"projects": {"demo": ["/work/x", "/work/./x"]}}))
        assert (await invoke(app, "manage_agent", action="disable", agent_name="auto_project")).success
        assert agent.projects == {"demo": ["/work/x"]}
        assert agent.match_project("/work/x/src") == "demo"
    async with make_app("default") as app:
        agent = await app.component("context_agent", "auto_project")
        assert not agent.control.enabled and agent.match_project("/work/x") == "demo"
        invalid = json.dumps({"projects": {"demo": ["relative"]}})
        settings.write_text(invalid)
        assert not (await invoke(app, "manage_agent", action="enable", agent_name="auto_project")).success
        assert settings.read_text() == invalid
        assert not agent.control.enabled and agent.match_project("/work/x") == "demo"


async def test_project_settings_publish_after_successful_write(make_app, tmp_path, monkeypatch):
    settings = tmp_path / "workspace/agents/auto_project/agent.json"
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"enabled": True, "projects": {"mailer": ["/a", "/b"]}}))
    async with make_app("default") as app:
        agent = await app.component("context_agent", "auto_project")
        result = await invoke(app, "manage_project", action="replace", project_name="mailer", paths=["/b", "/a"])
        assert result.success and result.answer["paths"] == ["/b", "/a"]

        with monkeypatch.context() as patch:
            patch.setattr(agent.file_system, "read_only", True)
            assert not (await invoke(app, "manage_agent", action="disable", agent_name="auto_project")).success
            assert not (await invoke(app, "manage_project", action="bind", project_name="mailer", paths=["/c"])).success
        assert agent.control.enabled and agent.projects == {"mailer": ["/b", "/a"]}
        assert json.loads(settings.read_text()) == {"enabled": True, "projects": agent.projects}


async def test_summary_read_budget_requires_smaller_pages(make_app, tmp_path):
    root = tmp_path / "workspace/project"
    for name in ("one", "two"):
        (root / name).mkdir(parents=True)
        (root / name / "SUMMARY.md").write_text("x" * 9000)
    config = {"file_system": {"default": {"limits": {"max_total_read_bytes": 16000}}}}
    async with make_app("default", components=config) as app:
        large = await invoke(app, "list_context", type="project")
        assert not large.success and "Reduce limit" in large.metadata["error"]["message"]
        page = await invoke(app, "list_context", type="project", limit=1)
        assert page.success and page.answer["project"]["items"][0]["summary"] == "x" * 9000


async def test_session_summaries_survive_source_cleanup_and_page_by_mtime(make_app, tmp_path):
    import os

    root = tmp_path / "workspace/session"
    for i, name in enumerate(("codex/a", "codex/b", "claude_code/a"), 1):
        folder = root / name
        folder.mkdir(parents=True)
        note = folder / "SUMMARY.md"
        note.write_text(f"Status {i}\n")
        os.utime(note, (100 + i, 100 + i))
    async with make_app("default") as app:

        async def sessions(**kwargs):
            result = await invoke(app, "list_context", **kwargs)
            assert result.success, result.answer
            return result.answer["session"]

        page = await sessions(type="session", limit=1, page=2)
        assert page["total"] == 3 and page["range"] == [2, 2]
        assert page["items"] == [
            {"harness": "codex", "session_id": "b", "path": "remefs://session/codex/b", "summary": "Status 2"}
        ]
        assert (await sessions(session_id="a"))["total"] == 2
        assert (await sessions(harness="codex", session_id="a"))["total"] == 1
        grouped = await sessions(group_by="harness", _allowed_paths=["remefs://session/codex"])
        assert grouped["items"] == [{"harness": "codex", "session_count": 2}]
        (root / "codex/b/SUMMARY.md").unlink()
        (root / "codex/a/SUMMARY.md").write_text("  ")
        assert (await sessions(harness="codex"))["total"] == 0


async def test_connector_does_not_replay_a_session_after_restart(make_app, tmp_path):
    source = tmp_path / "codex/2026/01/02/rollout-abc.jsonl"
    source.parent.mkdir(parents=True)
    events = [
        {"type": "session_meta", "payload": {"id": "abc"}},
        {"type": "event_msg", "payload": {"type": "user_message", "turn_id": "a", "message": "question"}},
        {"type": "event_msg", "payload": {"type": "task_complete", "turn_id": "a", "last_agent_message": "answer"}},
    ]
    source.write_text("".join(json.dumps(event) + "\n" for event in events))
    log = tmp_path / "workspace/resource/codex/abc/messages.jsonl"
    async with make_app("default") as app:
        assert (await invoke(app, "watch_codex")).success
        assert not log.exists()

    with source.open("a") as stream:
        for event in events[1:]:
            event["payload"]["turn_id"] = "b"
            stream.write(json.dumps(event) + "\n")
    async with make_app("default") as app:
        assert (await invoke(app, "watch_codex")).success
        original = log.read_bytes()
        assert [json.loads(row)["turn_id"] for row in original.splitlines()] == ["b", "b"]
        for name in ("auto_dream", "auto_project"):
            assert await (await app.component("context_agent", name)).inbox.has_pending()
    async with make_app("default") as app:
        assert (await invoke(app, "watch_codex")).success
        assert log.read_bytes() == original


async def test_unacknowledged_messages_survive_restart(make_app, tmp_path, review_plugin):
    agent = {"backend": "review", "job_tools": ["read_inbox"], "inbox": {"min_items": 1}}
    config = {"context_agent": {"news": agent}}
    page = Page(items=[{"headline": "news"}], next_cursor={"id": 42})
    feed = SimpleNamespace(name="feed", fetch=AsyncMock(return_value=page))
    async with make_app("default", components=config, plugins=["test-review"]) as app:
        box = (await app.component("context_agent", "news")).inbox
        assert await box.collect(feed) == 1
        feed.fetch.assert_awaited_once_with(FetchRequest(None, 20))
        refs = (await box.snapshot(lambda item: "news"))["news"]
        assert not (tmp_path / "workspace/agents/news/inbox").exists()

    async with restart(app) as app:
        box = (await app.component("context_agent", "news")).inbox
        feed.fetch.return_value = Page(items=page.items, next_cursor={"id": 43})
        assert await box.collect(feed) == 1
        feed.fetch.assert_awaited_with(FetchRequest(page.next_cursor, 20))
        assert await box.read(refs) == page.items
        await box.ack(refs)
        with pytest.raises(ValueError, match="already been released"):
            await box.read(refs)

    async with restart(app) as app:
        box = (await app.component("context_agent", "news")).inbox
        pending = (await box.snapshot(lambda item: "news"))["news"]
        assert pending != refs and await box.read(pending) == page.items
        await box.ack(pending)
        assert await box.state() == {"cursors": {"feed": {"id": 43}}, "ready": []}
        feed.fetch.return_value = None
        assert await box.collect(feed) == 0
        feed.fetch.assert_awaited_with(FetchRequest({"id": 43}, 20))


async def test_external_session_edits_invalidate_citations_and_pending_inbox(make_app, tmp_path):
    source = tmp_path / "codex/2026/01/02/rollout-abc.jsonl"
    source.parent.mkdir(parents=True)
    events = [
        {"type": "session_meta", "payload": {"id": "abc"}},
        {"type": "event_msg", "payload": {"type": "user_message", "turn_id": "a", "message": "original"}},
        {"type": "event_msg", "payload": {"type": "task_complete", "turn_id": "a", "last_agent_message": "done"}},
    ]
    source.write_text("".join(json.dumps(event) + "\n" for event in events))
    connector = {"local_codex": {"start_at": "beginning"}}
    async with make_app("default", components={"connector": connector}) as app:
        assert (await invoke(app, "watch_codex")).success
        agent = await app.component("context_agent", "auto_memory")
        inbox = agent.inbox
        (refs,) = (await agent.snapshot()).values()
        item = (await inbox.read(refs))[0]
        path = item["resource_path"]
        citation = item["reme_shell"]
        assert (await invoke(app, "shell", **citation)).success
        assert not (await invoke(app, "shell", **citation, _allowed_paths=["remefs://project"])).success
        assert (await invoke(app, "shell", cmd=f"sed -i 's/original/revised/' {path}")).success
        assert "revised" in (await invoke(app, "python", code=f"print(reme.cat('{path}'))")).answer
        expired = await invoke(app, "shell", **citation)
        assert expired.success and "revised" in expired.answer
        with pytest.raises(ValueError, match="Session changed or expired"):
            await inbox.read(refs)


async def test_reminder_deduplication_and_ownership(make_app):
    async with make_app("default") as app:
        box = (await app.component("context_agent", "remy")).inbox
        add = {"priority": "P1", "content": "Release failed"}
        notice = await box.manage("add", source="news", **add)
        assert await box.manage("add", source="news", **add) == notice
        assert set(notice) == {
            "notice_id",
            "source",
            "status",
            "priority",
            "content",
            "received_at",
            "agent_read_at",
            "delivered_at",
            "user_read_at",
        }
        with pytest.raises(PermissionError):
            await box.manage("cancel", source="other", notice_id=notice["notice_id"])
        assert (await invoke(app, "reminder_inbox")).answer == [notice]
        assert not (await invoke(app, "reminder_inbox", include_read_hours=24)).success
        assert not (await invoke(app, "reminder_outbox", action="add", **add)).success
        assert not (await invoke(app, "reminder_inbox", action="cancel", notice_id=notice["notice_id"])).success
        assert not (await invoke(app, "reminder_inbox", _allowed_paths=["remefs://global"])).success


@pytest.mark.parametrize("sqlite", [False, True])
async def test_reminder_window_uses_handling_time_and_preserves_pending(make_app, monkeypatch, sqlite):
    components = {}
    if sqlite:
        components = {"storage": {"db": {"backend": "sqlite"}}, "file_system": {"default": {"storage": "db"}}}
    async with make_app("default", components=components) as app:
        box = (await app.component("context_agent", "remy")).inbox
        now = datetime.now(UTC) - timedelta(days=3)
        monkeypatch.setattr(box, "_now", lambda: now)
        args = {"source": "news", "priority": "P1", "content": "Retry release 42?"}
        first, retry = await asyncio.gather(*(box.manage("add", batch=["page-1"], **args) for _ in range(2)))
        assert first == retry
        pending = await box.manage("add", source="news", priority="P0", content="Still down")
        other = await box.manage("add", **{**args, "source": "other"})
        now += timedelta(days=2)
        assert await box.manage("add", **{**args, "priority": "P0"}) == first
        read = await box.manage("mark_read", notice_id=first["notice_id"])
        await box.manage("mark_read", notice_id=other["notice_id"])
        now += timedelta(hours=24)
        assert await box.manage(source="news", include_read_hours=1) == [pending]
        assert await box.manage(source="news", include_read_hours=24) == [pending, read]
        assert await box.manage("add", batch=["page-2"], **args) == read
        now += timedelta(seconds=1)
        assert await box.manage(source="news", include_read_hours=24) == [pending]
        assert await box.manage("add", batch=["page-1"], **args) == read
        new = await box.manage("add", batch=["page-2"], **args)
        assert new["notice_id"] != read["notice_id"]
        assert await box.manage(source="news") == [pending, new]


async def test_recent_reminders_recover_from_missing_or_invalid_index(make_app, tmp_path):
    async with make_app("default") as app:
        box = (await app.component("context_agent", "remy")).inbox
        index = tmp_path / "workspace/agents/remy/recent.json"
        notice = await box.manage("add", source="news", priority="P1", content="Mail failed")
        read = await box.manage("mark_read", notice_id=notice["notice_id"])
        version = json.loads(index.read_text())["change_token"]
        index.unlink()
        assert await box.manage(source="news", include_read_hours=24) == [read]
        assert not index.exists()
        for cache in ({"change_token": "old", "reads": {}}, {"change_token": version, "reads": {"bad": []}}):
            index.write_text(json.dumps(cache))
            assert await box.manage(source="news", include_read_hours=24) == [read]
            assert json.loads(index.read_text()) == cache
        second = await box.manage("add", source="news", priority="P1", content="Mail recovered")
        await box.manage("mark_read", notice_id=second["notice_id"])
        assert set(json.loads(index.read_text())["reads"]) == {notice["notice_id"], second["notice_id"]}


@pytest.mark.parametrize("sqlite", [False, True])
async def test_reminder_lookup_avoids_listing_and_respects_ownership(make_app, monkeypatch, sqlite):
    components = {}
    if sqlite:
        components = {"storage": {"db": {"backend": "sqlite"}}, "file_system": {"default": {"storage": "db"}}}
    async with make_app("default", components=components) as app:
        box = (await app.component("context_agent", "remy")).inbox
        message = {"priority": "P1", "content": "Release failed"}
        notice = await box.manage("add", source="news", **message)
        other = await box.manage("add", source="other", **message)
        key = notice["notice_id"]
        read = await invoke(app, "reminder_inbox", action="mark_read", notice_id=key)
        assert read.success and read.answer["agent_read_at"] and read.answer["status"] == "read"
        assert (await invoke(app, "reminder_inbox")).answer == [other]
        assert (await invoke(app, "reminder_inbox", status="read")).answer == [read.answer]
        assert (await invoke(app, "reminder_inbox", status="all")).answer == [read.answer, other]
        assert await box.manage(source="news") == []
        assert await box.manage(source="news", status="all") == [read.answer]
        assert (await invoke(app, "reminder_inbox", action="mark_read", notice_id=key)).answer == read.answer
        retry = await box.manage("add", source="news", **message)
        assert retry == read.answer
        with pytest.raises(PermissionError):
            await box.manage("cancel", source="news", notice_id=key)

        def no_scan(*args, **kwargs):
            pytest.fail("Exact reminder lookup scanned the directory")

        monkeypatch.setattr(box.file_system.storage, "iterdir", no_scan)
        assert (await invoke(app, "reminder_inbox", notice_id=key)).answer == [read.answer]
        assert (await invoke(app, "reminder_inbox", notice_id=key, status="pending")).answer == []
        assert await box.manage(source="news", notice_id=key) == [read.answer]
        assert await box.manage(source="news", notice_id=key, status="all") == [read.answer]
        assert await box.manage(source="other", notice_id=other["notice_id"]) == [other]
        assert await box.manage(source="other", notice_id=key) == []
        assert await box.manage(source="other", notice_id="n_" + "0" * 64) == []
        assert not (await invoke(app, "reminder_inbox", notice_id="../bad")).success
        cancelled = await box.manage("cancel", source="other", notice_id=other["notice_id"])
        assert (await invoke(app, "reminder_inbox", notice_id=other["notice_id"])).answer == [cancelled]
        assert not (await invoke(app, "reminder_inbox", action="mark_read", notice_id=other["notice_id"])).success


@pytest.mark.parametrize("sqlite", [False, True])
async def test_pending_poll_skips_archive_after_restart(make_app, monkeypatch, sqlite):
    components = {"file_system": {"default": {"limits": {"max_entries": 3, "max_total_read_bytes": 8192}}}}
    if sqlite:
        components["storage"] = {"db": {"backend": "sqlite"}}
        components["file_system"]["default"]["storage"] = "db"
    async with make_app("default", components=components) as app:
        box = (await app.component("context_agent", "remy")).inbox
        message = {"priority": "P1", "content": "x" * 2048}
        for i in range(5):
            old = await box.manage("add", source="news", priority="P1", content=message["content"] + str(i))
            await box.manage("mark_read", notice_id=old["notice_id"])
        pending = await box.manage("add", source="news", priority="P1", content="New alert")

    async with make_app("default", components=components) as app:
        box = (await app.component("context_agent", "remy")).inbox
        storage = box.file_system.storage
        read_bytes = storage.read_bytes
        reads = []

        def track(path):
            if path.parts[:2] == box.root.parts:
                reads.append(path.parts)
            return read_bytes(path)

        monkeypatch.setattr(storage, "read_bytes", track)
        assert (await invoke(app, "reminder_inbox")).answer == [pending]
        assert await box.manage(source="news") == [pending]
        assert reads == [box.state_path.parts] * 2
        assert (await box.manage(notice_id=old["notice_id"]))[0]["status"] == "read"
        # A directory scan or full history read would exceed the configured limits.
        assert len(await box.manage(source="news", include_read_hours=24)) == 6


@pytest.mark.parametrize("interrupt", ["before_archive", "after_archive"])
async def test_recover_interrupted_reminder_archive(make_app, tmp_path, monkeypatch, interrupt):
    root = tmp_path / "workspace/agents/remy"
    async with make_app("default") as app:
        box = (await app.component("context_agent", "remy")).inbox
        message = {"priority": "P1", "content": "Release failed"}
        old = await box.manage("add", source="news", **message)
        pending = await box.manage("add", source="news", priority="P1", content="New alert")
        storage = box.file_system.storage
        write_bytes = storage.write_bytes

        async def fail(path, data, **kwargs):
            if path.parts[:-1] != box.records_dir.parts:
                return await write_bytes(path, data, **kwargs)
            if interrupt == "after_archive":
                await write_bytes(path, data, **kwargs)
            raise OSError("interrupted")

        with monkeypatch.context() as patch:
            patch.setattr(storage, "write_bytes", fail)
            with pytest.raises(OSError, match="interrupted"):
                await box.manage("mark_read", notice_id=old["notice_id"])
            assert await box.manage() == [pending]

    async with make_app("default") as app:
        box = (await app.component("context_agent", "remy")).inbox
        assert await box.manage() == [pending]
        read = await box.manage("mark_read", notice_id=old["notice_id"])
        assert read["status"] == "read"
        assert await box.manage("add", source="news", **message) == read
        assert json.loads((root / "inbox.json").read_text()) == {pending["notice_id"]: pending}
        assert [json.loads(p.read_text()) for p in (root / "archive").glob("*.jsonl")] == [read]


@pytest.mark.parametrize("sqlite", [False, True])
async def test_failed_archive_does_not_block_other_reminders(make_app, monkeypatch, sqlite):
    components = {}
    if sqlite:
        components = {"storage": {"db": {"backend": "sqlite"}}, "file_system": {"default": {"storage": "db"}}}
    async with make_app("default", components=components) as app:
        box = (await app.component("context_agent", "remy")).inbox
        message = {"priority": "P1", "content": "Release failed"}
        old = await box.manage("add", source="news", **message)
        other = await box.manage("add", source="other", **message)
        storage = box.file_system.storage
        write = storage.write_bytes
        attempts = []

        async def fail_archive(path, data, **kwargs):
            if path.parts[:-1] == box.records_dir.parts:
                attempts.append(path)
                raise OSError("archive unavailable")
            return await write(path, data, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(storage, "write_bytes", fail_archive)
            with pytest.raises(OSError, match="archive unavailable"):
                await box.manage("mark_read", notice_id=old["notice_id"])
            assert await box.manage() == [other]
            assert await box.manage(notice_id=other["notice_id"]) == [other]
            assert await box.manage(source="other", include_read_hours=24) == [other]
            [read] = await box.manage(status="read")
            assert await box.manage(notice_id=old["notice_id"]) == [read]
            assert await box.manage(status="all") == [read, other]
            with pytest.raises(PermissionError):
                await box.manage("cancel", source="other", notice_id=old["notice_id"])
            added = await box.manage("add", source="other", priority="P1", content="New alert")
            assert (await box.record_receipt(other["notice_id"], "delivered"))["delivered_at"]
            assert len(attempts) == 1

        delivered = await box.record_receipt(old["notice_id"], "delivered")
        assert delivered["agent_read_at"] == read["agent_read_at"] and delivered["delivered_at"]
        assert await box.record_receipt(old["notice_id"], "delivered") == delivered
        assert await box.manage(source="news", include_read_hours=24) == [delivered]
        assert await box.manage(source="other", notice_id=added["notice_id"]) == [added]


@pytest.mark.parametrize("sqlite", [False, True])
async def test_reminder_archive_pages_with_small_read_budget(make_app, sqlite):
    components = {"file_system": {"default": {"limits": {"max_total_read_bytes": 1024}}}}
    if sqlite:
        components["storage"] = {"db": {"backend": "sqlite"}}
        components["file_system"]["default"]["storage"] = "db"
    message = {"priority": "P1", "content": "x" * 232}
    async with make_app("default", components=components) as app:
        box = (await app.component("context_agent", "remy")).inbox
        # These IDs share a prefix. The inbox and each page fit individually.
        for key in ("27", "37"):
            notice = await box.manage("add", source="news", priority="P1", content=message["content"] + key)
            read = await box.manage("mark_read", notice_id=notice["notice_id"])
            assert await box.manage("mark_read", notice_id=notice["notice_id"]) == read
        assert await box.manage() == []
        assert (await box.manage(source="news", notice_id=read["notice_id"]))[0]["status"] == "read"
        with pytest.raises(FileSystemError, match="limit"):
            await box.manage(status="all")

    async with make_app("default", components=components) as app:
        box = (await app.component("context_agent", "remy")).inbox
        added = await box.manage("add", source="news", priority="P1", content="New alert")
        assert await box.manage(source="news", notice_id=read["notice_id"]) == [read]
        assert await box.manage("add", source="news", priority="P1", content=message["content"] + "37") == read
        assert await box.manage() == [added]


@pytest.mark.parametrize("limit", ["max_file_bytes", "max_total_read_bytes", "max_total_write_bytes"])
async def test_full_inbox_reserves_room_for_receipts(make_app, limit):
    components = {"file_system": {"default": {"limits": {limit: 1024}}}}
    async with make_app("default", components=components) as app:
        box = (await app.component("context_agent", "remy")).inbox
        message = {"priority": "P1", "content": "x" * 580}
        with pytest.raises(FileSystemError, match="inbox capacity"):
            await box.manage("add", source="news", priority="P1", content="x" * 650)
        assert await box.manage() == []
        notice = await box.manage("add", source="news", **message)
        key = notice["notice_id"]
        await box.record_receipt(key, "delivered")
        await box.record_receipt(key, "user_read")
        assert (await box.manage("mark_read", notice_id=key))["status"] == "read"
        assert await box.manage() == []


async def test_reminders_sharing_an_archive_page_keep_independent_state(make_app, tmp_path):
    async with make_app("default") as app:
        box = (await app.component("context_agent", "remy")).inbox
        # Both content hashes start with 25.
        a, b = await asyncio.gather(
            *(box.manage("add", source="news", priority="P1", content="Release failed" + k) for k in ("11", "13"))
        )
        await box.manage("mark_read", notice_id=a["notice_id"])
        cancelled = await box.manage("cancel", source="news", notice_id=b["notice_id"])
        delivered = await box.record_receipt(a["notice_id"], "delivered")
        assert await box.manage(source="news", notice_id=a["notice_id"]) == [delivered]
        late = await box.record_receipt(b["notice_id"], "delivered")
        assert late["delivered_at"]
        assert late == {**cancelled, "delivered_at": late["delivered_at"]}
        assert await box.manage(source="news", notice_id=b["notice_id"]) == [late]
        assert await box.manage(status="all") == [delivered, late]
        assert await box.manage(source="news", include_read_hours=24) == [delivered]
        assert len(list((tmp_path / "workspace/agents/remy/archive").glob("*.jsonl"))) == 1


async def test_archived_receipts_survive_rollover_and_restart(make_app, tmp_path):
    root = tmp_path / "workspace/agents/remy"
    args = {"source": "news"}
    async with make_app("default") as app:
        box = (await app.component("context_agent", "remy")).inbox
        message = {"priority": "P1", "content": "x" * (512 * 1024)}
        key = (await box.manage("add", **message, **args))["notice_id"]
        read = await box.manage("mark_read", notice_id=key)
        for kind in ("delivered", "user_read"):
            row = await box.record_receipt(key, kind)
            assert await box.record_receipt(key, kind) == row
        assert json.loads((root / "inbox.json").read_text()) == {}
        paths = sorted((root / "archive").glob("*.jsonl"))
        assert len(paths) == 2
        assert json.loads(paths[0].read_text()) == read
        assert [json.loads(line) for line in paths[1].read_text().splitlines()] == [
            {"notice_id": key, "delivered_at": row["delivered_at"]},
            {"notice_id": key, "user_read_at": row["user_read_at"]},
        ]

    async with make_app("default") as app:
        box = (await app.component("context_agent", "remy")).inbox
        assert await box.manage() == []
        assert await box.manage(**args, include_read_hours=24) == [row]
        assert await box.manage(status="all") == [row]
        assert await box.manage("mark_read", notice_id=key) == row
        assert await box.manage("add", **message, **args) == row


@pytest.mark.parametrize(("kind", "late_kind"), [("delivered", "user_read"), ("user_read", "delivered")])
async def test_cancel_pending_reminder_preserves_receipts(make_app, kind, late_kind):
    async with make_app("default") as app:
        box = (await app.component("context_agent", "remy")).inbox
        message = {"priority": "P0", "content": "Release blocked"}
        notice = await box.manage("add", source="news", **message)
        row = await box.record_receipt(notice["notice_id"], kind)
        assert row[kind + "_at"] and row["agent_read_at"] is None and row["status"] == "pending"
        key = notice["notice_id"]
        cancelled = await box.manage("cancel", source="news", notice_id=key)
        assert cancelled == {**row, "status": "cancelled"}
        assert await box.manage("cancel", source="news", notice_id=key) == cancelled
        assert (await invoke(app, "reminder_inbox")).answer == []
        assert await box.manage(source="news", include_read_hours=24) == []
        assert await box.manage(notice_id=key) == [cancelled]
        late = await box.record_receipt(key, late_kind)
        assert await box.record_receipt(key, late_kind) == late
        assert await box.record_receipt(key, kind) == late
        assert late["status"] == "cancelled" and late["agent_read_at"] is None
        assert late["delivered_at"] and late["user_read_at"]
        with pytest.raises(PermissionError):
            await box.manage("mark_read", notice_id=key)

    async with make_app("default") as app:
        box = (await app.component("context_agent", "remy")).inbox
        assert await box.manage() == []
        assert await box.manage(source="news", include_read_hours=24) == []
        assert await box.manage(status="cancelled") == [late]
        assert await box.manage("cancel", source="news", notice_id=key) == late


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("auto_memory", {"enable": False}),
        ("auto_memory", {"enabled": 0}),
        ("auto_memory", {"projects": {}}),
        ("auto_project", {"projects": {"mailer": "wrong"}}),
        ("auto_project", {"task": "wrong"}),
    ],
)
async def test_agent_settings_reject_unrecognized_fields_and_types(make_app, tmp_path, name, data):
    settings = tmp_path / "workspace/agents" / name / "agent.json"
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        async with make_app("default"):
            pytest.fail("Invalid agent settings were accepted")
    assert json.loads(settings.read_text()) == data


async def test_agent_settings_revalidated_on_write(make_app, tmp_path):
    async with make_app("default") as app:
        settings = tmp_path / "workspace/agents/auto_memory/agent.json"
        settings.write_text('{"task": "invalid"}')
        result = await invoke(app, "manage_agent", action="disable", agent_name="auto_memory")
        assert not result.success
        assert (await app.component("context_agent", "auto_memory")).control.enabled
        assert json.loads(settings.read_text()) == {"task": "invalid"}

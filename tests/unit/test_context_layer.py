"""Connector delivery, context recovery and reminders without model calls."""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from reme.components.connector import FetchRequest, Page
from reme.schema.file_system import FileSystemError

pytestmark = pytest.mark.asyncio


async def test_default_context_agents(make_app):
    async with make_app("default") as app:
        components = app.context.components
        project = components["context_agent"]["auto-project"]
        assert project.is_started and project.projects == {}
        assert project.inbox is components["inbox"]["auto-project"]

        agents = (await app.run_job("manage_agent")).answer
        assert (await app.run_job("manage_agent", action="list")).answer == agents
        assert {agent["agent_name"] for agent in agents} == {"auto_memory", "auto-project", "auto-dream"}
        for job, name in (("run_auto_project", "auto-project"), ("run_auto_dream", "auto-dream")):
            result = await app.run_job(job)
            assert result.success and result.answer == {"agent_name": name, "status": "skipped"}


@pytest.mark.parametrize("allowed", [[], ["auto_memory"]])
async def test_manage_agent_respects_explicit_step_scope(make_app, allowed):
    step = {"backend": "manage_agent_step", "agent_names": allowed}
    async with make_app("default", jobs={"manage_agent": {"steps": [step]}}) as app:
        result = await app.run_job("manage_agent", action="list")
        assert result.success and [row["agent_name"] for row in result.answer] == allowed
        for action in ("list", "get_task", "disable"):
            response = await app.run_job("manage_agent", action=action, agent_name="auto-dream")
            assert not response.success
        assert not (await app.run_job("manage_agent", action="list_projects")).success
        denied = await app.run_job("manage_agent", action="bind", project_name="mailer", paths=["/work/mail"])
        assert not denied.success
        assert app.context.components["context_agent"]["auto-dream"].inbox.control.enabled


async def test_manage_agent_requires_full_workspace_and_a_context_agent(make_app):
    async with make_app("default") as app:
        for action in ("list", "disable"):
            result = await app.run_job(
                "manage_agent", action=action, agent_name="auto_memory", _allowed_paths=["remefs://project"]
            )
            assert not result.success and "full workspace" in result.answer
        # A personal inbox is not a Context Agent.
        assert not (await app.run_job("manage_agent", action="list", agent_name="remy")).success
        assert not (await app.run_job("manage_agent", action="disable")).success
        assert app.context.components["context_agent"]["auto_memory"].inbox.control.enabled


@pytest.mark.parametrize("options, directory", [({}, "global"), ({"global_dir": "shared"}, "shared")])
async def test_global_overview_uses_configured_directory(make_app, tmp_path, options, directory):
    note = tmp_path / "workspace" / directory / "OVERVIEW.md"
    note.parent.mkdir(parents=True)
    note.write_text("---\ntopic_name: global\ndescription: Language\n---\nUse Chinese.\n", encoding="utf-8")
    async with make_app("default", **options) as app:
        components = app.context.components
        target, _ = components["context_agent"]["auto-dream"].target([])
        assert str(target) == f"remefs://{directory}/OVERVIEW.md"
        await components["context_index"]["default"].reconcile()
        result = await app.run_job("list_context", type="global")
        assert result.success
        assert [item["origin_path"] for item in result.answer["global"]["items"]] == [str(target)]
        assert "Use Chinese" in (await app.run_job("shell", cmd=f"cat {target}")).answer
        assert (await app.run_job("shell", cmd=f"echo changed >> {target}")).success
        assert note.read_text().endswith("changed\n")


async def test_project_recall_with_shared_preferences(make_app, tmp_path):
    for directory, identity, rule in (
        ("global", "topic_name: global", "Reply in Chinese"),
        ("project/mailer", "project_name: mailer", "Build with pnpm"),
        ("project/admin", "project_name: admin", "Build with npm"),
    ):
        note = tmp_path / "workspace" / directory / "OVERVIEW.md"
        note.parent.mkdir(parents=True)
        note.write_text(f"---\n{identity}\ndescription: {rule}\n---\nGuideline: {rule}\n", encoding="utf-8")

    async with make_app("default") as app:
        shared = await app.run_job("list_context", type="global")
        assert shared.success
        assert [item["description"] for item in shared.answer["global"]["items"]] == ["Reply in Chinese"]

        for project, command in (("mailer", "pnpm"), ("admin", "npm")):
            overview = f"remefs://project/{project}/OVERVIEW.md"
            result = await app.run_job("list_context", type="project", project_name=project, limit=1)
            assert result.success
            page = result.answer["project"]
            assert page["total"] == 1
            assert page["items"][0]["origin_path"] == overview
            assert page["items"][0]["description"] == f"Build with {command}"

            # A host can grant search access to one project alongside shared preferences.
            allowed = ["global", f"project/{project}"]
            hits = await app.run_job("search", query="guideline", _allowed_paths=allowed)
            assert hits.success
            assert {hit["path"] for hit in hits.metadata["results"]} == {"remefs://global/OVERVIEW.md", overview}


async def test_project_sessions_follow_the_deepest_configured_root(make_app, tmp_path):
    root = tmp_path / "workspace/resource/codex"
    root.mkdir(parents=True)
    for session, directory in (
        ("parent", "/work/mailer/src"),
        ("nested", "/work/mailer/admin/src"),
        ("unrelated", "/work/mailer-archive"),
    ):
        record = {"version": 1, "directories": [directory]}
        (root / f"{session}.session.json").write_text(json.dumps(record), encoding="utf-8")

    async with make_app("default") as app:
        result = await app.run_job("list_context", project_name="mailer")
        assert result.answer["session"]["total"] == 0
        for name, path in (("mailer", "/work/mailer"), ("admin", "/work/mailer/admin")):
            bound = await app.run_job("manage_agent", action="bind", project_name=name, paths=[path])
            assert bound.success, bound.answer
        agent = app.context.components["context_agent"]["auto-project"]
        target, _ = agent.target([{"working_directory": "/work/mailer/admin/src"}])
        assert str(target) == "remefs://project/admin/OVERVIEW.md"

        for project, session in (("mailer", "parent"), ("admin", "nested")):
            result = await app.run_job("list_context", type="session", project_name=project, harness="codex")
            assert result.success
            assert [item["session_id"] for item in result.answer["session"]["items"]] == [session]

        result = await app.run_job("manage_agent", action="unbind", project_name="admin", paths=["/work/mailer/admin"])
        assert result.success and result.answer["paths"] == []
        result = await app.run_job("list_context", project_name="mailer")
        assert {row["session_id"] for row in result.answer["session"]["items"]} == {"parent", "nested"}
        updated = await app.run_job(
            "manage_agent", action="replace", project_name="mailer", paths=["/work/mailer-archive"]
        )
        assert updated.success
        result = await app.run_job("list_context", project_name="mailer")
        assert [row["session_id"] for row in result.answer["session"]["items"]] == ["unrelated"]


async def test_agent_project_bindings_and_tasks(make_app, tmp_path):
    root = tmp_path / "workspace/agents/auto-project"
    settings = root / "agent.json"
    override = root / "mailer/TASK.md"

    async def project(action, name="mailer", **args):
        return await app.run_job("manage_agent", action=action, project_name=name, **args)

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
        allowed = ["project/mailer"]
        scoped = await app.run_job("manage_agent", action="list_projects", _allowed_paths=allowed)
        assert scoped.answer == [{"project_name": "mailer", "path": "/work/mail"}]
        assert not (await project("bind", paths=["/new"], _allowed_paths=allowed)).success
        assert not (await project("get_task", _allowed_paths=allowed)).success
        assert not (await app.run_job("manage_agent", action="get_task", agent_name="auto-project")).success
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
        result = await app.run_job("manage_agent", action="update_task", agent_name="auto_memory", task="Summarize.")
        assert result.success and (root / "TASK.md").read_text() == "Summarize."
        assert not (root / "agent.json").exists()
        assert (await app.run_job("manage_agent", action="disable", agent_name="auto_memory")).success
        assert json.loads((root / "agent.json").read_text()) == {"enabled": False}
        assert {p.name for p in root.iterdir()} == {"agent.json", "TASK.md"}


@pytest.mark.parametrize("sqlite", [False, True])
async def test_project_switch_and_bindings_share_settings(make_app, tmp_path, sqlite):
    components = {}
    if sqlite:
        components = {"storage": {"db": {"backend": "sqlite"}}, "file_system": {"default": {"storage": "db"}}}

    async with make_app("default", components=components) as app:
        switch, bind = await asyncio.gather(
            app.run_job("manage_agent", action="disable", agent_name="auto-project"),
            app.run_job("manage_agent", action="bind", project_name="mailer", paths=["/work/mail"]),
        )
        assert switch.success and bind.success
        if not sqlite:
            root = tmp_path / "workspace/agents/auto-project"
            assert {p.name for p in root.iterdir()} == {"agent.json"}
            assert json.loads((root / "agent.json").read_text()) == {
                "enabled": False,
                "projects": {"mailer": ["/work/mail"]},
            }

    async with make_app("default", components=components) as app:
        agent = app.context.components["context_agent"]["auto-project"]
        assert not agent.inbox.control.enabled and agent.match_project("/work/mail/src") == "mailer"
        version = agent.projects_version
        assert (await app.run_job("manage_agent", action="enable", agent_name="auto-project")).success
        assert agent.projects_version is version

    async with make_app("default", components=components) as app:
        agent = app.context.components["context_agent"]["auto-project"]
        assert agent.inbox.control.enabled and agent.projects == {"mailer": ["/work/mail"]}


async def test_project_settings_publish_after_successful_write(make_app, tmp_path, monkeypatch):
    settings = tmp_path / "workspace/agents/auto-project/agent.json"
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"enabled": True, "projects": {"mailer": ["/a", "/b"]}}))
    async with make_app("default") as app:
        agent = app.context.components["context_agent"]["auto-project"]
        version = agent.projects_version
        result = await app.run_job("manage_agent", action="replace", project_name="mailer", paths=["/b", "/a"])
        assert result.success and result.answer["paths"] == ["/b", "/a"]
        assert agent.projects_version is version

        with monkeypatch.context() as patch:
            patch.setattr(agent.file_system, "read_only", True)
            assert not (await app.run_job("manage_agent", action="disable", agent_name="auto-project")).success
            assert not (await app.run_job("manage_agent", action="bind", project_name="mailer", paths=["/c"])).success
        assert agent.inbox.control.enabled and agent.projects == {"mailer": ["/b", "/a"]}
        assert agent.projects_version is version
        assert json.loads(settings.read_text()) == {"enabled": True, "projects": agent.projects}


async def test_list_context_omits_only_empty_session_lists(make_app, tmp_path):
    root = tmp_path / "workspace/resource/codex"
    root.mkdir(parents=True)
    for session, dirs in (("unknown", []), ("unmapped", ["/other"]), ("mapped", ["/work/app"])):
        record = {"version": 1, "directories": dirs}
        (root / f"{session}.session.json").write_text(json.dumps(record), encoding="utf-8")

    async with make_app("default") as app:
        assert (await app.run_job("manage_agent", action="bind", project_name="mailer", paths=["/work"])).success
        projects = await app.run_job("manage_agent", action="list_projects")
        assert projects.success and projects.answer == [{"project_name": "mailer", "path": "/work"}]
        await app.context.components["context_index"]["default"].reconcile()
        result = await app.run_job("list_context", type="session")
        assert result.success
        items = {item["session_id"]: item for item in result.answer["session"]["items"]}
        assert "working_directories" not in items["unknown"]
        assert "project_names" not in items["unknown"]
        assert items["unmapped"]["working_directories"] == ["/other"]
        assert "project_names" not in items["unmapped"]
        assert items["mapped"]["working_directories"] == ["/work/app"]
        assert items["mapped"]["project_names"] == ["mailer"]


async def test_connector_does_not_replay_a_session_after_restart(make_app, tmp_path):
    source = tmp_path / "codex/2026/01/02/rollout-abc.jsonl"
    source.parent.mkdir(parents=True)
    events = [
        {"type": "session_meta", "payload": {"id": "abc"}},
        {"type": "event_msg", "payload": {"type": "user_message", "turn_id": "a", "message": "question"}},
        {"type": "event_msg", "payload": {"type": "task_complete", "turn_id": "a", "last_agent_message": "answer"}},
    ]
    source.write_text("".join(json.dumps(event) + "\n" for event in events))
    log = tmp_path / "workspace/resource/codex/abc.jsonl"
    async with make_app("default") as app:
        assert (await app.run_job("watch_codex")).success
        assert not log.exists()

    with source.open("a") as stream:
        for event in events[1:]:
            event["payload"]["turn_id"] = "b"
            stream.write(json.dumps(event) + "\n")
    async with make_app("default") as app:
        assert (await app.run_job("watch_codex")).success
        original = log.read_bytes()
        assert [json.loads(row)["turn_id"] for row in original.splitlines()] == ["b", "b"]
        for name in ("auto-dream", "auto-project"):
            assert await app.context.components["inbox"][name].has_pending()
    async with make_app("default") as app:
        assert (await app.run_job("watch_codex")).success
        assert log.read_bytes() == original


async def test_unacknowledged_messages_survive_restart(make_app, tmp_path):
    config = {"inbox": {"news": {"backend": "message"}}}
    page = Page(items=[{"headline": "news"}], next_cursor={"id": 42})
    feed = SimpleNamespace(name="feed", fetch=AsyncMock(return_value=page))
    async with make_app("default", components=config) as app:
        box = app.context.components["inbox"]["news"]
        assert await box.collect(feed) == 1
        refs = await box.take()
        assert not (tmp_path / "workspace/agents/news/inbox").exists()

    async with make_app("default", components=config) as app:
        box = app.context.components["inbox"]["news"]
        assert await box.collect(feed) == 0
        feed.fetch.assert_awaited_once_with(FetchRequest(None, 20))
        assert await box.take_batch() == (refs, page.items)
        await box.ack(refs)
        assert not await box.take()
        with pytest.raises(ValueError, match="already been released"):
            await box.read(refs)

    async with make_app("default", components=config) as app:
        box = app.context.components["inbox"]["news"]
        assert not await box.take()
        assert await box.state() == {"cursors": {"feed": page.next_cursor}, "pages": {}, "ready": []}
        feed.fetch.return_value = None
        assert await box.collect(feed) == 0
        feed.fetch.assert_awaited_with(FetchRequest(page.next_cursor, 20))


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
        assert (await app.run_job("watch_codex")).success
        inbox = app.context.components["inbox"]["auto_memory"]
        refs = await inbox.take()
        item = (await inbox.read(refs))[0]
        path = item["resource_path"]
        citation = dict(**item["reme_shell"], expected_generation=item["generation"])
        assert (await app.run_job("shell", **citation)).success
        assert not (await app.run_job("shell", **citation, _allowed_paths=["project"])).success
        assert (await app.run_job("shell", cmd=f"sed -i 's/original/revised/' {path}")).success
        assert "revised" in (await app.run_job("python", code=f"print(reme.cat('{path}').text)")).answer
        expired = await app.run_job("shell", **citation)
        assert not expired.success and expired.metadata["file_system"]["error"]["code"] == "source_expired"
        with pytest.raises(ValueError, match="Session changed or expired"):
            await inbox.read(refs)


async def test_reminder_deduplication_and_ownership(make_app):
    async with make_app("default") as app:
        box = app.context.components["inbox"]["remy"]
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
        assert (await app.run_job("manage_reminder")).answer == [notice]
        assert not (await app.run_job("manage_reminder", include_read_hours=24)).success
        assert not (await app.run_job("manage_reminder", action="add", **add)).success
        assert not (await app.run_job("manage_reminder", action="cancel", notice_id=notice["notice_id"])).success
        assert not (await app.run_job("manage_reminder", _allowed_paths=["global"])).success


@pytest.mark.parametrize("sqlite", [False, True])
async def test_reminder_window_uses_handling_time_and_preserves_pending(make_app, monkeypatch, sqlite):
    components = {}
    if sqlite:
        components = {"storage": {"db": {"backend": "sqlite"}}, "file_system": {"default": {"storage": "db"}}}
    async with make_app("default", components=components) as app:
        box = app.context.components["inbox"]["remy"]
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
        box = app.context.components["inbox"]["remy"]
        index = tmp_path / "workspace/agents/remy/recent.json"
        notice = await box.manage("add", source="news", priority="P1", content="Mail failed")
        read = await box.manage("mark_read", notice_id=notice["notice_id"])
        version = json.loads(index.read_text())["version"]
        index.unlink()
        assert await box.manage(source="news", include_read_hours=24) == [read]
        assert not index.exists()
        for cache in ({"version": "old", "reads": {}}, {"version": version, "reads": {"bad": []}}):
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
        box = app.context.components["inbox"]["remy"]
        message = {"priority": "P1", "content": "Release failed"}
        notice = await box.manage("add", source="news", **message)
        other = await box.manage("add", source="other", **message)
        key = notice["notice_id"]
        read = await app.run_job("manage_reminder", action="mark_read", notice_id=key)
        assert read.success and read.answer["agent_read_at"] and read.answer["status"] == "read"
        assert (await app.run_job("manage_reminder")).answer == [other]
        assert (await app.run_job("manage_reminder", status="read")).answer == [read.answer]
        assert (await app.run_job("manage_reminder", status="all")).answer == [read.answer, other]
        assert await box.manage(source="news") == []
        assert await box.manage(source="news", status="all") == [read.answer]
        assert (await app.run_job("manage_reminder", action="mark_read", notice_id=key)).answer == read.answer
        retry = await box.manage("add", source="news", **message)
        assert retry == read.answer
        with pytest.raises(PermissionError):
            await box.manage("cancel", source="news", notice_id=key)

        def no_scan(*args, **kwargs):
            pytest.fail("Exact reminder lookup scanned the directory")

        monkeypatch.setattr(box.file_system.storage, "iterdir", no_scan)
        assert (await app.run_job("manage_reminder", notice_id=key)).answer == [read.answer]
        assert (await app.run_job("manage_reminder", notice_id=key, status="pending")).answer == []
        assert await box.manage(source="news", notice_id=key) == [read.answer]
        assert await box.manage(source="news", notice_id=key, status="all") == [read.answer]
        assert await box.manage(source="other", notice_id=other["notice_id"]) == [other]
        assert await box.manage(source="other", notice_id=key) == []
        assert await box.manage(source="other", notice_id="n_" + "0" * 64) == []
        assert not (await app.run_job("manage_reminder", notice_id="../bad")).success
        cancelled = await box.manage("cancel", source="other", notice_id=other["notice_id"])
        assert (await app.run_job("manage_reminder", notice_id=other["notice_id"])).answer == [cancelled]
        assert not (await app.run_job("manage_reminder", action="mark_read", notice_id=other["notice_id"])).success


@pytest.mark.parametrize("sqlite", [False, True])
async def test_pending_poll_skips_archive_after_restart(make_app, monkeypatch, sqlite):
    components = {"file_system": {"default": {"limits": {"max_entries": 3, "max_total_read_bytes": 8192}}}}
    if sqlite:
        components["storage"] = {"db": {"backend": "sqlite"}}
        components["file_system"]["default"]["storage"] = "db"
    async with make_app("default", components=components) as app:
        box = app.context.components["inbox"]["remy"]
        message = {"priority": "P1", "content": "x" * 2048}
        for i in range(5):
            old = await box.manage("add", source="news", priority="P1", content=message["content"] + str(i))
            await box.manage("mark_read", notice_id=old["notice_id"])
        pending = await box.manage("add", source="news", priority="P1", content="New alert")

    async with make_app("default", components=components) as app:
        box = app.context.components["inbox"]["remy"]
        storage = box.file_system.storage
        read_bytes = storage.read_bytes
        reads = []

        def track(path):
            if path.parts[:2] == box.root.parts:
                reads.append(path.parts)
            return read_bytes(path)

        monkeypatch.setattr(storage, "read_bytes", track)
        assert (await app.run_job("manage_reminder")).answer == [pending]
        assert await box.manage(source="news") == [pending]
        assert reads == [box.state_path.parts] * 2
        assert (await box.manage(notice_id=old["notice_id"]))[0]["status"] == "read"
        # A directory scan or full history read would exceed the configured limits.
        assert len(await box.manage(source="news", include_read_hours=24)) == 6


@pytest.mark.parametrize("interrupt", ["before_archive", "after_archive"])
async def test_recover_interrupted_reminder_archive(make_app, tmp_path, monkeypatch, interrupt):
    root = tmp_path / "workspace/agents/remy"
    async with make_app("default") as app:
        box = app.context.components["inbox"]["remy"]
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
        box = app.context.components["inbox"]["remy"]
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
        box = app.context.components["inbox"]["remy"]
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
        box = app.context.components["inbox"]["remy"]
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
        box = app.context.components["inbox"]["remy"]
        added = await box.manage("add", source="news", priority="P1", content="New alert")
        assert await box.manage(source="news", notice_id=read["notice_id"]) == [read]
        assert await box.manage("add", source="news", priority="P1", content=message["content"] + "37") == read
        assert await box.manage() == [added]


@pytest.mark.parametrize("limit", ["max_file_bytes", "max_total_read_bytes", "max_total_write_bytes"])
async def test_full_inbox_reserves_room_for_receipts(make_app, limit):
    components = {"file_system": {"default": {"limits": {limit: 1024}}}}
    async with make_app("default", components=components) as app:
        box = app.context.components["inbox"]["remy"]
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
        box = app.context.components["inbox"]["remy"]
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
        box = app.context.components["inbox"]["remy"]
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
        box = app.context.components["inbox"]["remy"]
        assert await box.manage() == []
        assert await box.manage(**args, include_read_hours=24) == [row]
        assert await box.manage(status="all") == [row]
        assert await box.manage("mark_read", notice_id=key) == row
        assert await box.manage("add", **message, **args) == row


@pytest.mark.parametrize(("kind", "late_kind"), [("delivered", "user_read"), ("user_read", "delivered")])
async def test_cancel_pending_reminder_preserves_receipts(make_app, kind, late_kind):
    async with make_app("default") as app:
        box = app.context.components["inbox"]["remy"]
        message = {"priority": "P0", "content": "Release blocked"}
        notice = await box.manage("add", source="news", **message)
        row = await box.record_receipt(notice["notice_id"], kind)
        assert row[kind + "_at"] and row["agent_read_at"] is None and row["status"] == "pending"
        key = notice["notice_id"]
        cancelled = await box.manage("cancel", source="news", notice_id=key)
        assert cancelled == {**row, "status": "cancelled"}
        assert await box.manage("cancel", source="news", notice_id=key) == cancelled
        assert (await app.run_job("manage_reminder")).answer == []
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
        box = app.context.components["inbox"]["remy"]
        assert await box.manage() == []
        assert await box.manage(source="news", include_read_hours=24) == []
        assert await box.manage(status="cancelled") == [late]
        assert await box.manage("cancel", source="news", notice_id=key) == late

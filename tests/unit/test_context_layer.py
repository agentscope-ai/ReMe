"""Connector delivery, context recovery and reminders without model calls."""

import json

import pytest

pytestmark = pytest.mark.asyncio


async def test_default_context_agents(make_app):
    async with make_app("default") as app:
        components = app.context.components
        project = components["context_agent"]["auto-project"]
        assert project.is_started and project.projects == {}
        assert project.inbox is components["inbox"]["auto-project"]

        agents = (await app.run_job("manage_agent", action="list")).answer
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
        assert not (await app.run_job("shell", cmd=f"echo changed > {target}")).success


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

    projects = {"mailer": ["/work/mailer"], "admin": ["/work/mailer/admin"]}
    config = {"context_agent": {"auto-project": {"projects": projects}}}
    async with make_app("default", components=config) as app:
        agent = app.context.components["context_agent"]["auto-project"]
        target, _ = agent.target([{"working_directory": "/work/mailer/admin/src"}])
        assert str(target) == "remefs://project/admin/OVERVIEW.md"

        for project, session in (("mailer", "parent"), ("admin", "nested")):
            result = await app.run_job("list_context", type="session", project_name=project, harness="codex")
            assert result.success
            assert [item["session_id"] for item in result.answer["session"]["items"]] == [session]


async def test_list_context_omits_only_empty_session_lists(make_app, tmp_path):
    root = tmp_path / "workspace/resource/codex"
    root.mkdir(parents=True)
    for session, dirs in (("unknown", []), ("unmapped", ["/other"]), ("mapped", ["/work/app"])):
        record = {"version": 1, "directories": dirs}
        (root / f"{session}.session.json").write_text(json.dumps(record), encoding="utf-8")

    config = {"context_agent": {"auto-project": {"projects": {"mailer": ["/work"]}}}}
    async with make_app("default", components=config) as app:
        projects = await app.run_job("list_projects")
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


async def test_unacknowledged_messages_survive_restart(make_app):
    config = {"inbox": {"news": {"backend": "message"}}}
    async with make_app("default", components=config) as app:
        box = app.context.components["inbox"]["news"]
        await box.put({"headline": "news"}, source="feed", dedup_key="42")
        refs = await box.take()
    async with make_app("default", components=config) as app:
        box = app.context.components["inbox"]["news"]
        assert await box.take() == refs
        assert await box.read(refs) == [{"headline": "news"}]
        await box.ack(refs)
        assert not await box.take()


async def test_reminder_deduplication_and_ownership(make_app):
    async with make_app("default") as app:
        box = app.context.components["inbox"]["remy"]
        add = {"dedup_key": "42", "message": {"priority": "P1", "title": "title", "content": "body"}}
        notice = await box.manage("add", source="news", **add)
        assert await box.manage("add", source="news", **add) == notice
        with pytest.raises(PermissionError):
            await box.manage("cancel", source="other", notice_id=notice["notice_id"])
        assert (await app.run_job("manage_reminder", action="list")).answer == [notice]

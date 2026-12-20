"""Connector delivery, context recovery and reminders without model calls."""

import json

import pytest

pytestmark = pytest.mark.asyncio


async def test_default_binds_project_agent_to_its_inbox(make_app):
    async with make_app("default") as app:
        components = app.context.components
        agent = components["context_agent"]["project_context_agent"]
        assert agent.is_started and agent.projects == {}
        assert agent.inbox is components["inbox"]["project_context_agent"]


@pytest.mark.parametrize("options, directory", [({}, "global"), ({"global_dir": "dream_global"}, "dream_global")])
async def test_global_overview_uses_configured_directory(make_app, tmp_path, options, directory):
    note = tmp_path / "workspace" / directory / "OVERVIEW.md"
    note.parent.mkdir(parents=True)
    note.write_text("---\ntopic_name: global\ndescription: Language\n---\nUse Chinese.\n", encoding="utf-8")
    async with make_app("default", **options) as app:
        components = app.context.components
        target, _ = components["context_agent"]["dream_global"].target([])
        assert str(target) == f"remefs://{directory}/OVERVIEW.md"
        await components["context_index"]["default"].reconcile()
        result = await app.run_job("list_context", type="global")
        assert result.success
        assert [item["origin_path"] for item in result.answer["global"]["items"]] == [str(target)]
        assert "Use Chinese" in (await app.run_job("shell", cmd=f"cat {target}")).answer
        assert not (await app.run_job("shell", cmd=f"echo changed > {target}")).success


async def test_list_context_omits_only_empty_session_lists(make_app, tmp_path):
    root = tmp_path / "workspace/resource/codex"
    root.mkdir(parents=True)
    for session, dirs in (("unknown", []), ("unmapped", ["/other"]), ("mapped", ["/work/app"])):
        record = {"version": 1, "directories": dirs}
        (root / f"{session}.session.json").write_text(json.dumps(record), encoding="utf-8")

    config = {"context_agent": {"project_context_agent": {"projects": {"mailer": ["/work"]}}}}
    async with make_app("default", components=config) as app:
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

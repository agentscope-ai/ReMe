"""End-to-end Context Layer Jobs with synthetic native logs and no provider calls."""

import asyncio
import base64
import json
import os
from datetime import UTC, datetime
from importlib.resources import files
from time import time

import pytest
import yaml

from reme import Application
from reme.components.file_system import CallScope
from reme.config import resolve_app_config
from reme.core.job_scope import visible_jobs
from reme.schema.application_config import ApplicationConfig

pytestmark = pytest.mark.asyncio

PROJECT = "project_context_agent"
ABC = "remefs://resource/codex/abc.jsonl"
OVERVIEW = "remefs://auto_memory/codex/abc/OVERVIEW.md"


def append(path, *records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")


def event(kind, **payload):
    return {"type": "event_msg", "timestamp": datetime.now(UTC).isoformat(), "payload": {"type": kind, **payload}}


def codex(root, turn, cwd="/work/ReMe2", *, session="abc", complete=True):
    path = root / f"codex/2026/12/01/rollout-{session}.jsonl"
    if not path.exists():
        append(path, {"type": "session_meta", "payload": {"id": session, "cwd": cwd}})
    append(
        path,
        {"type": "turn_context", "payload": {"turn_id": turn, "cwd": cwd}},
        event("user_message", turn_id=turn, message="question " + turn),
    )
    if complete:
        append(path, event("task_complete", turn_id=turn, last_agent_message="answer " + turn))
    return path


def claude(root, turn, session, cwd):
    append(
        root / f"claude/test/{session}.jsonl",
        {"type": "user", "uuid": turn, "sessionId": session, "cwd": cwd, "message": {"content": "question " + turn}},
        {"type": "user", "uuid": "tool", "message": {"content": [{"type": "tool_result", "content": "secret"}]}},
        {"type": "assistant", "uuid": "1", "apiBlockIndex": 0, "message": {"id": "r", "content": "first"}},
        {
            "type": "assistant",
            "uuid": "2",
            "apiBlockIndex": 1,
            "timestamp": datetime.now(UTC).isoformat(),
            "message": {"id": "r", "content": "last", "stop_reason": "end_turn"},
        },
    )


def application(
    tmp_path, *, backend="local", start="beginning", projects=None, language="", news_topic=None, max_message_chars=None
):
    config = resolve_app_config(
        workspace_dir=str(tmp_path / "out"),
        language=language,
        log_config=False,
        log_to_console=False,
        log_to_file=False,
    )
    groups = config["components"]
    for kind in ("claude", "codex"):
        root = tmp_path / kind
        root.mkdir(exist_ok=True)
        watcher = groups["connector"]["local_" + kind]
        watcher.update(root=str(root), start_at=start)
        if max_message_chars is not None:
            watcher["max_message_chars"] = max_message_chars
    groups["context_agent"][PROJECT]["projects"] = (
        {"reme": ["/work/ReMe2", "/work/ReMe3"], "axon": ["/work/Axon2"]} if projects is None else projects
    )
    if backend == "sqlite":
        groups["storage"] = {"sqlite_default": {"backend": "sqlite"}}
        groups["file_system"]["default"]["storage"] = "sqlite_default"
    groups["inbox"]["news"] = {"backend": "message"}
    if news_topic:
        groups["context_agent"]["news"] = {
            "backend": "base",
            "topic_name": news_topic,
            "agent_wrapper": "default",
            "job_tools": ["read_inbox", "update_frontmatter"],
        }
    app = Application(**config)
    app.context.schedule_cron = False
    return app


async def call(app, job, **kwargs):
    result = await app.run_job(job, **kwargs)
    assert result.success, result.answer
    return result.answer


async def blob(app, path):
    async with app.context.components["file_system"]["default"].files(scope=CallScope([path])) as files:
        return await files.read_blob(path)


async def inputs(app, options):
    wrapper = app.context.components["agent_wrapper"]["default"]
    opts = await wrapper._session_options(options)
    args = opts["injected_job_kwargs"]
    batch = await call(app, "read_inbox", **args)
    assert await call(app, "read_inbox", **args) == batch
    for item in batch["items"]:
        assert item["resource_path"] == f"remefs://resource/{item['harness']}/{item['session_id']}.jsonl"
        assert item["turn_id"] and item["generation"]
        text = await call(app, "shell", cmd=item["reme_shell.cmd"], **args)
        assert "question" in text and "secret" not in text
        assert not (await app.run_job("shell", cmd=f"cat {ABC}", **args)).success
    return args, batch["items"]


@pytest.mark.parametrize("language", ["", "en", "fr", "zh", "zh-CN", "ZH_TW"])
async def test_context_task_templates_follow_app_language(tmp_path, language):
    chinese = language in {"zh", "zh-CN", "ZH_TW"}
    async with application(tmp_path, language=language) as app:
        agents = app.context.components["context_agent"]
        assert not (tmp_path / "out" / "skills").exists()
        for name, en, zh, marker in (
            ("auto_memory", "handoff", "会话的交接记录", "working_directories"),
            ("dream_global", "stable preferences", "稳定的全局偏好", "drafts.md"),
            (PROJECT, "project's conventions", "项目的约定", "project_name"),
        ):
            task = (await blob(app, f"remefs://agents/{name}/TASK.md")).data.decode()
            assert (zh if chinese else en) in task and marker in task
            query = agents[name].instructions(OVERVIEW, task)
            names = ["record-skill", "index-skill"]
            if name == "dream_global":
                names.append("reminder_skill")
            bodies = []
            for skill in names:
                directory = f"{skill}_zh" if chinese else skill
                path = files("reme").joinpath("builtin", "skills", directory, "SKILL.md")
                body = path.read_text(encoding="utf-8").split("\n---\n", 1)[1].strip()
                assert body and any("\u4e00" <= c <= "\u9fff" for c in body) == chinese
                bodies.append(body)
            target = ("目标入口 " if chinese else "Target overview: ") + OVERVIEW
            assert query.startswith("\n\n".join([task, *bodies, target]))
            instructions = query.split(target, 1)[1]
            assert "reme_read_inbox" in instructions and "reme_shell.cmd" in instructions
            assert "outcome" not in query and "expected_version" in query


@pytest.mark.parametrize("language", ["en", "zh"])
async def test_custom_topic_is_private_and_has_no_default_task(tmp_path, language):
    async with application(tmp_path, language=language, news_topic="research") as app:
        agents = app.context.components["context_agent"]
        assert agents["auto_memory"].topic is None
        assert {name: agent.kind for name, agent in agents.items()} == {
            "auto_memory": "session",
            "dream_global": "global",
            PROJECT: "project",
            "news": "topic",
        }
        agent = agents["news"]
        assert (await blob(app, "remefs://agents/news/TASK.md")).data == b""
        message = {"text": "report", "reme_shell.cmd": "untrusted event text"}
        await agent.inbox.put(message, source="feed", dedup_key="1")
        batch = await agent.prepare(None)
        assert str(batch.path) == "remefs://dream_global/research/OVERVIEW.md"
        assert batch.identity == {"topic_name": "research"}

        async def reply(query, **options):
            assert "reme_shell.cmd" not in query and "drafts.md" not in query
            assert str(batch.path) in query and "reme_read_inbox" in query
            args = options["injected_job_kwargs"]
            assert (await call(app, "read_inbox", **args))["items"] == [message]
            await call(
                app,
                "update_frontmatter",
                path=str(batch.path),
                key="description",
                value="Research",
                expected_version=(await blob(app, str(batch.path))).version,
                **args,
            )
            return {"status": "completed"}

        agent.agent_wrapper.reply = reply
        assert await agent.run() == "completed"
        assert not await agent.inbox.has_pending()
        await call(app, "reconcile_indexes", phase="init")
        assert (await call(app, "list_context", type="global"))["global"]["total"] == 0


async def test_language_change_preserves_existing_tasks(tmp_path):
    legacy = tmp_path / "out" / "skills" / "record-skill" / "SKILL.md"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("legacy workspace instructions", encoding="utf-8")
    async with application(tmp_path, language="zh") as app:
        task = "remefs://agents/auto_memory/TASK.md"
        original = await blob(app, task)
        agent = app.context.components["context_agent"]["auto_memory"]
        assert "# 更新上下文" in agent.instructions(OVERVIEW, original.data.decode())
    async with application(tmp_path, language="en") as app:
        saved = await blob(app, task)
        assert saved.version == original.version and saved.data == original.data
        agent = app.context.components["context_agent"]["auto_memory"]
        query = agent.instructions(OVERVIEW, saved.data.decode())
        assert "Target overview: " in query and "# Update the record" in query
        assert "legacy workspace instructions" not in query
        assert legacy.read_text(encoding="utf-8") == "legacy workspace instructions"


@pytest.mark.parametrize("backend", ["local", "sqlite"])
async def test_pipeline_grouping_recovery_and_bindings(tmp_path, backend):
    codex(tmp_path, "A")
    codex(tmp_path, "B", "/work/Axon2")
    async with application(tmp_path, backend=backend) as app:
        assert "read_inbox" not in set(visible_jobs(app.context))
        assert not (await app.run_job("read_inbox")).success
        assert not (await app.run_job("list_projects", action="bind")).success
        assert len(await call(app, "list_projects", project_name="reme")) == 2
        await call(app, "watch_codex", phase="init")
        claude(tmp_path, "C", "def", "/work/ReMe2")
        await call(app, "watch_claude")
        codex(tmp_path, "D", "/work/ReMe3")
        await call(app, "watch_codex")
        claude(tmp_path, "E", "xyz", None)
        await call(app, "watch_claude")
        cursor = "remefs://resource/claude_code/def.cursor.json"
        cursor_version = (await blob(app, cursor)).version
        assert len((await blob(app, ABC)).data.splitlines()) == 6
        await call(app, "reconcile_indexes", phase="init")
        assert (await call(app, "list_context", group_by="harness"))["session"]["items"] == [
            {"harness": "claude_code", "session_count": 2},
            {"harness": "codex", "session_count": 1},
        ]
        assert (await call(app, "list_context", project_name="reme"))["session"]["total"] == 2
        wrapper = app.context.components["agent_wrapper"]["default"]
        calls = []
        citations = {}

        async def reply(query, **options):
            assert "skills" not in options and "output_schema" not in options
            for name in ("record-skill", "index-skill"):
                assert query.count(wrapper.prompt.load_skill(name)) == 1
            args, items = await inputs(app, options)
            calls.append([(i["session_id"], i["ranges"][0][0]) for i in items])
            for i in items:
                citations[i["harness"]] = {"cmd": i["reme_shell.cmd"], "expected_generation": i["generation"]}
            if "read_inbox" in options["job_tools"] and OVERVIEW in query:
                version = (await blob(app, OVERVIEW)).version
                await call(
                    app,
                    "update_frontmatter",
                    path=OVERVIEW,
                    key="description",
                    value="handoff",
                    expected_version=version,
                    **args,
                )
            return {"status": "completed"}

        wrapper.reply = reply
        for name in [
            "run_auto_memory",
            "run_dream_global",
            "run_dream_project",
            "run_dream_project",
            "run_dream_project",
        ]:
            await call(app, name)
        assert calls == [
            [("abc", 1), ("abc", 3), ("abc", 5)],
            [("abc", 1), ("abc", 3), ("def", 1), ("abc", 5), ("xyz", 1)],
            [("abc", 1), ("def", 1)],
            [("abc", 3)],
            [("abc", 5)],
        ]
        assert (await call(app, "run_dream_project"))["status"] == "skipped"
        assert set(citations) == {"codex", "claude_code"}
        for citation in citations.values():
            assert "question" in await call(app, "shell", **citation)
        await call(app, "refresh_indexes")
        item = (await call(app, "list_context", session_id="abc"))["session"]["items"][0]
        assert item["working_directories"] == ["/work/ReMe2", "/work/Axon2", "/work/ReMe3"]
        assert item["project_names"] == ["reme", "axon"] and item["origin_path"] == OVERVIEW
        assert item["description"] == "handoff"
        for name in ("reme", "axon"):
            filtered = await call(app, "list_context", session_id="abc", project_name=name)
            assert filtered["session"]["items"] == [item]
            if backend == "local":
                limited = await call(app, "list_context", session_id="abc", _allowed_paths=[f"project/{name}"])
                assert limited["session"]["items"] == [item]
        if backend == "local":
            shared = await call(app, "list_context", project_name="axon", _allowed_paths=["project/reme"])
            assert shared["session"]["items"] == [item]
            hidden = await call(app, "list_context", session_id="abc", _allowed_paths=["project/other"])
            assert hidden["session"]["total"] == 0
            groups = await call(app, "list_context", group_by="harness", _allowed_paths=["project/axon"])
            assert groups["session"]["items"] == [{"harness": "codex", "session_count": 1}]
        assert not (await app.run_job("shell", cmd="cat remefs://resource/codex/abc.cursor.json")).success
        agent_dir = "remefs://agents/auto_memory"
        state = json.loads((await blob(app, f"{agent_dir}/inbox.json")).data)
        assert set(state) == {"ready", "acked"}
        assert state["acked"] and state["ready"]
        assert (await blob(app, f"{agent_dir}/TASK.md")).data
        assert not (tmp_path / "out/agents/auto_memory/inbox").exists()
        if backend == "sqlite":
            assert not (tmp_path / "out/agents").exists()
        for name in ("inbox.json", "TASK.md"):
            assert not (await app.run_job("shell", cmd=f"cat {agent_dir}/{name}")).success
        snapshot = await blob(app, OVERVIEW)
    async with application(tmp_path, backend=backend, projects={"new": ["/work/Axon2"]}) as app:
        await call(app, "watch_codex")
        await call(app, "watch_claude")
        assert (await blob(app, cursor)).version == cursor_version
        assert (await blob(app, OVERVIEW)).version == snapshot.version
        assert (await call(app, "list_context", session_id="abc"))["session"]["items"][0]["project_names"] == ["new"]
        assert (await call(app, "run_dream_global"))["status"] == "skipped"


async def test_one_shot_job_can_close_during_watcher_startup(tmp_path):
    app = application(tmp_path)
    app.context.schedule_cron = True
    async with app:
        assert await call(app, "version")
    assert not app.is_started


@pytest.mark.parametrize("backend", ["local", "sqlite"])
async def test_start_at_end_resumes_unscanned_logs_at_the_original_boundary(tmp_path, backend, monkeypatch):
    from reme_engine import RemeJsonlWatcher

    from reme.components.connector.harness import CodexWatcher

    # Force a restart between files without creating hundreds of native logs.
    def reader(watcher):
        return RemeJsonlWatcher(watcher.root, pattern=watcher.pattern, limits={"max_files": 1})

    monkeypatch.setattr(CodexWatcher, "open_reader", reader)
    for session in ("first", "second"):
        codex(tmp_path, "history", session=session)
    async with application(tmp_path, backend=backend, start="end") as app:
        assert (await call(app, "watch_codex"))["has_more"]
        assert not await app.context.components["inbox"]["auto_memory"].has_pending()

    codex(tmp_path, "appended", session="second")
    codex(tmp_path, "created", session="third")
    async with application(tmp_path, backend=backend, start="end") as app:
        await call(app, "watch_codex")
        assert not (await call(app, "watch_codex"))["has_more"]
        state = await app.context.components["inbox"]["auto_memory"].state()
        assert sorted(t["turn_id"] for t in state["ready"]) == ["appended", "created"]
        assert b"history" not in (await blob(app, "remefs://resource/codex/second.jsonl")).data


@pytest.mark.parametrize("backend", ["local", "sqlite"])
async def test_start_at_end_discards_old_boundary_when_log_is_truncated(tmp_path, backend):
    codex(tmp_path, "history-1")
    path = codex(tmp_path, "history-2")
    async with application(tmp_path, backend=backend, start="end") as app:
        await call(app, "watch_codex")
        path.write_bytes(b"")
        await call(app, "watch_codex")
        codex(tmp_path, "new")
        await call(app, "watch_codex")
        refs = await app.context.components["inbox"]["auto_memory"].take()
        assert [ref["turn_id"] for ref in refs] == ["new"]

    codex(tmp_path, "next")
    async with application(tmp_path, backend=backend, start="end") as app:
        await call(app, "watch_codex")
        refs = await app.context.components["inbox"]["auto_memory"].take()
        assert [ref["turn_id"] for ref in refs] == ["new", "next"]
        assert len((await blob(app, ABC)).data.splitlines()) == 4


async def test_start_at_end_remembers_an_initially_empty_root(tmp_path):
    async with application(tmp_path, start="end") as app:
        await call(app, "watch_claude")
    claude(tmp_path, "during-downtime", "abc", "/work/ReMe2")
    async with application(tmp_path, start="end") as app:
        await call(app, "watch_claude")
        refs = await app.context.components["inbox"]["auto_memory"].take()
        assert [ref["turn_id"] for ref in refs] == ["during-downtime"]


async def test_start_at_end_rechecks_the_prefix_on_replacement(tmp_path):
    path = codex(tmp_path, "old")
    async with application(tmp_path, start="end") as app:
        await call(app, "watch_codex")
        box = app.context.components["inbox"]["auto_memory"]
        copy = path.with_suffix(".tmp")
        copy.write_bytes(path.read_bytes())
        copy.replace(path)
        codex(tmp_path, "appended")
        await call(app, "watch_codex")
        assert [ref["turn_id"] for ref in await box.take()] == ["appended"]

        # A different first turn can end exactly at the old byte offset.
        path.unlink()
        codex(tmp_path, "new")
        await call(app, "watch_codex")
        assert [ref["turn_id"] for ref in await box.take()] == ["appended", "new"]


async def test_pending_turn_baseline_double_projection_image_and_disable(tmp_path):
    codex(tmp_path, "old")
    path = codex(tmp_path, "active", complete=False)
    async with application(tmp_path, start="end") as app:
        await call(app, "watch_codex", phase="init")
        assert b"old" not in (await blob(app, ABC)).data
        append(
            path,
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "phase": "final_answer",
                    "content": [{"type": "output_text", "text": "final"}],
                },
            },
            event(
                "item_completed",
                item={"type": "AgentMessage", "phase": "final_answer", "content": [{"type": "Text", "text": "final"}]},
            ),
            event("task_complete", last_agent_message="final"),
        )
        await call(app, "watch_codex")
        box = app.context.components["inbox"]["dream_global"]
        pending = await box.take()
        assert pending
        await call(app, "manage_agent", action="disable", agent_name="dream_global")
        assert not await box.take()
        assert json.loads((await blob(app, "remefs://agents/dream_global/control.json")).data) == {"enabled": False}
        await box.ack(pending)
        assert (await box.state())["ready"] == pending
        codex(tmp_path, "disabled")
        await call(app, "watch_codex")
        assert len((await blob(app, ABC)).data.splitlines()) == 4
    async with application(tmp_path, start="end") as app:
        box = app.context.components["inbox"]["dream_global"]
        assert not box.control.enabled
        await call(app, "manage_agent", action="enable", agent_name="dream_global")
        assert await box.take() == pending
        png = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        )
        append(
            path,
            event("user_message", turn_id="image", images=["data:image/png;base64," + base64.b64encode(png).decode()]),
            event("task_complete", turn_id="image", last_agent_message="done"),
        )
        await call(app, "watch_codex")
        refs = await box.take()
        items = await box.read(refs)
        assert [item["ranges"] for item in items] == [[[1, 2]], [[5, 6]]]
        assert (await blob(app, items[1]["reme_view_image.path"])).data == png
        await box.ack(refs)
        await box.ack(refs)
        assert not await box.take()


@pytest.mark.parametrize("backend", ["local", "sqlite"])
async def test_disable_cancels_work_and_keeps_the_queue(tmp_path, backend):
    codex(tmp_path, "one")
    async with application(tmp_path, backend=backend) as app:
        await call(app, "watch_codex")
        box = app.context.components["inbox"]["auto_memory"]
        wrapper = app.context.components["agent_wrapper"]["default"]
        started = asyncio.Event()
        original = await box.state()

        async def paused(query, **options):
            started.set()
            await asyncio.Event().wait()

        wrapper.reply = paused
        job = asyncio.create_task(call(app, "run_auto_memory"))
        await asyncio.wait_for(started.wait(), timeout=5)
        assert await box.state() == original
        await call(app, "manage_agent", action="disable", agent_name="auto_memory")
        assert (await job)["status"] == "disabled"
        assert await box.state() == original
        assert (await call(app, "run_auto_memory"))["status"] == "skipped"
        codex(tmp_path, "late")
        await call(app, "manage_agent", action="enable", agent_name="auto_memory")
        await call(app, "watch_codex")
        assert [item["turn_id"] for item in await box.take()] == ["one", "late"]

        async def complete(query, **options):
            await inputs(app, options)
            return {"status": "completed"}

        wrapper.reply = complete
        assert (await call(app, "run_auto_memory"))["status"] == "completed"
        state = await box.state()
        assert not state["ready"] and list(state["acked"].values()) == [[[1, 4]]]


async def test_project_progress_keeps_gaps_until_the_other_directory_finishes(tmp_path):
    codex(tmp_path, "first", "/work/ReMe2")
    codex(tmp_path, "middle", "/work/Axon2")
    codex(tmp_path, "last", "/work/ReMe2")
    async with application(tmp_path) as app:
        await call(app, "watch_codex")
        box = app.context.components["inbox"][PROJECT]
        match = app.context.components["context_agent"][PROJECT].match_project
        await box.ack(await box.take(match_project=match))
        state = await box.state()
        assert list(state["acked"].values()) == [[[1, 2], [5, 6]]]
        assert [turn["turn_id"] for turn in state["ready"]] == ["middle"]
        await box.ack(await box.take(match_project=match))
        assert list((await box.state())["acked"].values()) == [[[1, 6]]]


async def test_codex_matches_projections_by_id_then_content_and_occurrence(tmp_path):
    path = codex(tmp_path, "a", complete=False)

    def projection(text, identity=None, *, completed=False):
        item = {"id": identity, "phase": "commentary", "content": [{"type": "text", "text": text}]}
        if completed:
            return event("item_completed", item={"type": "AgentMessage", **item})
        return {"type": "response_item", "payload": {"type": "message", "role": "assistant", **item}}

    append(path, projection("check"), projection("same", "a1"), projection("again"), projection("again"))
    async with application(tmp_path) as app:
        await call(app, "watch_codex")
    append(
        path,
        projection("found", completed=True),
        projection("check", "a2", completed=True),
        projection("check", "a2", completed=True),
        projection("same", "a3", completed=True),
        projection("same", "a1", completed=True),
        projection("again", completed=True),
        projection("again", completed=True),
        event("task_complete", last_agent_message="done"),
    )
    async with application(tmp_path) as app:
        await call(app, "watch_codex")
        rows = [json.loads(line) for line in (await blob(app, ABC)).data.splitlines()]
        assert [r["content"][0]["text"] for r in rows] == [
            "question a",
            "check",
            "same",
            "again",
            "again",
            "found",
            "same",
            "done",
        ]
        assert [r["message_id"] for r in rows if r["content"][0]["text"] == "same"] == ["a1", "a3"]


async def test_claude_interleaved_turns_follow_tool_parents_across_restart(tmp_path):
    path = tmp_path / "claude/test/abc.jsonl"

    def question(uuid, cwd):
        return {"type": "user", "uuid": uuid, "sessionId": "abc", "cwd": cwd, "message": {"content": "same"}}

    def reply(uuid, parent, mid, text, reason="end_turn", index=0):
        return {
            "type": "assistant",
            "uuid": uuid,
            "parentUuid": parent,
            "apiBlockIndex": index,
            "message": {"id": mid, "content": text, "stop_reason": reason},
        }

    append(
        path,
        question("q1", "/work/ReMe2"),
        reply("call", "q1", "m0", "checking", "tool_use"),
        {
            "type": "user",
            "uuid": "result",
            "parentUuid": "call",
            "message": {"content": [{"type": "tool_result", "content": "ignored"}]},
        },
        question("q2", "/work/Axon2"),
        reply("f1", "result", "m1", "second", None, 1),
    )
    async with application(tmp_path) as app:
        await call(app, "watch_claude")
        assert not await app.context.components["inbox"]["auto_memory"].take()
    append(
        path,
        reply("bad", "missing", "other", "unrelated"),
        reply("f2", None, "m1", "first"),
        reply("f3", "q2", "m2", "answer two"),
    )
    async with application(tmp_path) as app:
        await call(app, "watch_claude")
        raw = (await blob(app, "remefs://resource/claude_code/abc.jsonl")).data
        rows = [json.loads(line) for line in raw.splitlines()]
        assert [row["turn_id"] for row in rows] == ["q1", "q1", "q2", "q1", "q2"]
        assert [p["text"] for p in rows[3]["content"]] == ["first", "second"]
        assert [r["working_directory"] for r in rows[3:]] == ["/work/ReMe2", "/work/Axon2"]
        box = app.context.components["inbox"]["auto_memory"]
        items = await box.read(await box.take())
        assert [item["ranges"] for item in items] == [[[1, 2], [4, 4]], [[3, 3], [5, 5]]]
        text = await call(app, "shell", cmd=items[0]["reme_shell.cmd"], expected_generation=items[0]["generation"])
        assert "first" in text and "answer two" not in text


async def test_codex_excerpts_are_per_message_and_leave_native_log_intact(tmp_path):
    path = codex(tmp_path, "short", complete=False)
    head, tail = "开" * 500, "🙂" * 500
    append(
        path,
        event("task_complete", turn_id="short", last_agent_message=head + tail),
        event("user_message", turn_id="long", message=head + "x" * 70000 + tail),
        event("task_complete", turn_id="long", last_agent_message="password=" + "y" * 1500),
    )
    original = path.read_bytes()
    async with application(tmp_path) as app:
        await call(app, "watch_codex")
        rows = [json.loads(line) for line in (await blob(app, ABC)).data.splitlines()]
        assert len(rows) == 4 and path.read_bytes() == original
        assert rows[1]["content"][0]["text"] == head + tail and "omitted_chars" not in rows[1]
        assert rows[2]["content"][0]["text"] == head + "\n…[已省略 70000 个字符]…\n" + tail
        assert rows[2]["omitted_chars"] == 70000 and rows[2]["working_directory"] == "/work/ReMe2"
        assert rows[3]["content"][0]["text"] == "password=***" and "omitted_chars" not in rows[3]
        box = app.context.components["inbox"]["auto_memory"]
        items = await box.read(await box.take())
        assert [item["ranges"] for item in items] == [[[1, 2]], [[3, 4]]]


async def test_claude_excerpts_after_merging_blocks_keep_attachments(tmp_path):
    path = tmp_path / "claude/test/abc.jsonl"
    image = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    append(
        path,
        {"type": "user", "sessionId": "abc", "uuid": "q", "cwd": "/work/ReMe2", "message": {"content": "hi"}},
        {"type": "assistant", "apiBlockIndex": 0, "message": {"id": "m", "content": "开头12"}},
        {
            "type": "assistant",
            "apiBlockIndex": 1,
            "message": {
                "id": "m",
                "content": [
                    {"type": "text", "text": "忽略"},
                    {"type": "image", "source": {"type": "base64", "data": image}},
                    {"type": "text", "text": "中间"},
                ],
            },
        },
        {
            "type": "assistant",
            "apiBlockIndex": 2,
            "message": {"id": "m", "content": "34结尾", "stop_reason": "end_turn"},
        },
    )
    async with application(tmp_path, max_message_chars=7) as app:
        await call(app, "watch_claude")
        data = (await blob(app, "remefs://resource/claude_code/abc.jsonl")).data
        first, last = map(json.loads, data.splitlines())
        assert first["content"][0]["text"] == "hi"
        assert (last["message_id"], last["turn_id"], last["phase"]) == ("m", "q", "final_answer")
        assert last["omitted_chars"] == 5
        text = "".join(p.get("text", "") for p in last["content"])
        assert text == "开头12\n…[已省略 5 个字符]…\n4结尾"
        box = app.context.components["inbox"]["auto_memory"]
        (item,) = await box.read(await box.take())
        assert (await blob(app, item["reme_view_image.path"])).data == base64.b64decode(image)


async def test_large_turn_exposes_all_shell_ranges(tmp_path):
    path = codex(tmp_path, "many", complete=False)
    for i in range(25):
        append(
            path,
            event(
                "item_completed",
                item={
                    "type": "AgentMessage",
                    "phase": "commentary",
                    "content": [{"type": "Text", "text": f"{i}:" + "中" * 1200}],
                },
            ),
        )
    append(path, event("task_complete", last_agent_message="done"))
    async with application(tmp_path) as app:
        await call(app, "watch_codex")
        raw = (await blob(app, ABC)).data
        assert len(raw) > 65536
        box = app.context.components["inbox"]["auto_memory"]
        refs = await box.take()
        assert len(refs) == 1 and refs[0]["ranges"] == [[1, 27]]
        items = await box.read(refs)
        assert len(items) > 1 and {i["turn_id"] for i in items} == {"many"}
        wrapper = app.context.components["agent_wrapper"]["default"]

        async def reply(query, **options):
            args = (await wrapper._session_options(options))["injected_job_kwargs"]
            assert (await call(app, "read_inbox", **args))["items"] == items
            chunks = []
            for item in items:
                text = await call(app, "shell", cmd=item["reme_shell.cmd"], **args)
                assert len(text.encode()) <= 32768
                chunks.append(text)
            assert "".join(chunks).encode() == raw
            return {"status": "completed"}

        wrapper.reply = reply
        assert (await call(app, "run_auto_memory"))["status"] == "completed"
        assert not await box.take()


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
async def test_invalid_message_limit(tmp_path, limit):
    from reme.components.connector.harness import CodexWatcher

    with pytest.raises(ValueError, match="max_message_chars"):
        CodexWatcher(root=str(tmp_path), agent_names=[], max_message_chars=limit)


async def test_failure_replay_preserves_pending_inputs(tmp_path, monkeypatch):
    path = codex(tmp_path, "A", complete=False)
    for i in range(21):
        append(
            path,
            event(
                "item_completed",
                item={"type": "AgentMessage", "phase": "commentary", "content": [{"type": "Text", "text": str(i)}]},
            ),
        )
    append(path, event("task_complete", last_agent_message="end"))
    async with application(tmp_path) as app:
        box = app.context.components["inbox"]["dream_global"]
        deliveries = []

        async def fail(message, **kw):
            deliveries.append(message)
            raise OSError("disconnected")

        monkeypatch.setattr(box, "put", fail)
        assert not (await app.run_job("watch_codex")).success
        assert deliveries == [{"harness": "codex", "session_id": "abc", "ranges": [[1, 23]]}]
        assert not await box.take()
        first = app.context.components["inbox"]["auto_memory"]
        assert len(await first.take()) == 1
    async with application(tmp_path) as app:
        await call(app, "watch_codex")
        box = app.context.components["inbox"]["dream_global"]
        refs = await box.take()
        assert len(refs) == 1 and (await box.read(refs))[0]["ranges"] == [[1, 23]]
        assert await app.context.components["inbox"]["auto_memory"].take() == refs
        generation = refs[0]["generation"]
        with pytest.raises(ValueError, match="one complete turn"):
            await box.put({**deliveries[0], "ranges": [[1, 20]]}, generation=generation)
        await box.ack(refs)
        await box.put(deliveries[0], generation=generation)
        assert not await box.has_pending()
        assert len((await blob(app, ABC)).data.splitlines()) == 23
        wrapper = app.context.components["agent_wrapper"]["default"]

        async def reply(query, **options):
            assert "output_schema" not in options
            return {"status": status, "result": "plain text"}

        wrapper.reply = reply
        first = app.context.components["inbox"]["auto_memory"]
        for status in ("failed", "interrupted", "waiting"):
            result = await app.run_job("run_auto_memory")
            assert result.answer["status"] == status
            assert await first.take() == refs
        version = (await blob(app, OVERVIEW)).version
        status = "completed"
        assert (await call(app, "run_auto_memory"))["status"] == "completed"
        assert not await first.has_pending()
        assert (await blob(app, OVERVIEW)).version == version


async def test_message_and_reminder_roles(tmp_path):
    async with application(tmp_path) as app:
        box = app.context.components["inbox"]["news"]
        for _ in range(2):
            await box.put({"headline": "news"}, source="feed", dedup_key="42")
        refs = await box.take()
        assert await box.read(refs) == [{"headline": "news"}]
        await box.ack(refs)
        assert not await box.take()
        pa = app.context.components["inbox"]["remy"]
        add = {"dedup_key": "42", "message": {"priority": "P1", "title": "title", "content": "body"}}
        assert not (await app.run_job("manage_reminder", action="add", **add)).success
        notice = await pa.manage("add", source="news", **add)
        assert await pa.manage("add", source="news", **add) == notice
        assert await call(app, "manage_reminder", action="list") == [notice]
        with pytest.raises(PermissionError):
            await pa.manage("cancel", source="other", notice_id=notice["notice_id"])
        read = await call(app, "manage_reminder", action="mark_read", notice_id=notice["notice_id"])
        assert read["agent_read_at"] and read["delivered_at"] is read["user_read_at"] is None
        sent = await pa.record_receipt(notice["notice_id"], "delivered")
        assert sent["delivered_at"] and not sent["user_read_at"]
        assert await pa.record_receipt(notice["notice_id"], "delivered") == sent
        seen = await pa.record_receipt(notice["notice_id"], "user_read")
        assert seen["user_read_at"] and seen["agent_read_at"] == read["agent_read_at"]
        assert not (await app.run_job("manage_reminder", action="user_read", notice_id=notice["notice_id"])).success
        assert not await call(app, "manage_reminder", action="list")
        with pytest.raises(PermissionError):
            await pa.manage("cancel", source="news", notice_id=notice["notice_id"])
    async with application(tmp_path) as app:
        assert not await app.context.components["inbox"]["news"].take()


async def test_frontmatter_version_preservation_and_limits(tmp_path):
    for key in ["auto_memory_dir", "dream_global_dir"]:
        with pytest.raises(ValueError):
            ApplicationConfig(**{key: "../other"})
    async with application(tmp_path) as app:
        note = tmp_path / "out/daily/test.md"
        note.write_text("original\n")
        path = "remefs://daily/test.md"
        original = (await blob(app, path)).version

        async def update(version, value, key="memory_tags"):
            return await app.run_job("update_frontmatter", path=path, key=key, value=value, expected_version=version)

        first = await update(original, ["Hello", "hello", "multi word"])
        assert first.success, first
        assert yaml.safe_load(note.read_text().split("---")[1])["memory_tags"] == ["hello", "multi_word"]
        assert note.read_text().endswith("---\noriginal\n")
        assert not (await update(original, [])).success
        version = first.answer["version"]
        assert not (await update(version, ["1", "2", "3", "4"])).success
        assert not (await update(version, "bad", "working_directories")).success
        assert not (await update(version, "bad", "source_ranges")).success
        assert not (await update(version, ["Hello", "multi_word"])).answer["changed"]
        assert (await update(version, "summary", "description")).success
        for raw in ["---\na: 1\na: 2\n---\ntext", "---\na: [\n---\ntext", "---\nunfinished"]:
            note.write_text(raw)
            assert not (await update((await blob(app, path)).version, [])).success
            assert note.read_text() == raw


async def test_pagination_visibility_and_rebuild(tmp_path):
    async with application(tmp_path) as app:
        for n in range(21):
            folder = tmp_path / f"out/auto_memory/codex/{n:02}"
            folder.mkdir(parents=True)
            (folder / "OVERVIEW.md").write_text(
                f"---\nharness: codex\nsession_id: '{n:02}'\nresource_path: remefs://resource/codex/{n:02}.jsonl\n"
                "description: done\nworking_directories: [/work/ReMe2]\n---\n"
            )
        await call(app, "reconcile_indexes", phase="init")
        page = (await call(app, "list_context", type="session", page=2))["session"]
        assert page["total"] == 21 and page["range"] == [21, 21]
        assert (await call(app, "list_context", _allowed_paths=[]))["session"]["total"] == 0
        assert not (await app.run_job("list_context", type="global", harness="codex")).success
        assert not (await app.run_job("list_context", limit=21)).success
        (folder / "OVERVIEW.md").unlink()
        assert (await call(app, "list_context"))["session"]["total"] == 20
        index = app.context.components["context_index"]["default"]
        await index.rebuild()
        page = await call(app, "list_context", project_name="reme", _allowed_paths=["project/reme"])
        assert page["session"]["total"] == 20
        assert page["session"]["items"][0]["description"] == "done"


async def test_retention_protects_pending_and_rotates_generation(tmp_path):
    codex(tmp_path, "one")
    async with application(tmp_path) as app:
        await call(app, "watch_codex")
        agent = app.context.components["context_agent"]["auto_memory"]
        first = await agent.prepare(None)
        item = first.items[0]
        citation = {"cmd": item["reme_shell.cmd"], "expected_generation": item["generation"]}
        assert "question one" in await call(app, "shell", **citation)
        assert first.identity["source_ranges"] == {item["generation"]: [[1, 2]]}
        assert not (await app.run_job("shell", cmd=item["reme_shell.cmd"])).success
        path = tmp_path / "out/resource/codex/abc.jsonl"
        old = time() - 100 * 86400
        os.utime(path, (old, old))
        meta = path.with_suffix(".session.json")
        record = json.loads(meta.read_bytes())
        record["version"] = (await blob(app, ABC)).version
        meta.write_text(json.dumps(record))
        await call(app, "reconcile_indexes")
        assert path.is_file()
        for name in ("auto_memory", "dream_global", PROJECT):
            box = app.context.components["inbox"][name]
            await box.ack(await box.take())
        await call(app, "reconcile_indexes", phase="init")
        assert path.is_file()
        await call(app, "reconcile_indexes")
        assert not path.exists() and path.with_suffix(".cursor.json").is_file()
        expired = await app.run_job("shell", **citation)
        assert not expired.success and expired.metadata["file_system"]["error"]["code"] == "source_expired"
        for name in ("auto_memory", "dream_global", PROJECT):
            state = await app.context.components["inbox"][name].state()
            assert not state["acked"]
        codex(tmp_path, "two")
        await call(app, "watch_codex")
        new = json.loads(meta.read_bytes())["generation"]
        assert record["generation"] != new
        assert len(path.read_text().splitlines()) == 2
        second = await agent.prepare(None)
        assert second.items[0]["reme_shell.cmd"] == citation["cmd"]
        ranges = {item["generation"]: [[1, 2]], new: [[1, 2]]}
        assert second.identity["source_ranges"] == ranges
        assert yaml.safe_load((await blob(app, OVERVIEW)).data.decode().split("---")[1])["source_ranges"] == ranges
        stale = await app.run_job("shell", **citation)
        assert not stale.success and stale.metadata["file_system"]["error"]["code"] == "source_expired"
        assert "question two" not in str(stale)
        assert "question two" in await call(app, "shell", cmd=citation["cmd"], expected_generation=new)
        assert not (await app.run_job("shell", cmd=citation["cmd"])).success


async def test_activity_updates_without_rewriting_messages_or_exposing_controls(tmp_path):
    path = codex(tmp_path, "A")
    codex(tmp_path, "B", session="later")
    async with application(tmp_path) as app:
        await call(app, "watch_codex")
        await call(app, "reconcile_indexes", phase="init")
        page = await call(app, "list_context", type="session", limit=1)
        assert page["session"]["items"][0]["session_id"] == "later"
        initial = await blob(app, ABC)
        append(path, event("task_started", turn_id="pending"))
        await call(app, "watch_codex")
        await call(app, "refresh_indexes")
        assert (await blob(app, ABC)).version == initial.version
        page = await call(app, "list_context", type="session", limit=1)
        assert page["session"]["items"][0]["session_id"] == "abc"
        agent = app.context.components["context_agent"]["auto_memory"]
        first = await agent.prepare(None)
        generation = first.items[0]["generation"]
        codex(tmp_path, "C")
        await call(app, "watch_codex")
        assert (await agent.prepare(None)).identity["source_ranges"] == {generation: [[1, 4]]}
        assert "question A" in await call(app, "shell", cmd=f"sed -n '1,1p' '{ABC}'", expected_generation=generation)
        denied = await app.run_job(
            "shell", cmd=f"cat {ABC}", expected_generation=generation, _allowed_paths=["project/reme"]
        )
        assert not denied.success and denied.metadata["file_system"]["error"]["code"] == "permission_denied"
        private = f"cat {ABC} remefs://resource/codex/abc.session.json"
        assert not (await app.run_job("shell", cmd=private, expected_generation=generation)).success
        assert not (await app.run_job("manage_agent", action="disable", agent_name="remy")).success


async def test_conflicting_session_and_invalid_log_do_not_block_neighbors(tmp_path):
    original = codex(tmp_path, "original")
    async with application(tmp_path) as app:
        await call(app, "watch_codex")
        before = await blob(app, ABC)
        codex(tmp_path, "ok", session="other")
        duplicate = original.with_name("rollout-duplicate.jsonl")
        append(duplicate, {"type": "session_meta", "payload": {"id": "abc"}})
        original.with_name("rollout-invalid.jsonl").write_text("invalid\n")
        result = await app.run_job("watch_codex")
        assert not result.success and result.answer["failed_files"] == 2
        assert (await blob(app, ABC)).version == before.version
        assert b"question ok" in (await blob(app, "remefs://resource/codex/other.jsonl")).data


async def test_interrupted_append_and_restricted_source(tmp_path, monkeypatch):
    from reme.components.connector.harness import journal

    codex(tmp_path, "A")
    save = journal.save

    async def interrupt(files, path, value, previous):
        if path.name.endswith(".session.json"):
            raise OSError("interrupted after writing the transcript")
        return await save(files, path, value, previous)

    async with application(tmp_path) as app:
        monkeypatch.setattr(journal, "save", interrupt)
        assert not (await app.run_job("watch_codex")).success
        monkeypatch.setattr(journal, "save", save)
        await call(app, "watch_codex")
        assert len((await blob(app, ABC)).data.splitlines()) == 2
        box = app.context.components["inbox"]["auto_memory"]
        assert len(await box.take()) == 1
        result = await app.run_job("run_auto_memory", _allowed_paths=["auto_memory"])
        assert not result.success
        assert not (tmp_path / "out/auto_memory/codex/abc/OVERVIEW.md").exists()
        assert len(await box.take()) == 1

        raw = tmp_path / "out/resource/codex/abc.jsonl"
        raw.write_bytes(raw.read_bytes().replace(b"question", b"tampered"))
        codex(tmp_path, "B")
        assert not (await app.run_job("watch_codex")).success
        assert len(await box.take()) == 1


async def test_agent_scope_runs_private_tools_only_for_the_active_batch(tmp_path):
    from agentscope.message import ToolCallBlock
    from agentscope.model import ChatResponse, ChatUsage

    from .test_as_agent_sessions import OfflineModel

    class Reader(OfflineModel):
        async def __call__(self, **kwargs):
            actions = [
                ("reme_read_inbox", {}),
                ("reme_shell", {"cmd": f"sed -n '1,2p' {ABC}"}),
            ]
            if len(self.calls) == len(actions):
                return await super().__call__(**kwargs)
            name, arguments = actions[len(self.calls)]
            self.calls.append(kwargs)
            return ChatResponse(
                content=[ToolCallBlock(id=name, name=name, input=json.dumps(arguments))],
                is_last=True,
                usage=ChatUsage(time=0, input_tokens=1, output_tokens=1),
            )

        async def generate_structured_output(self, **kwargs):
            raise AssertionError("Context tasks use ordinary replies")

    codex(tmp_path, "A")
    async with application(tmp_path) as app:
        model = Reader()
        app.context.components["as_llm"]["default"].model = model
        await call(app, "watch_codex")
        assert (await call(app, "run_auto_memory"))["status"] == "completed"
        assert "question A" in str(model.calls[-1]["messages"])
        assert not await app.context.components["inbox"]["auto_memory"].has_pending()
        assert not (await app.run_job("read_inbox", _context_agent="auto_memory")).success


async def test_citations_reuse_only_unchanged_verified_turns(tmp_path, monkeypatch):
    from reme.components.inbox import harness

    for i in range(5):
        codex(tmp_path, str(i))
    async with application(tmp_path) as app:
        await call(app, "watch_codex")
        original = harness.transcript
        reads = []

        async def counted(*args):
            source = await original(*args)
            reads.append(source.session.key)
            return source

        monkeypatch.setattr(harness, "transcript", counted)

        async def reply(query, **options):
            args = options["injected_job_kwargs"]
            items = (await call(app, "read_inbox", **args))["items"]
            assert len(items) == 5
            initial = len(reads)
            for i, item in enumerate(items):
                text = await call(app, "shell", cmd=item["reme_shell.cmd"], **args)
                assert f"question {i}" in text
            assert len(reads) == initial
            cmd = items[0]["reme_shell.cmd"]
            assert not (await app.run_job("shell", cmd=cmd, expected_generation="expired", **args)).success
            codex(tmp_path, "other")
            await call(app, "watch_codex")
            text = await call(app, "shell", cmd=cmd, **args)
            assert "question 0" in text and "other" not in text
            assert len(reads) == initial + 1
            (tmp_path / "out/resource/codex/abc.jsonl").write_text("changed")
            assert not (await app.run_job("shell", cmd=cmd, **args)).success
            return {"status": "completed"}

        app.context.components["agent_wrapper"]["default"].reply = reply
        assert (await call(app, "run_auto_memory"))["status"] == "completed"
        assert await app.context.components["inbox"]["auto_memory"].has_pending()


async def test_context_index_only_remaps_changed_sessions(tmp_path, monkeypatch):
    from unittest.mock import Mock

    for i in range(3):
        codex(tmp_path, str(i), session=str(i))
    async with application(tmp_path) as app:
        await call(app, "watch_codex")
        await call(app, "reconcile_indexes", phase="init")
        agent = app.context.components["context_agent"][PROJECT]
        match = Mock(wraps=agent.project_names)
        monkeypatch.setattr(agent, "project_names", match)
        page = (await call(app, "list_context", project_name="reme", limit=1))["session"]
        assert page["total"] == 3
        page["items"][0]["project_names"].clear()
        assert not match.called
        codex(tmp_path, "later", cwd="/work/Axon2", session="2")
        await call(app, "watch_codex")
        await call(app, "refresh_indexes")
        assert match.call_count == 1
        result = (await call(app, "list_context", project_name="axon"))["session"]
        assert result["total"] == 1
        assert result["items"][0]["project_names"] == ["reme", "axon"]
        assert match.call_count == 1
        settings = app.config.components["context_agent"][PROJECT].model_dump()
        await app.replace_component("context_agent", PROJECT, config={**settings, "projects": {"new": ["/work/Axon2"]}})
        assert (await call(app, "list_context", project_name="new"))["session"]["total"] == 1
        assert (await call(app, "list_context", project_name="reme"))["session"]["total"] == 0


@pytest.mark.parametrize("backend", ["local", "sqlite"])
async def test_preset_directories_follow_overrides_and_keep_explicit_grants(tmp_path, backend):
    codex(tmp_path, "one")
    config = resolve_app_config(
        config="studio",
        workspace_dir=str(tmp_path / "out"),
        log_config=False,
        log_to_console=False,
        log_to_file=False,
        daily_dir="notes/today",
        digest_dir="notes/wiki",
        project_dir="repos",
        resource_dir="raw",
        auto_memory_dir="handoffs",
        dream_global_dir="preferences",
        components={"connector": {"local_codex": {"root": str(tmp_path / "codex"), "start_at": "beginning"}}},
    )
    config["components"]["storage"]["local"] = {"backend": backend}
    config["jobs"]["apply_patch"]["steps"][0].update(read_paths=["remefs://daily"], write_paths=[])
    app = Application(**config)
    app.context.schedule_cron = False
    async with app:
        doc = "remefs://notes/today/test.md"
        await call(app, "write", path=doc, content="kingfisher")
        assert "kingfisher" in await call(app, "shell", cmd=f"cat {doc}")
        assert (await call(app, "read", path=doc))["content"] == "kingfisher"
        assert not (await app.run_job("write", path="remefs://handoffs/a.md", content="no")).success
        assert not (await app.run_job("shell", cmd="ls remefs://raw")).success
        assert not (
            await app.run_job(
                "apply_patch", patch="*** Begin Patch\n*** Delete File: notes/today/test.md\n*** End Patch"
            )
        ).success
        await call(app, "watch_codex")
        agent = app.context.components["context_agent"]["auto_memory"]
        run = await agent.prepare(None)
        assert str(run.path) == "remefs://handoffs/codex/abc/OVERVIEW.md"
        item = run.items[0]
        assert item["resource_path"] == "remefs://raw/codex/abc.jsonl"
        assert "question" in await call(
            app, "shell", cmd=item["reme_shell.cmd"], expected_generation=item["generation"]
        )
        await call(app, "reconcile_indexes", phase="init")
        assert doc in await call(app, "search", query="kingfisher")
        assert (await call(app, "list_context", session_id="abc"))["session"]["total"] == 1


@pytest.mark.parametrize("retry_cleanup", [True, False])
async def test_interrupted_retirement_does_not_block_new_turns(tmp_path, monkeypatch, retry_cleanup):
    from reme.components.file_system.runtime.files import ScopedFileOps

    codex(tmp_path, "old")
    async with application(tmp_path) as app:
        await call(app, "watch_codex")
        for name in ("auto_memory", "dream_global", PROJECT):
            inbox = app.context.components["inbox"][name]
            await inbox.ack(await inbox.take())

        path = tmp_path / "out/resource/codex/abc.jsonl"
        old = time() - 100 * 86400
        os.utime(path, (old, old))
        meta = path.with_suffix(".session.json")
        record = json.loads(meta.read_bytes())
        record["version"] = (await blob(app, ABC)).version
        meta.write_text(json.dumps(record))

        async def interrupt(*args, **kwargs):
            raise OSError("interrupted after marking the old generation expired")

        with monkeypatch.context() as patch:
            patch.setattr(ScopedFileOps, "unlink", interrupt)
            assert not (await app.run_job("reconcile_indexes")).success
        assert path.exists()
    async with application(tmp_path) as app:
        if retry_cleanup:
            await call(app, "reconcile_indexes")
            assert not path.exists()
        codex(tmp_path, "new")
        await call(app, "watch_codex")
        turns = await app.context.components["inbox"]["auto_memory"].take()
        assert len(turns) == 1 and turns[0]["turn_id"] == "new"
        assert turns[0]["generation"] != record["generation"] and turns[0]["ranges"] == [[1, 2]]
        assert "question old" not in path.read_text()


async def test_scoped_watch_requires_access_before_polling_native_logs(tmp_path, monkeypatch):
    codex(tmp_path, "first")
    async with application(tmp_path) as app:
        await call(app, "watch_codex")
        watcher = app.context.components["connector"]["local_codex"]
        polled = []

        async def unexpected_poll(operation):
            polled.append(operation)
            raise RuntimeError("access must be checked before a poll")

        monkeypatch.setattr(watcher, "_read_native", unexpected_poll)
        assert not (await app.run_job("watch_codex", _allowed_paths=[])).success
        assert not polled


async def test_coarse_version_cannot_hide_rewritten_transcript(tmp_path, monkeypatch):
    codex(tmp_path, "one")
    async with application(tmp_path) as app:
        await call(app, "watch_codex")
        agent = app.context.components["context_agent"]["auto_memory"]
        item = (await agent.prepare(None)).items[0]
        monkeypatch.setattr(agent.file_system.storage, "coarse_file_versions", True)
        path = tmp_path / "out/resource/codex/abc.jsonl"
        path.write_bytes(path.read_bytes().replace(b"question one", b"question two"))
        meta = path.with_suffix(".session.json")
        # Emulate a backend reporting an unchanged version for a same-size rewrite.
        record = json.loads(meta.read_bytes())
        record["version"] = (await blob(app, ABC)).version
        meta.write_text(json.dumps(record))
        result = await app.run_job("shell", cmd=item["reme_shell.cmd"], expected_generation=item["generation"])
        assert not result.success and result.metadata["file_system"]["error"]["code"] == "source_expired"
        with pytest.raises(ValueError, match="changed"):
            await agent.prepare(None)
        codex(tmp_path, "three")
        assert not (await app.run_job("watch_codex")).success
        assert "question three" not in path.read_text()


async def test_delayed_tool_cannot_join_the_next_batch(tmp_path):
    async with application(tmp_path) as app:
        previous = {}

        async def reply(query, **options):
            if previous:
                assert not (await app.run_job("read_inbox", **previous)).success
            assert not (await app.run_job("read_inbox", _context_agent="auto_memory")).success
            previous.update(options["injected_job_kwargs"])
            items = (await call(app, "read_inbox", **previous))["items"]
            assert [item["turn_id"] for item in items] == [turn]
            return {"status": "completed"}

        app.context.components["agent_wrapper"]["default"].reply = reply
        for turn in ("first", "second"):
            codex(tmp_path, turn)
            await call(app, "watch_codex")
            assert (await call(app, "run_auto_memory"))["status"] == "completed"
            assert not (await app.run_job("read_inbox", **previous)).success

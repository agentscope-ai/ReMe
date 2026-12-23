"""Verify native turn boundaries and deliveries across polling and restarts."""

import json

import pytest


def append(path, *events):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        for event in events:
            stream.write(json.dumps(event) + "\n")


async def watch(app, job):
    result = await app.run_job(job)
    assert result.success and not result.answer["failed_files"], result.answer
    state = await app.context.components["inbox"]["auto_memory"].state()
    return [(r["item"]["turn_id"], r["item"]["ranges"]) for r in state.get("ready", [])]


def codex_event(kind, **data):
    return {"type": "event_msg", "payload": dict(type=kind, turn_id="turn", **data)}


def codex_item(kind, identity, text, **options):
    item = dict(type=kind, id=identity, content=[dict(type="text", text=text)], **options)
    return codex_event("item_completed", item=item)


def codex_user(identity):
    return {
        "type": "response_item",
        "payload": dict(type="message", role="user", id=identity, content=[dict(type="input_text", text="go")]),
    }


@pytest.mark.asyncio
async def test_codex_user_role_excludes_only_marked_automatic_context(make_app, tmp_path):
    path = tmp_path / "codex/2026/01/02/rollout-abc.jsonl"
    options = {"connector": {"local_codex": {"start_at": "beginning"}}}

    def marked(identity, kinds, texts):
        record = codex_user(identity)
        record["payload"].update(
            content=[dict(type="input_text", text=text) for text in texts],
            internal_chat_message_metadata_passthrough={"content_item_kinds": kinds},
        )
        return record

    doc = "agents_md.instructions"
    env = "environments.environment_context"
    literal = "# AGENTS.md instructions for my example"
    append(
        path,
        {"type": "session_meta", "payload": {"id": "abc"}},
        codex_event("task_started"),
        marked("init", [doc, env], ["global and project rules", "cwd"]),
        marked("update", [env], ["new cwd"]),
        codex_event("task_complete", last_agent_message="not a user turn"),
    )
    async with make_app("default", components=options) as app:
        assert await watch(app, "watch_codex") == []
        append(
            path,
            codex_event("task_started"),
            marked("mixed", [doc, "user.text", env], ["rules", literal, "cwd"]),
            codex_item("UserMessage", "native", literal),
            marked("unknown", ["future.kind"], ["keep"]),
            codex_user("legacy"),
            codex_event("task_complete", last_agent_message="done"),
        )
        assert await watch(app, "watch_codex") == [("turn", [[1, 4]])]
        transcript = tmp_path / "workspace/resource/codex/abc.jsonl"
        rows = [json.loads(line) for line in transcript.read_text().splitlines()]
        assert [row["content"][0]["text"] for row in rows] == [literal, "keep", "go", "done"]


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["answer", "follow_up", "fallback", "abort"])
async def test_codex_async_question_keeps_turn_open(make_app, tmp_path, end):
    path = tmp_path / "codex/2026/01/02/rollout-abc.jsonl"
    options = {"connector": {"local_codex": {"start_at": "beginning"}}}
    append(path, {"type": "session_meta", "payload": {"id": "abc"}}, codex_event("task_started"), codex_user("msg1"))
    async with make_app("default", components=options) as app:
        assert await watch(app, "watch_codex") == []
        append(
            path,
            codex_item("UserMessage", "uuid1", "go"),
            codex_event("user_message", message="go"),
            codex_item("AgentMessage", "call1", "continue?", phase="final_answer", delivery="async"),
        )
        assert await watch(app, "watch_codex") == []

    async with make_app("default", components=options) as app:
        expected = ["go", "continue?"]
        if end == "follow_up":
            # Second genuine occurrence, with event and response copies in reverse order.
            append(path, codex_item("UserMessage", "uuid2", "go"), codex_user("msg2"), codex_user("msg2"))
            expected.append("go")
        if end == "abort":
            append(path, codex_event("turn_aborted"))
        if end != "fallback":
            append(path, codex_item("AgentMessage", "msg3", "done", phase="final_answer"))
        append(path, codex_event("task_complete", last_agent_message="done"))
        if end != "abort":
            expected.append("done")
        ready = [] if end == "abort" else [("turn", [[1, len(expected)]])]
        assert await watch(app, "watch_codex") == ready
        assert await watch(app, "watch_codex") == ready
        rows = [json.loads(line) for line in (tmp_path / "workspace/resource/codex/abc.jsonl").read_text().splitlines()]
        assert [row["content"][0]["text"] for row in rows] == expected
        assert rows[1]["phase"] == "commentary"


def claude(kind, uuid, parent, text, *, reason=None, reply=None, **options):
    msg = dict(content=text, stop_reason=reason, id=reply)
    return dict(type=kind, sessionId="abc", uuid=uuid, parentUuid=parent, message=msg, **options)


@pytest.mark.asyncio
async def test_claude_notifications_preserve_only_explicit_links_across_restart(make_app, tmp_path):
    path = tmp_path / "claude/project/abc.jsonl"
    options = {"connector": {"local_claude": {"start_at": "beginning"}}}
    append(
        path,
        claude("user", "u1", None, "run tests", cwd="/work/project"),
        claude("assistant", "call", "u1", [{"type": "tool_use"}], reason="tool_use"),
        claude("user", "result", "call", [{"type": "tool_result"}]),
        # An unrelated notification must not close the only open turn.
        claude("user", "other", None, "other task", turnOrigin="task_notification"),
        claude("assistant", "reply", "other", "unrelated", reason="end_turn"),
        claude("user", "local", "result", "command", rowSource="local"),
        claude("user", "notice", "local", "task finished", origin={"kind": "task-notification"}, cwd="/tmp"),
    )
    async with make_app("default", components=options) as app:
        assert await watch(app, "watch_claude") == []

    async with make_app("default", components=options) as app:
        append(path, claude("assistant", "answer", "notice", "all passed", reason="end_turn"))
        assert await watch(app, "watch_claude") == [("u1", [[1, 2]])]
        root = tmp_path / "workspace/resource/claude_code"
        rows = [json.loads(line) for line in (root / "abc.jsonl").read_text().splitlines()]
        assert [row["content"][0]["text"] for row in rows] == ["run tests", "all passed"]
        assert all(row["working_directory"] == "/work/project" for row in rows)
        assert not json.loads((root / "abc.session.json").read_text())["parser"]["open_turns"]


@pytest.mark.asyncio
async def test_claude_queued_followup_stays_with_its_parent_across_restart(make_app, tmp_path):
    path = tmp_path / "claude/project/abc.jsonl"
    options = {"connector": {"local_claude": {"start_at": "beginning"}}}
    queued = claude("user", "u3", "result", "again", promptSource="queued")
    append(
        path,
        claude("user", "cmd", None, "<command-name>/x</command-name><command-message>x</command-message>"),
        claude("user", "local", None, "local", rowSource="local"),
        claude("user", "task", None, "notification", origin={"kind": "task-notification"}),
        claude("assistant", "reply", "task", "task finished", reason="end_turn"),
        claude("user", "u1", None, "again"),
        claude("assistant", "start", "u1", "checking", reply="tool", apiBlockIndex=0),
        claude("assistant", "call", "start", [{"type": "tool_use"}], reply="tool", reason="tool_use"),
        claude("user", "result", "call", [{"type": "tool_result"}]),
        claude("user", "u2", None, "other"),
        queued,
        queued,
    )
    async with make_app("default", components=options) as app:
        assert await watch(app, "watch_claude") == []
    async with make_app("default", components=options) as app:
        append(
            path,
            claude("assistant", "side", "u3", "hidden", isSidechain=True, reason="end_turn"),
            claude("assistant", "a2", "u2", "other done", reason="end_turn"),
            claude("assistant", "a1", "u3", "done", reason="end_turn"),
        )
        ready = [("u1", [[1, 2], [4, 4], [6, 6]]), ("u2", [[3, 3], [5, 5]])]
        assert sorted(await watch(app, "watch_claude")) == ready
        assert sorted(await watch(app, "watch_claude")) == ready
        root = tmp_path / "workspace/resource/claude_code"
        rows = [json.loads(line) for line in (root / "abc.jsonl").read_text().splitlines()]
        assert [row["content"][0]["text"] for row in rows] == [
            "again",
            "checking",
            "other",
            "again",
            "other done",
            "done",
        ]
        assert rows[1]["phase"] == "commentary"
        assert not json.loads((root / "abc.session.json").read_text())["parser"]["open_turns"]

"""Verify native turn boundaries and deliveries across polling and restarts."""

import json
import os

import pytest
from native_cases import connector_components, invoke, restart, storage_components

from reme.plugins.context.components.connector.harness.base import InvalidRecord, decode_event
from reme.plugins.context.components.connector.harness import BaseJsonlWatcher
from reme.plugins.context.components.connector.harness.codex import CodexWatcher, duplicate
from reme.plugins.context.components.resource_store.harness import cleanup

PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="


def limit_reader(monkeypatch, size, **limits):
    """Force the native reader to paginate short test logs."""
    from reme_engine import RemeJsonlWatcher

    def open_reader(self):
        return RemeJsonlWatcher(
            self.root, pattern=self.pattern, limits={"max_scan_bytes": size, "max_record_bytes": size, **limits}
        )

    monkeypatch.setattr(BaseJsonlWatcher, "open_reader", open_reader)


def append(path, *events):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        for event in events:
            stream.write(json.dumps(event) + "\n")


async def watch(app, job):
    result = await invoke(app, job)
    assert result.success and not result.answer["failed_files"], result.answer
    state = await (await app.component("context_agent", "auto_memory")).inbox.state()
    return [(r["item"]["turn_id"], r["item"]["ranges"]) for r in state.get("ready", [])]


def codex_event(kind, **data):
    return {"type": "event_msg", "payload": dict(type=kind, turn_id="turn", **data)}


def codex_item(kind, identity, text, **options):
    item = dict(type=kind, id=identity, content=[dict(type="text", text=text)], **options)
    return codex_event("item_completed", item=item)


def codex_user(identity, *texts, kinds=None):
    content = [dict(type="input_text", text=text) for text in texts or ("go",)]
    payload = dict(type="message", role="user", id=identity, content=content)
    if kinds is not None:
        payload["internal_chat_message_metadata_passthrough"] = {"content_item_kinds": kinds}
    return {"type": "response_item", "payload": payload}


@pytest.mark.parametrize("split_at", ["header", "final"])
@pytest.mark.parametrize("subagent", [False, True])
async def test_codex_partial_utf8_waits_for_complete_record(make_app, tmp_path, split_at, subagent):
    path = tmp_path / "codex/2026/01/02/rollout-abc.jsonl"
    path.parent.mkdir(parents=True)
    header = {"type": "session_meta", "payload": {"id": "abc", "cwd": "/work/回顾"}}
    if subagent:
        header["payload"]["source"] = {"subagent": {"parent": "parent"}}
    events = [
        header,
        codex_event("task_started"),
        codex_user("user"),
        codex_event("task_complete", last_agent_message="回答"),
    ]
    lines = [json.dumps(event, ensure_ascii=False).encode() for event in events]
    index = 0 if split_at == "header" else len(lines) - 1
    line = lines[index]
    split = line.index("回".encode()) + 1
    prefix = b"".join(record + b"\n" for record in lines[:index])
    path.write_bytes(prefix + line[:split])
    async with make_app("default", components=connector_components("codex", start_at="beginning")) as app:
        assert await watch(app, "watch_codex") == []
        with path.open("ab") as stream:
            stream.write(line[split:])
        # A valid JSON value without its terminating LF is still uncommitted.
        assert await watch(app, "watch_codex") == []
        assert await watch(app, "watch_codex") == []
        with path.open("ab") as stream:
            stream.write(b"\n" + b"".join(record + b"\n" for record in lines[index + 1 :]))
        expected = [] if subagent else [("turn", [[1, 2]])]
        assert await watch(app, "watch_codex") == expected
        assert await watch(app, "watch_codex") == expected
        if not subagent:
            transcript = tmp_path / "workspace/resource/codex/abc/messages.jsonl"
            rows = [json.loads(row) for row in transcript.read_text(encoding="utf-8").splitlines()]
            assert [row["content"][0]["text"] for row in rows] == ["go", "回答"]


async def test_codex_corrupt_utf8_recovers_after_repair(make_app, tmp_path):
    path = tmp_path / "codex/2026/01/02/rollout-abc.jsonl"
    append(path, {"type": "session_meta", "payload": {"id": "abc"}}, codex_event("task_started"), codex_user("user"))
    prefix = path.read_bytes()
    final = json.dumps(codex_event("task_complete", last_agent_message="done")).encode() + b"\n"
    path.write_bytes(prefix + final.replace(b"done", b"\xffone"))
    async with make_app("default", components=connector_components("codex", start_at="beginning")) as app:
        result = await invoke(app, "watch_codex")
        assert result.metadata["collection"]["failed_files"] == 1
        assert not (await (await app.component("context_agent", "auto_memory")).inbox.state()).get("ready")
        path.write_bytes(prefix + final)
        assert await watch(app, "watch_codex") == [("turn", [[1, 2]])]


async def test_codex_user_role_excludes_only_marked_automatic_context(make_app, tmp_path):
    path = tmp_path / "codex/2026/01/02/rollout-abc.jsonl"

    doc = "agents_md.instructions"
    env = "environments.environment_context"
    literal = "# AGENTS.md instructions for my example"
    append(
        path,
        {"type": "session_meta", "payload": {"id": "abc"}},
        codex_event("task_started"),
        codex_user("init", "global and project rules", "cwd", kinds=[doc, env]),
        codex_user("update", "new cwd", kinds=[env]),
        codex_event("task_complete", last_agent_message="not a user turn"),
    )
    async with make_app("default", components=connector_components("codex", start_at="beginning")) as app:
        assert await watch(app, "watch_codex") == []
        append(
            path,
            codex_event("task_started"),
            codex_user("mixed", "rules", literal, "cwd", kinds=[doc, "user.text", env]),
            codex_item("UserMessage", "native", literal),
            codex_user("unknown", "keep", kinds=["future.kind"]),
            codex_user("legacy"),
            codex_event("task_complete", last_agent_message="done"),
        )
        assert await watch(app, "watch_codex") == [("turn", [[1, 4]])]
        transcript = tmp_path / "workspace/resource/codex/abc/messages.jsonl"
        rows = [json.loads(line) for line in transcript.read_text().splitlines()]
        assert [row["content"][0]["text"] for row in rows] == [literal, "keep", "go", "done"]


@pytest.mark.parametrize("end", ["answer", "follow_up", "fallback", "abort"])
async def test_codex_async_question_keeps_turn_open(make_app, tmp_path, end):
    path = tmp_path / "codex/2026/01/02/rollout-abc.jsonl"
    append(path, {"type": "session_meta", "payload": {"id": "abc"}}, codex_event("task_started"), codex_user("msg1"))
    async with make_app("default", components=connector_components("codex", start_at="beginning")) as app:
        assert await watch(app, "watch_codex") == []
        append(
            path,
            codex_item("UserMessage", "uuid1", "go"),
            codex_event("user_message", message="go"),
            codex_item("AgentMessage", "call1", "continue?", phase="final_answer", delivery="async"),
        )
        assert await watch(app, "watch_codex") == []

    async with restart(app) as app:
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
        rows = [
            json.loads(line)
            for line in (tmp_path / "workspace/resource/codex/abc/messages.jsonl").read_text().splitlines()
        ]
        assert [row["content"][0]["text"] for row in rows] == expected
        assert rows[1]["phase"] == "commentary"


async def test_codex_skill_text_is_hidden_without_changing_replay_identity(make_app, tmp_path):
    path = tmp_path / "codex/2026/01/02/rollout-abc.jsonl"
    skill = "skills.selected_skill_instructions"

    append(
        path,
        {"type": "session_meta", "payload": {"id": "abc"}},
        codex_event("task_started"),
        codex_user("request"),
        codex_user("injected", "hidden instructions", kinds=[skill]),
        codex_user("both", "hidden example", "keep this", kinds=[skill, "user.text"]),
        codex_user("typed", "same instructions", kinds=["user.text"]),
        codex_user("unknown", "same instructions", kinds=[skill, "user.text"]),
        codex_event("task_complete", last_agent_message="done"),
    )
    transcript = tmp_path / "workspace/resource/codex/abc/messages.jsonl"
    async with make_app("default", components=connector_components("codex", start_at="beginning")) as app:
        expected = [("turn", [[1, 5]])]
        assert await watch(app, "watch_codex") == expected
        saved = transcript.read_bytes()
        rows = [json.loads(line) for line in saved.splitlines()]
        assert [p["text"] for row in rows for p in row["content"]] == [
            "go",
            "keep this",
            "same instructions",
            "same instructions",
            "done",
        ]
        assert rows[-1]["message_id"] == "turn:6"
        assert b"hidden" not in saved
    replacement = path.with_suffix(".tmp")
    replacement.write_bytes(path.read_bytes())
    replacement.replace(path)
    async with restart(app) as app:
        assert await watch(app, "watch_codex") == expected
        assert transcript.read_bytes() == saved


async def test_codex_subagent_notification_preserves_reply_without_a_new_request(make_app, tmp_path):
    path = tmp_path / "codex/2026/01/02/rollout-abc.jsonl"
    transcript = tmp_path / "workspace/resource/codex/abc/messages.jsonl"
    notice = "multi_agent.subagent_notification"
    literal = "automatic child completion"
    append(
        path,
        {"type": "session_meta", "payload": {"id": "abc"}},
        codex_event("task_started"),
        codex_user("request"),
        codex_event("task_complete", last_agent_message="initial answer"),
    )
    async with make_app("default", components=connector_components("codex", start_at="beginning")) as app:
        assert await watch(app, "watch_codex") == [("turn", [[1, 2]])]
        box = (await app.component("context_agent", "auto_memory")).inbox
        await box.ack((await box.state())["ready"])
        append(path, codex_user("child", literal, kinds=[notice]))
        assert await watch(app, "watch_codex") == []

    async with restart(app) as app:
        append(path, codex_event("task_complete", last_agent_message="final answer"))
        assert await watch(app, "watch_codex") == []
        saved = transcript.read_bytes()
        rows = [json.loads(line) for line in saved.splitlines()]
        assert [(row["role"], row["content"][0]["text"]) for row in rows] == [
            ("user", "go"),
            ("assistant", "initial answer"),
            ("assistant", "final answer"),
        ]
        assert rows[-1]["turn_id"] == "turn" and rows[-1]["message_id"] == "turn:4"
        pending = await (await app.component("context_agent", "auto_dream")).inbox.state()
        assert [ref["item"]["ranges"] for ref in pending["ready"]] == [[[1, 2]]]

        replacement = path.with_suffix(".tmp")
        replacement.write_bytes(path.read_bytes())
        replacement.replace(path)
        assert await watch(app, "watch_codex") == []
        assert transcript.read_bytes() == saved

        # Keep progress in the transcript, but deliver only the user's follow-up and its answer.
        append(
            path,
            codex_user("child-2", "done", kinds=[notice]),
            codex_item("AgentMessage", "progress", "checking", phase="commentary"),
            codex_user("mixed", "hidden", literal, kinds=[notice, "user.text"]),
            codex_event("user_message", message=literal),
            codex_event("task_complete", last_agent_message="next answer"),
        )
        assert await watch(app, "watch_codex") == [("turn", [[5, 6]])]
        pending = await (await app.component("context_agent", "auto_dream")).inbox.state()
        assert [ref["item"]["ranges"] for ref in pending["ready"]] == [[[1, 2]], [[5, 6]]]
        progress, question, answer = map(json.loads, transcript.read_bytes().splitlines()[3:])
        assert progress["content"][0]["text"] == "checking"
        assert question["content"] == [{"type": "text", "text": literal}]
        assert answer["content"][0]["text"] == "next answer"


async def test_codex_skill_replay_preserves_already_saved_reply_and_pending_ranges(make_app, tmp_path):
    path = tmp_path / "codex/2026/01/02/rollout-abc.jsonl"
    instructions = codex_user("skill", "skill body")
    events = [
        {"type": "session_meta", "payload": {"id": "abc"}},
        codex_event("task_started"),
        codex_user("request"),
        instructions,
        codex_event("task_complete", last_agent_message="old reply"),
    ]
    # The existing transcript included the Skill. A reset must still match its
    # fingerprint when the producer labels the block on the next export.
    append(path, *events)
    transcript = tmp_path / "workspace/resource/codex/abc/messages.jsonl"
    async with make_app("default", components=connector_components("codex", start_at="beginning")) as app:
        assert await watch(app, "watch_codex") == [("turn", [[1, 3]])]
        before = transcript.read_bytes()
    instructions["payload"]["internal_chat_message_metadata_passthrough"] = {
        "content_item_kinds": ["skills.selected_skill_instructions"]
    }
    replacement = path.with_suffix(".tmp")
    append(
        replacement,
        *events,
        {"type": "event_msg", "payload": {"type": "user_message", "turn_id": "next", "message": "more"}},
        {"type": "event_msg", "payload": {"type": "task_complete", "turn_id": "next", "last_agent_message": "ok"}},
    )
    replacement.replace(path)
    async with restart(app) as app:
        assert await watch(app, "watch_codex") == [("turn", [[1, 3]]), ("next", [[4, 5]])]
        assert transcript.read_bytes().startswith(before)
        assert transcript.read_bytes().count(b"old reply") == 1


def claude(kind, uuid, parent, text, *, reason=None, reply=None, **options):
    msg = dict(content=text, stop_reason=reason, id=reply)
    return dict(type=kind, sessionId="abc", uuid=uuid, parentUuid=parent, message=msg, **options)


@pytest.mark.parametrize(
    "text", ["status", "<command-name>/reme-cli</command-name><command-args>status</command-args>"]
)
async def test_claude_sdk_cli_keeps_request_but_not_skill_or_task_notifications(make_app, tmp_path, text):
    path = tmp_path / "claude/project/abc.jsonl"
    sdk = dict(rowSource="local", entrypoint="sdk-cli", turnOrigin="sdk", promptId="p", turnPromptId="p")
    append(
        path,
        claude("user", "task", None, "ignore", origin={"kind": "task-notification"}, **sdk),
        claude("user", "local", None, "ignore", **{**sdk, "turnPromptId": "other"}),
        claude("user", "u", None, text, **sdk),
        claude("user", "meta", "u", "skill instructions", isMeta=True, turnCompanion=True, rowSource="local"),
        claude("attachment", "extra", "meta", ""),
        claude("assistant", "a", "extra", "done", reason="end_turn"),
    )
    async with make_app("default", components=connector_components("claude", start_at="beginning")) as app:
        assert await watch(app, "watch_claude") == [("u", [[1, 2]])]
        path = tmp_path / "workspace/resource/claude_code/abc/messages.jsonl"
        rows = path.read_text(encoding="utf-8").splitlines()
        assert [json.loads(row)["content"][0]["text"] for row in rows] == [text, "done"]
        assert json.loads(rows[0])["turn_origin"] == "sdk"


async def test_claude_notifications_preserve_only_explicit_links_across_restart(make_app, tmp_path):
    path = tmp_path / "claude/project/abc.jsonl"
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
    async with make_app("default", components=connector_components("claude", start_at="beginning")) as app:
        assert await watch(app, "watch_claude") == []

    async with restart(app) as app:
        append(path, claude("assistant", "answer", "notice", "all passed", reason="end_turn"))
        assert await watch(app, "watch_claude") == [("u1", [[1, 2]])]
        root = tmp_path / "workspace/resource/claude_code"
        rows = [json.loads(line) for line in (root / "abc/messages.jsonl").read_text().splitlines()]
        assert [row["content"][0]["text"] for row in rows] == ["run tests", "all passed"]
        assert all(row["working_directory"] == "/work/project" for row in rows)
        assert not json.loads((root / "abc/cursor.json").read_text())["parser"]["open_turns"]


@pytest.mark.parametrize("source", [{}, {"rowSource": "local", "origin": {"kind": "human"}}])
async def test_claude_keeps_user_text_that_looks_like_a_command(make_app, tmp_path, source):
    path = tmp_path / "claude/project/abc.jsonl"
    literal = "<command-name>/x</command-name><command-message>x</command-message>"
    append(
        path,
        claude("user", "cmd", None, literal, rowSource="local"),
        claude("user", "u1", None, literal, **source),
        claude("assistant", "a1", "u1", "explained", reason="end_turn"),
    )
    async with make_app("default", components=connector_components("claude", start_at="beginning")) as app:
        assert await watch(app, "watch_claude") == [("u1", [[1, 2]])]
        transcript = tmp_path / "workspace/resource/claude_code/abc/messages.jsonl"
        rows = [json.loads(line) for line in transcript.read_text(encoding="utf-8").splitlines()]
        assert [row["content"][0]["text"] for row in rows] == [literal, "explained"]


async def test_claude_queued_followup_stays_with_its_parent_across_restart(make_app, tmp_path):
    path = tmp_path / "claude/project/abc.jsonl"
    queued = claude("user", "u3", "result", "again", promptSource="queued")
    append(
        path,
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
    async with make_app("default", components=connector_components("claude", start_at="beginning")) as app:
        assert await watch(app, "watch_claude") == []
    async with restart(app) as app:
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
        rows = [json.loads(line) for line in (root / "abc/messages.jsonl").read_text().splitlines()]
        assert [row["content"][0]["text"] for row in rows] == [
            "again",
            "checking",
            "other",
            "again",
            "other done",
            "done",
        ]
        assert rows[1]["phase"] == "commentary"
        assert not json.loads((root / "abc/cursor.json").read_text())["parser"]["open_turns"]


async def test_jsonl_history_boundary_survives_small_batches_and_restart(make_app, tmp_path, monkeypatch):
    limit_reader(monkeypatch, 176, max_files=1)
    path = tmp_path / "codex/2026/01/02/rollout-abc.jsonl"
    append(
        path,
        {"type": "session_meta", "payload": {"id": "abc"}},
        codex_event("user_message", message="old"),
        codex_event("task_complete", last_agent_message="old answer"),
        {"type": "event_msg", "payload": {"type": "user_message", "turn_id": "open", "message": "in flight"}},
    )
    async with make_app("default") as app:
        result = await invoke(app, "watch_codex")
        assert result.success and result.answer["has_more"]
    append(
        path,
        {"type": "event_msg", "payload": {"type": "task_complete", "turn_id": "open", "last_agent_message": "new"}},
    )
    for _ in range(5):
        async with restart(app) as app:
            turns = await watch(app, "watch_codex")
        if turns:
            break
    assert turns == [("open", [[1, 2]])]
    path = tmp_path / "workspace/resource/codex/abc/messages.jsonl"
    assert [json.loads(row)["content"][0]["text"] for row in path.read_text().splitlines()] == ["in flight", "new"]


@pytest.mark.parametrize("change", ["shorter", "reformat", "in_place", "session"])
async def test_unverified_jsonl_cutoff_pauses_until_original_returns(make_app, tmp_path, monkeypatch, change):
    limit_reader(monkeypatch, 1024)
    root = tmp_path / "codex"
    path = root / "2026/01/02/rollout-abc.jsonl"
    append(path, {"type": "session_meta", "payload": {"id": "abc"}}, {"type": "progress", "data": "x" * 800})
    codex_turn(root, "abc", "old")
    short = path.read_bytes()
    append(path, {"type": "progress"})
    original = path.read_bytes()
    async with make_app("default") as app:
        assert (await invoke(app, "watch_codex")).answer["has_more"]
    checkpoint = tmp_path / "workspace/resource/codex/abc/cursor.json"
    saved = checkpoint.read_bytes()
    if change == "session":
        path.write_bytes(original.replace(b'"abc"', b'"different"'))
    elif change == "in_place":
        path.write_bytes(original.replace(b'"old"', b'"longer"'))
    else:
        replacement = path.with_suffix(".tmp")
        replacement.write_bytes(short if change == "shorter" else original.replace(b'": ', b'":'))
        replacement.replace(path)
    async with restart(app) as app:
        result = await invoke(app, "watch_codex")
        assert not result.success and result.metadata["collection"]["failed_files"] == 1
        assert checkpoint.read_bytes() == saved
        assert not await (await app.component("context_agent", "auto_memory")).inbox.has_pending()
    path.write_bytes(original)
    codex_turn(root, "abc", "new")
    async with restart(app) as app:
        for _ in range(3):
            turns = await watch(app, "watch_codex")
            if turns:
                break
        assert turns == [("new", [[1, 2]])]


async def test_codex_unrelated_events_do_not_steal_the_answer(make_app, tmp_path):
    path = tmp_path / "codex/2026/01/02/rollout-abc.jsonl"
    prompt = codex_user("prompt")
    prompt["payload"]["content"].extend(
        [
            {"type": "input_image", "image_url": "https://invalid.example/image?token=private"},
            {"type": "input_text", "text": "second block"},
        ]
    )
    append(
        path,
        {"type": "session_meta", "payload": {"id": "abc"}},
        codex_event("task_started"),
        prompt,
        codex_item("AgentMessage", "step", "checking", phase="commentary"),
        {"type": "event_msg", "payload": {"type": "turn_aborted", "turn_id": "other"}},
        {"type": "event_msg", "payload": {"type": "task_complete", "turn_id": "other", "last_agent_message": "wrong"}},
    )
    async with make_app("default", components=connector_components("codex", start_at="beginning")) as app:
        assert not await watch(app, "watch_codex")
    append(path, codex_event("task_complete", last_agent_message="done"))
    async with restart(app) as app:
        assert await watch(app, "watch_codex") == [("turn", [[1, 3]])]
        root = tmp_path / "workspace/resource/codex"
        raw = (root / "abc/messages.jsonl").read_text()
        assert "private" not in raw and "wrong" not in raw
        prompt, step, final = (json.loads(line) for line in raw.splitlines())
        assert [part.get("text", part.get("missing")) for part in prompt["content"]] == ["go", True, "second block"]
        assert step["phase"] == "commentary" and final["content"][0]["text"] == "done"


async def test_claude_mixed_tool_result_and_fragmented_answer(make_app, tmp_path):
    path = tmp_path / "claude/project/abc.jsonl"
    mixed = [
        {"type": "tool_result", "content": [{"type": "text", "text": "private result"}]},
        {"type": "text", "text": "also"},
        {"type": "image", "source": {"type": "url", "url": "https://invalid.example/private"}},
        {"type": "text", "text": "this"},
    ]
    append(
        path,
        claude("user", "u", None, "look"),
        claude("assistant", "call", "u", [{"type": "text", "text": "checking"}, {"type": "tool_use"}]),
        claude("user", "result", "call", mixed),
        claude("user", "extra", "result", "another detail"),
        claude("assistant", "first", "extra", "one", reply="answer", apiBlockIndex=0),
        claude("assistant", "first", "first", "two", reply="answer", apiBlockIndex=1),
    )
    async with make_app("default", components=connector_components("claude", start_at="beginning")) as app:
        assert not await watch(app, "watch_claude")
    append(
        path,
        claude("system", "notice", "first", "private progress"),
        claude("assistant", "last", "notice", "three", reply="answer", apiBlockIndex=2, reason="end_turn"),
    )
    async with restart(app) as app:
        assert await watch(app, "watch_claude") == [("u", [[1, 5]])]
        raw = (tmp_path / "workspace/resource/claude_code/abc/messages.jsonl").read_text()
        assert "private" not in raw
        rows = [json.loads(line) for line in raw.splitlines()]
        assert [r.get("phase", r["role"]) for r in rows] == ["user", "commentary", "user", "user", "final_answer"]
        assert [p.get("text", p.get("missing")) for p in rows[2]["content"]] == ["also", True, "this"]
        assert [p["text"] for p in rows[4]["content"]] == ["one", "two", "three"]


@pytest.mark.parametrize("settings, user_limit", [({}, 2000), ({"max_message_chars": 1000}, 1000)])
async def test_harness_message_limits_by_role(make_app, tmp_path, settings, user_limit):
    path = tmp_path / "codex/2026/01/02/rollout-abc.jsonl"
    head, tail = "首" * (user_limit // 2), "尾" * (user_limit // 2)
    reply = "前" * 500 + "中" + "后" * 500
    append(
        path,
        {"type": "session_meta", "payload": {"id": "abc"}},
        codex_event("task_started"),
        codex_item("UserMessage", "first", head + tail),
        codex_item("UserMessage", "extra", head + "中" + tail),
        codex_item("AgentMessage", "step", reply, phase="commentary"),
        codex_event("task_complete", last_agent_message=reply),
    )
    async with make_app("default", components=connector_components("codex", start_at="beginning", **settings)) as app:
        assert await watch(app, "watch_codex") == [("turn", [[1, 4]])]
        raw = (tmp_path / "workspace/resource/codex/abc/messages.jsonl").read_text(encoding="utf-8")
        whole, user, progress, final = [json.loads(line) for line in raw.splitlines()]
        assert "omitted_chars" not in whole and whole["content"][0]["text"] == head + tail
        marker = "\n…[已省略 1 个字符]…\n"
        assert user["omitted_chars"] == 1 and user["content"][0]["text"] == head + marker + tail
        for row in (progress, final):
            assert row["omitted_chars"] == 1 and row["content"][0]["text"] == "前" * 500 + marker + "后" * 500


async def test_codex_block_order_excerpt_and_image_projection(make_app, tmp_path):
    path = tmp_path / "codex/2026/01/02/rollout-abc.jsonl"
    options = connector_components("codex", start_at="beginning", max_message_chars=4)
    parts = [
        {"type": "text", "text": "ab"},
        {"type": "image", "url": "data:image/png;base64," + PNG},
        {"type": "text", "text": "middle"},
        {"type": "localImage", "path": "/private/image.png"},
        {"type": "audio", "url": "https://invalid.example/private"},
        {"type": "text", "text": "yz"},
    ]
    append(
        path,
        {"type": "session_meta", "payload": {"id": "abc"}},
        codex_event("task_started"),
        codex_event("item_completed", item={"id": "a", "type": "UserMessage", "content": parts}),
        codex_event("task_complete", last_agent_message="done"),
    )
    async with make_app("default", components=options) as app:
        assert await watch(app, "watch_codex") == [("turn", [[1, 2]])]
        raw = (tmp_path / "workspace/resource/codex/abc/messages.jsonl").read_text(encoding="utf-8")
        assert "private" not in raw and "middle" not in raw
        row = json.loads(raw.splitlines()[0])
        first, image, omitted, local, audio, last = row["content"]
        assert row["omitted_chars"] == 6 and "6" in omitted["text"]
        assert first["text"] == "ab" and last["text"] == "yz"
        assert image["path"].endswith(".png") and local["missing"] and audio["missing"]


async def test_restore_and_cleanup_ignore_only_the_shell_entry_limit(make_app, tmp_path, storage):
    options = connector_components("codex", start_at="beginning") | storage_components(
        storage, limits={"max_entries": 2}
    )
    for name in ("abc", "def", "ghi"):
        append(
            tmp_path / f"codex/2026/01/02/rollout-{name}.jsonl",
            {"type": "session_meta", "payload": {"id": name}},
            codex_event("user_message", message="question"),
            codex_event("task_complete", last_agent_message="answer"),
        )
    async with make_app("default", components=options) as app:
        assert await watch(app, "watch_codex") == [("turn", [[1, 2]])] * 3
    async with restart(app) as app:
        assert await watch(app, "watch_codex") == [("turn", [[1, 2]])] * 3
        assert (await invoke(app, "cleanup_resources")).success
        result = await invoke(app, "shell", cmd="ls remefs://resource/codex")
        assert result.metadata["reme_shell"]["error"]["code"] == "limit_exceeded"


@pytest.mark.parametrize("over, trailing", [(False, False), (True, False), (True, True)])
async def test_jsonl_limit_preserves_history_and_recovers_open_turn(make_app, tmp_path, over, trailing, caplog):
    limit = 1024
    options = connector_components("claude", max_record_bytes=limit)
    blocked = tmp_path / "claude/first/abc.jsonl"
    healthy = tmp_path / "claude/second/other.jsonl"
    append(
        blocked,
        claude("user", "old", None, "history"),
        claude("assistant", "past", "old", "already done", reason="end_turn"),
        claude("user", "open", None, "in flight"),
    )
    progress = b'{"type":"progress","data":""}\n'
    with blocked.open("ab") as stream:
        stream.write(progress[:-3] + b"x" * (limit + int(over) - len(progress)) + progress[-3:])
        if trailing:
            stream.write(progress)
    append(healthy, {**claude("user", "live", None, "healthy"), "sessionId": "other"})
    root = tmp_path / "workspace/resource/claude_code"
    cursor = root / "abc/cursor.json"

    async def poll(app):
        result = await invoke(app, "watch_claude")
        state = await (await app.component("context_agent", "auto_memory")).inbox.state()
        return (result.answer or result.metadata["collection"])["failed_files"], [
            row["item"]["turn_id"] for row in state.get("ready", [])
        ]

    async with make_app("default", components=options) as app:
        assert await poll(app) == (int(over and not trailing), [])
        if over:
            assert not (root / "abc/messages.jsonl").exists()
        saved = cursor.read_bytes() if cursor.exists() else None
        append(blocked, claude("assistant", "reply", "open", "new", reason="end_turn"))
        append(healthy, {**claude("assistant", "ok", "live", "fine", reason="end_turn"), "sessionId": "other"})
        original = blocked.read_bytes()
        failures, turns = await poll(app)
        assert failures == int(over)
        assert sorted(turns) == (["live"] if over else ["live", "open"])

    if over:
        assert "components.connector.local_claude.settings.max_record_bytes" in caplog.text
        async with restart(app) as app:
            assert await poll(app) == (1, ["live"])
            assert (cursor.read_bytes() if cursor.exists() else None) == saved
        options["connector"]["local_claude"]["settings"]["max_record_bytes"] = limit + 1

    async with make_app("default", components=options) as app:
        for _ in range(2):
            failures, turns = await poll(app)
            assert not failures and sorted(turns) == ["live", "open"]
        assert blocked.read_bytes() == original
        rows = [json.loads(line) for line in (root / "abc/messages.jsonl").read_bytes().splitlines()]
        assert [(r["turn_id"], r["message_id"]) for r in rows] == [("open", "open"), ("open", "reply")]
        append(
            blocked, claude("user", "later", None, "next"), claude("assistant", "a", "later", "ok", reason="end_turn")
        )
        failures, turns = await poll(app)
        assert not failures and sorted(turns) == ["later", "live", "open"]


def codex_turn(folder, key, turn_id):
    path = folder / f"2026/01/02/rollout-{key}.jsonl"
    if not path.exists():
        append(path, {"type": "session_meta", "payload": {"id": key}})
    for event in (codex_event("user_message", message="go"), codex_event("task_complete", last_agent_message="ok")):
        event["payload"]["turn_id"] = turn_id
        append(path, event)


def move_log_root(root, target):
    try:
        root.rename(target)
    except PermissionError:
        if os.name == "nt":
            pytest.skip("Windows prevents moving the open log directory")
        raise


@pytest.mark.parametrize("gap", [False, True])
async def test_recreated_log_root_ignores_moved_directory(make_app, tmp_path, gap):
    root, moved = tmp_path / "codex", tmp_path / "moved"
    codex_turn(root, "initial", "history")
    async with make_app("default") as app:
        assert await watch(app, "watch_codex") == []
        move_log_root(root, moved)
        if gap:
            assert not (await invoke(app, "watch_codex")).answer["source_ready"]
        codex_turn(moved, "old", "oldfeed")
        codex_turn(root, "new", "fresh")
        assert await watch(app, "watch_codex") == [("fresh", [[1, 2]])]
        assert not (tmp_path / "workspace/resource/codex/old").exists()
        assert (await invoke(app, "watch_codex")).answer["files"] == 0


async def test_log_root_replacement_during_initial_scan_preserves_start(make_app, tmp_path, monkeypatch):
    root = tmp_path / "codex"
    codex_turn(root, "initial", "history")
    async with make_app("default") as app:
        watcher = await app.component("connector", "local_codex")
        read = watcher._read_native

        async def replace_after_baseline(operation):
            result = await read(operation)
            monkeypatch.setattr(watcher, "_read_native", read)
            move_log_root(root, tmp_path / "moved")
            codex_turn(root, "new", "fresh")
            return result

        monkeypatch.setattr(watcher, "_read_native", replace_after_baseline)
        assert await watch(app, "watch_codex") == [("fresh", [[1, 2]])]


async def test_log_root_swap_before_commit_discards_unpublished_data(make_app, tmp_path, monkeypatch):
    root = tmp_path / "codex"
    codex_turn(root, "original", "history")
    async with make_app("default") as app:
        assert await watch(app, "watch_codex") == []
        journal = (await app.component("connector", "local_codex")).journal
        folder = tmp_path / "workspace/resource/codex/original"
        before = (folder / "cursor.json").read_bytes()
        commit = journal.commit

        async def swap(scope, batch):
            monkeypatch.setattr(journal, "commit", commit)
            move_log_root(root, tmp_path / "moved")
            codex_turn(root, "new", "fresh")
            await commit(scope, batch)

        monkeypatch.setattr(journal, "commit", swap)
        codex_turn(root, "original", "oldfeed")
        assert await watch(app, "watch_codex") == [("fresh", [[1, 2]])]
        assert (folder / "cursor.json").read_bytes() == before
        assert not (folder / "messages.jsonl").exists()


async def test_log_root_link_is_not_followed_and_original_can_resume(make_app, tmp_path):
    root, moved = tmp_path / "codex", tmp_path / "moved"
    codex_turn(root, "original", "history")
    async with make_app("default") as app:
        assert await watch(app, "watch_codex") == []
        move_log_root(root, moved)
        codex_turn(moved, "original", "live")
        root.symlink_to(moved, target_is_directory=True)
        assert not (await invoke(app, "watch_codex")).answer["source_ready"]
        assert not (tmp_path / "workspace/resource/codex/original/messages.jsonl").exists()
        root.unlink()
        moved.rename(root)
        assert await watch(app, "watch_codex") == [("live", [[1, 2]])]


async def test_log_root_link_cannot_redirect_a_restarted_watcher(make_app, tmp_path):
    root, target = tmp_path / "codex", tmp_path / "other"
    codex_turn(root, "initial", "history")
    async with make_app("default") as app:
        assert await watch(app, "watch_codex") == []
    root.rename(target)
    codex_turn(target, "other", "oldfeed")
    root.symlink_to(target, target_is_directory=True)
    async with restart(app) as app:
        result = await invoke(app, "watch_codex")
        assert result.success and not result.answer["source_ready"]
        root.unlink()
        codex_turn(root, "new", "fresh")
        assert await watch(app, "watch_codex") == [("fresh", [[1, 2]])]


@pytest.mark.parametrize("restart_before_mount", [False, True])
async def test_missing_source_separates_fresh_logs_from_late_history(make_app, tmp_path, restart_before_mount):
    root = tmp_path / "codex"
    offline = tmp_path / "offline"
    codex_turn(offline, "existing", "old")

    async def mount(app):
        codex_turn(root, "fresh", "first")
        (offline / "2026/01/02/rollout-existing.jsonl").rename(root / "2026/01/02/rollout-existing.jsonl")
        assert await watch(app, "watch_codex") == [("first", [[1, 2]])]

    async with make_app("default") as app:
        for _ in range(2):
            assert not (await invoke(app, "watch_codex")).answer["source_ready"]
        if not restart_before_mount:
            await mount(app)
    if restart_before_mount:
        async with restart(app) as app:
            await mount(app)

    # Windows keeps the watched directory open until the reader closes.
    root.rename(tmp_path / "disconnected")
    async with restart(app) as app:
        assert not (await invoke(app, "watch_codex")).answer["source_ready"]
        (tmp_path / "disconnected").rename(root)
        codex_turn(root, "existing", "next")
        assert await watch(app, "watch_codex") == [("first", [[1, 2]]), ("next", [[1, 2]])]


@pytest.mark.parametrize("change", ["touch", "copy"])
@pytest.mark.parametrize("history", ["complete", "oversized", "partial"])
async def test_jsonl_history_survives_source_metadata_changes(make_app, tmp_path, change, history):
    path = tmp_path / "claude/project/abc.jsonl"
    options = connector_components("claude", max_record_bytes=1024)
    append(
        path,
        claude("user", "old", None, "history"),
        claude("assistant", "past", "old", "done", reason="end_turn"),
        claude("user", "open", None, "question"),
    )
    if history != "complete":
        append(path, {"type": "progress", "data": "x" * 1200})
    if history == "partial":
        append(path, {"type": "progress"})

    async with make_app("default", components=options) as app:
        first = await invoke(app, "watch_claude")
        assert (first.answer or first.metadata["collection"])["failed_files"] == int(history == "oversized")
        assert not await (await app.component("context_agent", "auto_memory")).inbox.has_pending()

    if change == "touch":
        later = path.stat().st_mtime_ns + 10_000_000_000
        os.utime(path, ns=(later, later))
    else:
        copy = path.with_suffix(".tmp")
        copy.write_bytes(path.read_bytes())
        copy.replace(path)

    async with restart(app) as app:
        await invoke(app, "watch_claude")
        assert not await (await app.component("context_agent", "auto_memory")).inbox.has_pending()
        transcript = tmp_path / "workspace/resource/claude_code/abc/messages.jsonl"
        if transcript.exists():
            assert b"history" not in transcript.read_bytes()

    append(path, claude("assistant", "answer", "open", "reply", reason="end_turn"))
    options["connector"]["local_claude"]["settings"]["max_record_bytes"] = 2048
    async with make_app("default", components=options) as app:
        for _ in range(2):
            assert await watch(app, "watch_claude") == [("open", [[1, 2]])]


async def test_replaced_jsonl_with_different_contents_starts_a_new_turn(make_app, tmp_path):
    path = tmp_path / "claude/project/abc.jsonl"

    def write_turn(target, key):
        append(
            target,
            claude("user", key, None, "question"),
            claude("assistant", "answer", key, "done", reason="end_turn"),
        )

    write_turn(path, "old")
    async with make_app("default") as app:
        assert await watch(app, "watch_claude") == []

    replacement = path.with_suffix(".tmp")
    write_turn(replacement, "new")
    assert replacement.stat().st_size == path.stat().st_size
    replacement.replace(path)
    async with restart(app) as app:
        assert await watch(app, "watch_claude") == [("new", [[1, 2]])]


async def test_codex_flat_event_does_not_duplicate_interleaved_input(make_app, tmp_path):
    path = tmp_path / "codex/2026/01/02/rollout-abc.jsonl"
    image = "data:image/png;base64," + PNG
    prompt = codex_user("prompt")
    prompt["payload"]["content"].extend(
        [{"type": "input_image", "image_url": image}, {"type": "input_text", "text": " here"}]
    )
    append(path, {"type": "session_meta", "payload": {"id": "abc"}}, codex_event("task_started"), prompt)
    async with make_app("default", components=connector_components("codex", start_at="beginning")) as app:
        assert not await watch(app, "watch_codex")
    append(
        path,
        codex_event("user_message", message="go here", images=[image]),
        codex_event("user_message", message="go here", images=[image]),
        codex_event("task_complete", last_agent_message="done"),
    )
    async with restart(app) as app:
        assert await watch(app, "watch_codex") == [("turn", [[1, 3]])]
        transcript = tmp_path / "workspace/resource/codex/abc/messages.jsonl"
        first, again, _ = map(json.loads, transcript.read_text().splitlines())
        assert [p.get("text") for p in first["content"]] == ["go", None, " here"]
        assert first["content"][1]["path"] == again["content"][1]["path"]


@pytest.mark.parametrize("damage", ["missing", "signature", "stamp", "offset"])
async def test_broken_last_cursor_does_not_restart_history(make_app, tmp_path, damage):
    root = tmp_path / "codex"
    codex_turn(root, "a", "old")
    async with make_app("default") as app:
        assert await watch(app, "watch_codex") == []
    cursor = tmp_path / "workspace/resource/codex/a/cursor.json"
    original = cursor.read_bytes()
    broken = json.loads(original)
    if damage == "missing":
        cursor.unlink()
    else:
        del broken["cursor"][damage]
        cursor.write_text(json.dumps(broken))
    codex_turn(root, "b", "fresh")
    async with restart(app) as app:
        for _ in range(2):
            result = await invoke(app, "watch_codex")
            assert result.metadata["collection"]["failed_files"] == 1
            state = await (await app.component("context_agent", "auto_memory")).inbox.state()
            assert [row["item"]["turn_id"] for row in state["ready"]] == ["fresh"]
    assert not cursor.with_name("messages.jsonl").exists()
    assert not cursor.exists() if damage == "missing" else json.loads(cursor.read_bytes()) == broken
    cursor.write_bytes(original)
    async with restart(app) as app:
        assert await watch(app, "watch_codex") == [("fresh", [[1, 2]])]


async def test_unfinished_tail_cannot_delay_another_files_cutoff(make_app, tmp_path):
    root = tmp_path / "codex"
    codex_turn(root, "a", "old")
    blocked = root / "2026/01/02/rollout-b.jsonl"
    append(blocked, {"type": "session_meta", "payload": {"id": "b"}})
    tail = json.dumps({"type": "progress", "data": "x" * 512}).encode()
    with blocked.open("ab") as stream:
        stream.write(tail)
    options = connector_components("codex", max_record_bytes=len(tail))
    async with make_app("default", components=options) as app:
        assert (await invoke(app, "watch_codex")).metadata["collection"]["failed_files"] == 1
        codex_turn(root, "a", "live")
        assert (await invoke(app, "watch_codex")).metadata["collection"]["failed_files"] == 1
        with blocked.open("ab") as stream:
            stream.write(b"\n")
        # The complete header can advance before the too-large line is retried.
        assert (await invoke(app, "watch_codex")).answer["has_more"]
        assert (await invoke(app, "watch_codex")).metadata["collection"]["failed_files"] == 1
    options["connector"]["local_codex"]["settings"]["max_record_bytes"] += 1
    async with make_app("default", components=options) as app:
        assert await watch(app, "watch_codex") == [("live", [[1, 2]])]
        codex_turn(root, "b", "later")
        assert await watch(app, "watch_codex") == [("live", [[1, 2]]), ("later", [[1, 2]])]


@pytest.mark.parametrize("start", ["beginning", "end"])
@pytest.mark.parametrize("change", ["new", "format", "copy"])
async def test_reconcile_replaced_history_by_turn(make_app, tmp_path, start, change):
    root = tmp_path / "codex"
    codex_turn(root, "a", "old")
    path = root / "2026/01/02/rollout-a.jsonl"
    append(path, {"type": "progress", "text": "x" * 7168})
    expected = [("old", [[1, 2]])] if start == "beginning" else []
    async with make_app("default", components=connector_components("codex", start_at=start)) as app:
        assert await watch(app, "watch_codex") == expected
    replacement = path.with_suffix(".tmp")
    data = path.read_bytes()
    if change == "new":
        data = data.replace(b'"old"', b'"new"')
        expected.append(("new", [[len(expected) * 2 + 1, len(expected) * 2 + 2]]))
    elif change == "format":
        data = data.rstrip() + b"  \n"
    replacement.write_bytes(data)
    replacement.replace(path)
    async with restart(app) as app:
        assert await watch(app, "watch_codex") == expected
        codex_turn(root, "a", "live")
        assert [key for key, _ in await watch(app, "watch_codex")] == [*(key for key, _ in expected), "live"]


def test_codex_image_order_distinguishes_structured_prompts():
    local = {"type": "local_image", "path": "/private/native.png"}
    inline = {"type": "data", "data": PNG}
    state = {}
    assert not duplicate(state, "message", "first", "user", None, [local, inline])
    assert not duplicate(state, "item_completed", "second", "user", None, [inline, local])

    # Both inputs have the same flat representation. Match each one only once.
    flat = [inline, local]
    assert duplicate(state, "user_message", None, "user", None, flat)
    assert duplicate(state, "user_message", None, "user", None, flat)
    assert not duplicate(state, "user_message", None, "user", None, flat)


def codex_mixed_images(turn, flat_path="/private/native.png"):
    image = "data:image/png;base64," + PNG
    item = codex_item("UserMessage", "event", "compare")
    item["payload"]["item"]["content"].extend(
        [dict(type="local_image", path="/private/native.png"), dict(type="image", image_url=image)]
    )
    flat = codex_event("user_message", message="compare", images=[image], local_images=[flat_path])
    events = [item, flat, codex_event("task_complete", last_agent_message="done")]
    for event in events:
        event["payload"]["turn_id"] = turn
    return events


def test_codex_replay_switches_image_matching_between_turns(tmp_path):
    watcher = CodexWatcher(name="test", backend="codex", settings={"root": str(tmp_path)})
    # Only the first copy was processed before the upgrade.
    state = {"session_id": "abc", "ungrouped_remaining": 1}
    item, _, answer = codex_mixed_images("old")
    response = codex_user("response")
    response["payload"]["content"] = item["payload"]["item"]["content"]
    assert watcher.parse_record(item, state)
    assert watcher.parse_record(response, state) is None
    assert watcher.parse_record(answer, state)["message_id"] == "old:2"

    item, flat, _ = codex_mixed_images("new")
    assert watcher.parse_record(item, state)
    assert watcher.parse_record(flat, state) is None


async def test_codex_flat_event_groups_inline_and_local_images_across_restart(make_app, tmp_path):
    path = tmp_path / "codex/2026/01/02/rollout-abc.jsonl"
    item, flat, answer = codex_mixed_images("turn")
    append(path, {"type": "session_meta", "payload": {"id": "abc"}}, item)
    async with make_app("default", components=connector_components("codex", start_at="beginning")) as app:
        assert await watch(app, "watch_codex") == []

    append(path, flat, answer)
    async with restart(app) as app:
        assert await watch(app, "watch_codex") == [("turn", [[1, 2]])]
    folder = tmp_path / "workspace/resource/codex/abc"
    data = (folder / "messages.jsonl").read_bytes()
    assert b"/private/native.png" not in data + (folder / "cursor.json").read_bytes()
    text, missing, inline = json.loads(data.splitlines()[0])["content"]
    assert text["text"] == "compare" and missing["missing"] and inline["path"].endswith(".png")


async def test_codex_mixed_images_keep_existing_replay_ids(make_app, tmp_path):
    path = tmp_path / "codex/2026/01/02/rollout-abc.jsonl"
    folder = tmp_path / "workspace/resource/codex/abc"
    header = {"type": "session_meta", "payload": {"id": "abc"}}
    # Distinct local paths reproduce the old two-row history. The paths
    # themselves are absent from both message fingerprints and stored text.
    append(path, header, *codex_mixed_images("old", "/private/other.png"))
    async with make_app("default", components=connector_components("codex", start_at="beginning")) as app:
        assert await watch(app, "watch_codex") == [("old", [[1, 3]])]
    cursor = folder / "cursor.json"
    saved = json.loads(cursor.read_text())
    saved["cursor"].pop("image_grouping_start", None)
    cursor.write_text(json.dumps(saved))
    before = (folder / "messages.jsonl").read_bytes()

    for _ in range(2):
        replacement = path.with_suffix(".tmp")
        append(replacement, header, *codex_mixed_images("old"), *codex_mixed_images("new"))
        replacement.replace(path)
        async with restart(app) as app:
            assert await watch(app, "watch_codex") == [("old", [[1, 3]]), ("new", [[4, 5]])]
        assert (folder / "messages.jsonl").read_bytes().startswith(before)


async def test_native_image_wrapper_matches_local_event_across_restart(make_app, tmp_path):
    path = tmp_path / "codex/2026/01/02/rollout-abc.jsonl"
    row = codex_user("response")
    literal = 'ask <image path="/typed.png">'
    row["payload"].update(
        content=[
            dict(type="input_text", text='<image name=[Image #1] path="/private/native.png">'),
            dict(type="input_image", image_url="data:image/png;base64," + PNG),
            dict(type="input_text", text="</image>"),
            dict(type="input_text", text=literal),
        ],
        internal_chat_message_metadata_passthrough={
            "content_item_kinds": ["images.wrapper", "user.image", "images.wrapper", "user.text"]
        },
    )
    append(path, {"type": "session_meta", "payload": {"id": "abc"}}, codex_event("task_started"), row)
    async with make_app("default") as app:
        assert await watch(app, "watch_codex") == []
    item = codex_item("UserMessage", "event", literal)
    item["payload"]["item"]["content"].insert(0, dict(type="local_image", path="/private/native.png"))
    append(path, item, codex_event("task_complete", last_agent_message="answer"))
    async with restart(app) as app:
        assert await watch(app, "watch_codex") == [("turn", [[1, 2]])]
    folder = tmp_path / "workspace/resource/codex/abc"
    data = (folder / "messages.jsonl").read_bytes()
    assert b"/private/native.png" not in data + (folder / "cursor.json").read_bytes()
    image, text = json.loads(data.splitlines()[0])["content"]
    assert image["path"].endswith(".png") and text["text"] == literal


@pytest.mark.parametrize("finish", ["empty", "visible", "changed", "replaced"])
async def test_paged_history_keeps_only_verified_open_turns(make_app, tmp_path, monkeypatch, finish):
    limit_reader(monkeypatch, 16384)
    path = tmp_path / "claude/project/abc.jsonl"
    folder = tmp_path / "workspace/resource/claude_code/abc"
    question = "original" + "q" * 9000
    append(
        path,
        claude("user", "u1", None, [dict(type="text", text="past"), dict(type="image", data=PNG)]),
        claude("user", "u2", None, question),
        dict(type="progress", data="x" * 5000),
        dict(type="progress", data="x" * 8000),
        claude("assistant", "a1", "u1", "done" if finish == "visible" else [], reason="end_turn"),
    )
    async with make_app("default") as app:
        assert (await invoke(app, "watch_claude")).answer["has_more"]
    cursor = folder / "cursor.json"
    saved = cursor.read_bytes()
    assert len(saved) < 4096 and b"original" not in saved and b"past" not in saved
    if finish == "replaced":
        copy = path.with_suffix(".tmp")
        copy.write_bytes(path.read_bytes())
        copy.replace(path)
    if finish in ("changed", "replaced"):
        with path.open("r+b") as stream:
            stream.seek(path.read_bytes().index(b"original"))
            stream.write(b"modified")
    append(path, claude("assistant", "a2", "u2", "answer", reason="end_turn"))
    async with restart(app) as app:
        if finish in ("changed", "replaced"):
            assert (await invoke(app, "watch_claude")).metadata["collection"]["failed_files"] == 1
            assert cursor.read_bytes() == saved and not (folder / "messages.jsonl").exists()
            return
        assert await watch(app, "watch_claude") == [("u2", [[1, 2]])]
        assert await watch(app, "watch_claude") == [("u2", [[1, 2]])]
    rows = (folder / "messages.jsonl").read_bytes().splitlines()
    assert json.loads(rows[0])["content"][0]["text"].startswith("original")
    assert not (folder / "images").exists()


@pytest.mark.parametrize("change", ["same", "format", "new-tail", "edited", "short"])
async def test_closed_jsonl_history_has_bounded_cursor_and_verified_replay(make_app, tmp_path, change):
    path = tmp_path / "codex/2026/01/02/rollout-long.jsonl"
    events = [{"type": "session_meta", "payload": {"id": "long"}}]
    for i in range(200):
        for row in (codex_event("user_message", message="old"), codex_event("task_complete", last_agent_message="ok")):
            row["payload"]["turn_id"] = f"turn-{i}"
            events.append(row)
    append(path, *events)
    options = {"file_system": {"default": {"settings": {"limits": {"max_file_bytes": 16384}}}}}
    async with make_app("default", components=options) as app:
        assert await watch(app, "watch_codex") == []
        cursor = tmp_path / "workspace/resource/codex/long/cursor.json"
        assert cursor.stat().st_size < 16384

    # Replace the file, so that reusing the native offset would be unsafe.
    data = path.read_bytes()
    if change == "format":
        data = data.replace(b'": ', b'":')
    elif change == "new-tail":
        data = data.replace(b'"turn-199"', b'"turn-new"')
    elif change == "edited":
        data = data.replace(b'"old"', b'"bad"', 1)
    elif change == "short":
        data = b"\n".join(data.splitlines()[:5]) + b"\n"
    copy = path.with_suffix(".tmp")
    copy.write_bytes(data)
    copy.replace(path)
    codex_turn(tmp_path / "codex", "long", "live")
    async with restart(app) as app:
        if change in ("edited", "short"):
            assert (await invoke(app, "watch_codex")).metadata["collection"]["failed_files"] == 1
            assert not await (await app.component("context_agent", "auto_memory")).inbox.has_pending()
            return
        expected = ["turn-new", "live"] if change == "new-tail" else ["live"]
        for _ in range(2):
            assert [key for key, _ in await watch(app, "watch_codex")] == expected


async def test_long_history_replay_can_restart_between_pages(make_app, tmp_path, monkeypatch):
    path = tmp_path / "claude/project/abc.jsonl"
    append(path, claude("user", "open", None, "in flight"))
    for i in range(80):
        append(
            path,
            claude("user", f"u{i}", None, "history"),
            claude("assistant", f"a{i}", f"u{i}", "done", reason="end_turn"),
        )
    async with make_app("default") as app:
        assert await watch(app, "watch_claude") == []

    # The first page after replacement contains only part of the skipped prefix.
    copy = path.with_suffix(".tmp")
    copy.write_bytes(path.read_bytes())
    copy.replace(path)
    append(path, claude("assistant", "late", "open", "answer", reason="end_turn"))
    limit_reader(monkeypatch, 8192)
    for _ in range(10):
        async with restart(app) as app:
            turns = await watch(app, "watch_claude")
            if turns:
                break
    assert turns == [("open", [[1, 2]])]


@pytest.mark.parametrize("edit", [False, True])
async def test_long_skipped_history_rejects_a_repeated_id_after_restart(make_app, tmp_path, edit, monkeypatch):
    from reme_engine import RemeJsonlWatcher

    def small_reader(self, pattern):
        return RemeJsonlWatcher(self.root, pattern=pattern, limits={"max_scan_bytes": 4096, "max_record_bytes": 4096})

    path = tmp_path / "claude/project/abc.jsonl"

    def pair(n, question):
        append(
            path,
            claude("user", f"u{n}", None, question),
            claude("assistant", f"a{n}", f"u{n}", "answer", reason="end_turn"),
        )

    for i in range(100):
        pair(i, "question")
    async with make_app("default") as app:
        assert await watch(app, "watch_claude") == []

    # Checking the earlier identities takes several pages. The ordinary read
    # starts at the cursor and contains only the two newly appended turns.
    monkeypatch.setattr(BaseJsonlWatcher, "_reader_for", small_reader)
    pair(0, "changed" if edit else "question")
    pair(100, "live")
    async with restart(app) as app:
        if edit:
            assert (await invoke(app, "watch_claude")).metadata["collection"]["failed_files"] == 1
            assert not await (await app.component("context_agent", "auto_memory")).inbox.has_pending()
        else:
            assert await watch(app, "watch_claude") == [("u100", [[1, 2]])]


async def test_codex_repeated_closed_turn_keeps_its_generated_message_ids(make_app, tmp_path):
    root = tmp_path / "codex"
    codex_turn(root, "abc", "past")
    async with make_app("default") as app:
        assert await watch(app, "watch_codex") == []
        codex_turn(root, "abc", "past")
        codex_turn(root, "abc", "live")
        assert await watch(app, "watch_codex") == [("live", [[1, 2]])]


async def test_jsonl_alternating_files_reuse_verified_history(make_app, tmp_path, monkeypatch):
    root = tmp_path / "codex"
    for key in ("one", "two"):
        for n in range(40):
            codex_turn(root, key, f"{key}-{n}")
    async with make_app("default") as app:
        assert not await watch(app, "watch_codex")
        watcher = await app.component("connector", "local_codex")
        for key in ("one", "two"):
            codex_turn(root, key, f"{key}-live")
        assert len(await watch(app, "watch_codex")) == 2

        # Appends must still check IDs from the oldest part of each file.
        def no_replay(*args):
            pytest.fail("replayed an already verified history")

        monkeypatch.setattr(watcher, "_reader_for", no_replay)
        for key in ("one", "two"):
            codex_turn(root, key, f"{key}-0")
            codex_turn(root, key, f"{key}-next")
        assert sorted(turn for turn, _ in await watch(app, "watch_codex")) == [
            "one-live",
            "one-next",
            "two-live",
            "two-next",
        ]


async def test_large_history_cache_checks_possible_matches_against_the_log(make_app, tmp_path, monkeypatch):
    from reme.plugins.context.components.connector.harness import jsonl_replay

    monkeypatch.setattr(jsonl_replay, "_MAX_CACHED_MESSAGES", 4096)
    root = tmp_path / "codex"
    path = root / "2026/01/02/rollout-long.jsonl"
    events = [{"type": "session_meta", "payload": {"id": "long"}}]
    for i in range(2100):
        for event in (codex_event("user_message", message="go"), codex_event("task_complete", last_agent_message="ok")):
            event["payload"]["turn_id"] = f"old-{i}"
            events.append(event)
    append(path, *events)
    async with make_app("default") as app:
        assert not await watch(app, "watch_codex")
        codex_turn(root, "long", "live")
        expected = [("live", [[1, 2]])]
        assert await watch(app, "watch_codex") == expected
        codex_turn(root, "long", "old-0")
        assert await watch(app, "watch_codex") == expected
        changed = codex_event("user_message", message="edited")
        changed["payload"]["turn_id"] = "old-1"
        append(path, changed)
        assert (await invoke(app, "watch_codex")).metadata["collection"]["failed_files"] == 1


@pytest.mark.parametrize("case", ["retired", "changed", "mid_reset"])
async def test_claude_retirement_respects_paged_replay(make_app, tmp_path, monkeypatch, case):
    path = tmp_path / "claude/project/abc.jsonl"
    expired = {"deleted": ["remefs://resource/claude_code/abc/messages.jsonl"]}
    append(path, claude("user", "old", None, "old question" + "x" * 250))
    async with make_app("default") as app:
        assert await watch(app, "watch_claude") == []
        append(
            path,
            claude("assistant", "answer", "old", "done" + "y" * 250, reason="end_turn"),
            claude("user", "second", None, "question" + "x" * 250),
            claude("assistant", "answer2", "second", "done" + "y" * 250, reason="end_turn"),
        )
        assert [key for key, _ in await watch(app, "watch_claude")] == ["old", "second"]
        for recipient in (await app.component("connector", "local_claude")).recipients:
            box = recipient.inbox
            await box.ack((await box.state())["ready"])
        monkeypatch.setattr(cleanup, "cutoff_time", lambda days: float("inf"))
        if case != "mid_reset":
            assert (await invoke(app, "cleanup_resources")).answer == expired

    copy = path.with_suffix(".copy")
    data = path.read_bytes()
    copy.write_bytes(data.replace(b"old question", b"new question") if case == "changed" else data)
    copy.replace(path)
    if case != "mid_reset":
        append(path, claude("user", "new", None, "in flight"))
    limit_reader(monkeypatch, 1024)
    async with restart(app) as app:
        assert await watch(app, "watch_claude") == []
        assert (await invoke(app, "cleanup_resources")).answer == {"deleted": []}
    async with restart(app) as app:
        if case == "changed":
            assert (await invoke(app, "watch_claude")).metadata["collection"]["failed_files"] == 1
            assert not await (await app.component("context_agent", "auto_memory")).inbox.has_pending()
            return
        assert await watch(app, "watch_claude") == []
        if case == "mid_reset":
            assert (await invoke(app, "cleanup_resources")).answer == expired
            append(path, claude("user", "new", None, "in flight"))
        append(path, claude("assistant", "reply", "new", "done", reason="end_turn"))
        assert await watch(app, "watch_claude") == [("new", [[1, 2]])]


@pytest.mark.parametrize("harness", ["codex", "claude_code"])
@pytest.mark.parametrize("restore", ["original", "append", "open_turn"])
async def test_retirement_after_shorter_backup(make_app, tmp_path, monkeypatch, storage, harness, restore):
    if harness == "codex":
        job = "watch_codex"
        path = tmp_path / "codex/2026/01/02/rollout-abc.jsonl"
        append(path, {"type": "session_meta", "payload": {"id": "abc"}})
    else:
        job = "watch_claude"
        path = tmp_path / "claude/project/abc.jsonl"

    def pair(key):
        text = "private history" if key == "b" else key
        if harness == "codex":
            question = codex_event("user_message", message=text)
            if key == "b":
                question["payload"]["images"] = ["data:image/png;base64," + PNG]
            reply = codex_event("task_complete", last_agent_message="done")
            question["payload"]["turn_id"] = reply["payload"]["turn_id"] = key
            return question, reply
        content = [{"type": "text", "text": text}]
        if key == "b":
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG}})
        return (
            claude("user", key, None, content),
            claude("assistant", key + "-reply", key, "done", reason="end_turn"),
        )

    def replace(data):
        copy = path.with_suffix(".tmp")
        copy.write_bytes(data)
        copy.replace(path)

    append(path, *pair("a"))
    backup = path.read_bytes()
    append(path, *pair("b"))
    options = storage_components(storage)
    async with make_app("default", components=options) as app:
        assert await watch(app, job) == []
        question, reply = pair("c")
        append(path, question)
        if restore != "open_turn":
            append(path, reply)
            assert await watch(app, job) == [("c", [[1, 2]])]
            connector = await app.component("connector", job.replace("watch_", "local_"))
            for recipient in connector.recipients:
                box = recipient.inbox
                await box.ack((await box.state())["ready"])
        else:
            assert await watch(app, job) == []
        original = path.read_bytes()
        replace(backup)
        assert await watch(app, job) == []
        monkeypatch.setattr(cleanup, "cutoff_time", lambda days: float("inf"))
        assert (await invoke(app, "cleanup_resources")).answer == {
            "deleted": [f"remefs://resource/{harness}/abc/messages.jsonl"]
        }

    if restore == "append":
        append(path, *pair("b"))
    else:
        replace(original)
    if restore == "open_turn":
        append(path, reply)
        expected = "c"
    else:
        append(path, *pair("d"))
        expected = "d"
    async with restart(app) as app:
        assert await watch(app, job) == [(expected, [[1, 2]])]
        store = await app.component("resource_store", "harness")
        folder = store.resource.child(harness).child("abc")
        async with store.file_system.files(scope=store.scope) as files:
            rows = await files.collect(folder.child("messages.jsonl"))
            assert [json.loads(row)["turn_id"] for row in rows.splitlines()] == [expected, expected]
            assert not await files.exists(folder.child("images"))


@pytest.mark.parametrize(
    "bad",
    [b"{broken\n", b"\xff\n", b"null\n", b'{"text":"\\ud800"}\n', b'{"timestamp":NaN}\n', b'{"timestamp":1e400}\n'],
)
def test_invalid_jsonl_is_reported_as_a_gap(bad):
    assert isinstance(decode_event(bad), InvalidRecord)


@pytest.mark.parametrize("job", ["codex", "claude"])
@pytest.mark.parametrize("bad", [b"{broken\n", b'{"type":"event_msg","payload":null,"uuid":[]}\n'])
async def test_jsonl_gap_isolates_incomplete_turn_and_resumes_after_restart(make_app, tmp_path, job, bad, caplog):
    if job == "codex":
        path = tmp_path / "codex/2026/01/02/rollout-abc.jsonl"
        append(path, {"type": "session_meta", "payload": {"id": "abc"}})
        question = codex_event("user_message", message="unfinished")
        orphan = codex_event("task_complete", last_agent_message="unrelated")
        folder = "codex"
    else:
        path = tmp_path / "claude/project/abc.jsonl"
        question = claude("user", "turn", None, "unfinished")
        orphan = claude("assistant", "orphan", "turn", "unrelated", reason="end_turn")
        folder = "claude_code"

    def pair(key):
        if job == "codex":
            codex_turn(tmp_path / "codex", "abc", key)
        else:
            append(path, claude("user", key, None, "go"), claude("assistant", "a" + key, key, "ok", reason="end_turn"))

    pair("old")
    async with make_app("default") as app:
        assert await watch(app, "watch_" + job) == []
        pair("before")
        append(path, question)
        with path.open("ab") as stream:
            stream.write(bad)
        assert (await invoke(app, "watch_" + job)).metadata["collection"]["failed_files"] == 1
        state = await (await app.component("context_agent", "auto_memory")).inbox.state()
        assert [row["item"]["turn_id"] for row in state["ready"]] == ["before"]

    if job == "codex":
        append(path, codex_event("user_message", message="same interrupted turn"))
    append(path, orphan)
    pair("after")
    original = path.read_bytes()
    async with restart(app) as app:
        for _ in range(2):
            turns = await watch(app, "watch_" + job)
            assert [key for key, _ in turns] == ["before", "after"]
        assert f"invalid record(s) in {folder}/abc starting at " in caplog.text
        assert path.read_bytes() == original
    pair("later")
    async with restart(app) as app:
        assert [key for key, _ in await watch(app, "watch_" + job)] == ["before", "after", "later"]
        transcript = tmp_path / f"workspace/resource/{folder}/abc/messages.jsonl"
        assert b"unrelated" not in transcript.read_bytes()


async def test_codex_malformed_metadata_and_image_wrapper_do_not_block_next_turn(make_app, tmp_path):
    root = tmp_path / "codex"
    codex_turn(root, "abc", "old")
    path = next(root.rglob("*.jsonl"))
    row = codex_user("image")
    row["payload"].update(
        content=[
            dict(type="input_text", text=None),
            dict(type="input_image", image_url="missing"),
            dict(type="input_text", text="</image>"),
        ],
        internal_chat_message_metadata_passthrough={
            "content_item_kinds": ["images.wrapper", "user.image", "images.wrapper"]
        },
    )
    async with make_app("default") as app:
        assert await watch(app, "watch_codex") == []
        append(
            path,
            {"type": "session_meta", "payload": None},
            {"type": "session_meta", "payload": {}},
            codex_event("task_started"),
            row,
        )
        codex_turn(root, "abc", "later")
        assert [key for key, _ in await watch(app, "watch_codex")] == ["later"]


async def test_claude_skips_invalid_session_id_but_rejects_different_owner(make_app, tmp_path):
    path = tmp_path / "claude/project/abc.jsonl"
    append(
        path,
        claude("user", "lost", None, "unfinished"),
        {**claude("user", "broken", None, "bad"), "sessionId": []},
        claude("assistant", "orphan", "lost", "unrelated", reason="end_turn"),
        claude("user", "later", None, "go"),
        claude("assistant", "ok", "later", "ok", reason="end_turn"),
    )
    async with make_app("default", components=connector_components("claude", start_at="beginning")) as app:
        assert [key for key, _ in await watch(app, "watch_claude")] == ["later"]
        append(path, {**claude("user", "foreign", None, "wrong"), "sessionId": "other"})
        assert (await invoke(app, "watch_claude")).metadata["collection"]["failed_files"] == 1


async def test_gap_in_codex_history_replays_without_releasing_old_turns(make_app, tmp_path, monkeypatch, caplog):
    limit_reader(monkeypatch, 8192)
    root = tmp_path / "codex"
    path = root / "2026/01/02/rollout-abc.jsonl"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"\n")
    append(path, {"type": "session_meta", "payload": {"id": "abc"}}, codex_event("user_message", message="bad"))
    with path.open("ab") as stream:
        stream.write(b"{broken\n" * 10)
    append(path, codex_event("task_complete", last_agent_message="orphan"))
    for index in range(60):
        codex_turn(root, "abc", f"old-{index}")
    async with make_app("default") as app:
        first = await invoke(app, "watch_codex")
        assert first.success and first.answer["has_more"]
        assert caplog.text.count("Skipped 10 invalid record(s) in codex/abc") == 1
    codex_turn(root, "abc", "live")
    async with restart(app) as app:
        for _ in range(3):
            assert await watch(app, "watch_codex") == [("live", [[1, 2]])]
    replay = path.with_suffix(".copy")
    replay.write_bytes(path.read_bytes())
    replay.replace(path)
    codex_turn(root, "abc", "new")
    async with restart(app) as app:
        for _ in range(3):
            turns = await watch(app, "watch_codex")
        assert [key for key, _ in turns] == ["live", "new"]


async def test_bad_tail_on_every_poll_cannot_starve_completed_turns(make_app, tmp_path):
    root = tmp_path / "codex"
    path = root / "2026/01/02/rollout-abc.jsonl"
    codex_turn(root, "abc", "old")
    async with make_app("default") as app:
        assert await watch(app, "watch_codex") == []
        for key in ("a", "b", "c"):
            codex_turn(root, "abc", key)
            size = path.stat().st_size
            with path.open("ab") as stream:
                stream.write(b"{bad}\n")
            assert (await invoke(app, "watch_codex")).metadata["collection"]["failed_files"] == 1
            checkpoint = tmp_path / "workspace/resource/codex/abc/cursor.json"
            assert json.loads(checkpoint.read_bytes())["cursor"]["offset"] == size

    async with restart(app) as app:
        codex_turn(root, "abc", "d")
        assert [key for key, _ in await watch(app, "watch_codex")] == list("abcd")

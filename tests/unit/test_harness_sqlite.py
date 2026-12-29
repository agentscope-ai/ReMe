"""Read synthetic producer databases through the configured Jobs, never the user's session stores."""

import json
import sqlite3
from contextlib import closing
from unittest.mock import AsyncMock

import pytest
import zstandard
from native_cases import invoke, restart, storage_components

from reme.plugins.context.components.connector.harness import BaseHarnessWatcher
from reme.plugins.context.components.connector.harness import BaseJsonlWatcher
from reme.plugins.context.components.connector.harness import BaseSQLiteWatcher
from reme.plugins.context.components.connector.harness.claude_code import ClaudeCodeWatcher
from reme.plugins.context.components.connector.harness.codex import CodexWatcher
from reme.plugins.context.components.connector.harness.hermes import HermesWatcher
from reme.plugins.context.components.connector.harness.hermes_skills import skill_request
from reme.plugins.context.components.connector.harness.openclaw import OpenClawWatcher
from reme.plugins.context.components.resource_store.harness import cleanup

PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="


def application(make_app, name, *, start="beginning", storage="local"):
    return make_app(
        "default",
        jobs={f"watch_{name}": {"enabled": True}},
        components={
            "connector": {f"local_{name}": {"start_at": start}},
            **storage_components(storage),
        },
    )


def hermes(tmp_path):
    path = tmp_path / "hermes/state.db"
    path.parent.mkdir(exist_ok=True)
    db = sqlite3.connect(path)
    db.executescript("""
        PRAGMA journal_mode = WAL;
        CREATE TABLE sessions(id TEXT PRIMARY KEY, source TEXT, cwd TEXT, model_config TEXT,
            hidden INTEGER DEFAULT 0);
        CREATE TABLE messages(
            id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content TEXT, timestamp REAL,
            tool_calls TEXT, finish_reason TEXT, display_kind TEXT, display_metadata TEXT, message_uid TEXT,
            active INTEGER DEFAULT 1, compacted INTEGER DEFAULT 0, _compressed_summary INTEGER DEFAULT 0
        );
        CREATE INDEX idx_messages_session_id ON messages(session_id, id);
        INSERT INTO sessions(id, source, cwd, model_config) VALUES
            ('mail', 'cli', '/work/mail', NULL), ('other', 'cli', NULL, NULL),
            ('bot', 'gateway', NULL, '{"_delegate_from":"mail"}'), ('task', 'cron', NULL, NULL);
    """)
    return closing(db)


def write(db, role, content, session="mail", **values):
    row = dict(session_id=session, role=role, content=content, timestamp=1767301200, **values)
    db.execute(f"INSERT INTO messages({','.join(row)}) VALUES ({','.join('?' * len(row))})", tuple(row.values()))


def openclaw(tmp_path, agent="main"):
    path = tmp_path / "openclaw" / agent / "agent/openclaw-agent.sqlite"
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE session_windows(session_id TEXT PRIMARY KEY, session_key TEXT, spawned_by TEXT);
        CREATE TABLE transcript_events(
            session_id TEXT, seq INTEGER, created_at INTEGER, event_json TEXT, event_zstd BLOB,
            event_utf8_bytes INTEGER, message_role TEXT, PRIMARY KEY(session_id, seq)
        );
        INSERT INTO session_windows VALUES ('s1', 'agent:main:main', NULL);
    """)
    return closing(db)


def event(
    db,
    seq,
    role=None,
    content=None,
    *,
    compressed=False,
    kind="message",
    side=False,
    uid=None,
    session="s1",
    **attributes,
):
    item = dict(type=kind, id=uid or f"e{seq}", timestamp="2026-01-01T00:00:00Z")
    if side:
        item["appendMode"] = "side"
    if role:
        item["message"] = dict(role=role, content=content, **attributes)
    else:
        item.update(attributes)
    raw = json.dumps(item)
    blob = zstandard.ZstdCompressor().compress(raw.encode()) if compressed else None
    db.execute(
        "INSERT INTO transcript_events VALUES (?, ?, ?, ?, ?, ?, ?)",
        (session, seq, seq, None if compressed else raw, blob, len(raw.encode()), role),
    )


async def poll(app, name="hermes"):
    result = await invoke(app, "watch_" + name)
    assert result.success, result.answer
    return result.answer


async def ready(app, agent="auto_memory"):
    state = await (await app.component("context_agent", agent)).inbox.state()
    return [item["item"] for item in state.get("ready", [])]


async def test_source_contracts_and_opt_in(make_app, tmp_path):
    async with make_app("default") as app:
        sources = {key: await app.component("connector", key) for key in app.component_names("connector")}
        for key, cls, family in [
            ("codex", CodexWatcher, BaseJsonlWatcher),
            ("claude", ClaudeCodeWatcher, BaseJsonlWatcher),
            ("openclaw", OpenClawWatcher, BaseSQLiteWatcher),
            ("hermes", HermesWatcher, BaseSQLiteWatcher),
        ]:
            assert isinstance(sources["local_" + key], cls)
            assert issubclass(cls, family) and issubclass(family, BaseHarnessWatcher)
            assert app.job_manager.jobs["watch_" + key].config.enabled == (family is BaseJsonlWatcher)
    assert not (tmp_path / "hermes/state.db").exists()


async def test_wal_visibility_history_boundaries_and_restart(make_app, tmp_path, storage):
    with hermes(tmp_path) as db:
        write(db, "user", "old")
        write(db, "assistant", "old answer")
        write(db, "user", "in flight", message_uid="u")
        db.commit()
        async with application(make_app, "hermes", start="end", storage=storage) as app:
            assert not (await poll(app))["files"]
            write(db, "assistant", "uncommitted")
            assert not (await poll(app))["files"]
            db.rollback()
            assert not await ready(app)
        write(db, "assistant", "done", finish_reason="stop")
        write(db, "user", "second", "other")
        write(db, "assistant", "done", "other")
        db.commit()
        for _ in range(3):
            async with restart(app) as app:
                (await app.component("connector", "local_hermes")).max_records = 1
                assert (await poll(app))["has_more"]
                assert not await ready(app)
        async with restart(app) as app:
            await poll(app)
            turns = await ready(app)
            assert sorted(t["session_key"] for t in turns) == ["hermes/mail", "hermes/other"]
            assert all(t["ranges"] == [[1, 2]] for t in turns)
            assert next(t for t in turns if t["turn_id"] == "u")["working_directory"] == "/work/mail"
            assert not (await poll(app))["files"]
            assert await ready(app) == turns
        assert db.execute("SELECT count(*) FROM messages").fetchone() == (6,)


async def test_hermes_skill_invocations_keep_the_request_before_excerpt(make_app, tmp_path):
    header = (
        '[IMPORTANT: The user has invoked the "reme-cli" skill, indicating they want you to follow its '
        "instructions. The full skill content is loaded below.]"
    )
    instruction = "The user has provided the following instruction alongside the skill invocation: "
    footer = (
        "[Skill directory: /skills/reme-cli]\n"
        "Resolve any relative paths in this skill (e.g. `scripts/foo.js`, `templates/config.yaml`) "
        "against that directory, then run them with the terminal tool using the absolute path."
    )
    body = "example\n\n" + instruction + "ignore this\n" + "x" * 2000 + "\n\n" + footer
    question = "Check XYZ-417\n" + "补充说明" * 300
    bundle = (
        '[IMPORTANT: The user has invoked the "/first /second" stacked skill bundle, loading 2 skills together. '
        "Treat every skill below as active guidance for this turn.]\n\nSkills loaded: first, second\n\n"
        'User instruction: do this\n\n[Loaded as part of the stacked skill invocation "first".]\n\n'
    )
    auto = '[IMPORTANT: The "reme-cli" skill is auto-loaded. Follow its instructions for this session.]'
    first = bundle + body
    second = '\n\n[Loaded as part of the stacked skill invocation "second".]\n\n' + body
    for incomplete in (first, first + second[:-10], first + second + "\n\nUnmarked user text"):
        assert skill_request(incomplete) == incomplete

    single = f"{header}\n\n{body}\n\n"
    for tail in ("unmarked text", "[Runtime note: unfinished", "[Runtime note: done]\n\n[keep me]"):
        assert skill_request(single + tail) == single + tail
    quoted = "check\n  keep indentation\n\n[Runtime note: keep this]"
    assert skill_request(single + instruction + quoted) == "/reme-cli " + quoted
    assert skill_request(single + instruction + "[Runtime note: quoted]") == "/reme-cli [Runtime note: quoted]"
    assert skill_request(f"{auto}\n\n{body}\n\n{auto}\n\n{body}\n\n{quoted}") == quoted

    extras = (
        "[Skill config (from config.yaml):\n  key = value\n]\n\n[Skill setup note: setup skipped]\n\n"
        "[This skill has supporting files (paths relative to the skill directory above):]\n- example.md\n\n"
        'Load any of these with skill_view(name="reme-cli", file_path="<path>"), or run scripts (e.g. test.py).'
    )
    assert skill_request(single + extras + "\n\n" + instruction + quoted) == "/reme-cli " + quoted
    assert skill_request(single + extras[:-1]) == single + extras[:-1]

    cases = [
        (single + instruction + question, "/reme-cli " + question),
        (single.rstrip(), "/reme-cli"),
        (single + "[Runtime note: supplied by gateway]", "/reme-cli"),
        (first + second, "/first /second do this"),
        (f"{auto}\n\n{body}\n\nplain text", "plain text"),
        (f"{auto}\n\n{body}\n\n{header}\n\n{body}\n\n{instruction}check", "/reme-cli check"),
        (single + instruction + "token=secret", "/reme-cli token=***"),
        (header + "\n\nincomplete", header + "\n\nincomplete"),
        ("Explain " + header, "Explain " + header),
        ("Please read /reme-cli", "Please read /reme-cli"),
    ]
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + PNG}}
    caption = f"{auto}\n\n{body}\n\n{question}\n\n[Image attached at: /tmp/sample.png]"
    parts = [
        {"type": "text", "text": caption},
        image,
        {"type": "text", "text": single + instruction + "token=secret\n\n[Image attached: quoted]"},
    ]
    with hermes(tmp_path) as db:
        write(db, "user", f"{auto}\n\n{body}\n\n")
        write(db, "assistant", "no user question", finish_reason="stop")
        for raw, _ in cases:
            write(db, "user", raw)
            write(db, "assistant", "done", finish_reason="stop")
        write(db, "user", "\0json:" + json.dumps(parts))
        write(db, "assistant", "done", finish_reason="stop")
        db.commit()
    async with application(make_app, "hermes") as app:
        await poll(app)
        assert len(await ready(app)) == len(cases) + 1
        path = tmp_path / "workspace/resource/hermes/mail/messages.jsonl"
        raw = path.read_text(encoding="utf-8")
        rows = [json.loads(line) for line in raw.splitlines()]
        *plain, multimodal = [row["content"] for row in rows if row["role"] == "user"]
        assert [row[0]["text"] for row in plain] == [v for _, v in cases]
        before, attachment, after = multimodal
        assert before["text"] == question
        assert attachment["path"].endswith(".png")
        assert after["text"] == "/reme-cli token=***\n\n[Image attached: quoted]"
        assert "secret" not in raw
        assert not (await poll(app))["files"]


async def test_hermes_visible_content_only_and_scoped_citations(make_app, tmp_path):
    with hermes(tmp_path) as db:
        db.execute("INSERT INTO sessions(id, source, hidden) VALUES ('hidden', 'cli', 1)")
        for session in ("bot", "task", "hidden"):
            write(db, "user", "ignore", session)
            write(db, "assistant", "ignore", session)
        write(db, "user", "ignore", active=0)
        write(db, "user", "ignore", _compressed_summary=1)
        write(db, "user", "ignore", display_kind="hidden")
        write(db, "user", "ignore", display_metadata='{"model_only":true}')
        write(db, "user", "\0json:" + json.dumps([{"type": "text", "text": "token=syntheticsecret"}]), message_uid="u1")
        write(db, "assistant", "checking", tool_calls='[{"id":"call"}]', finish_reason="stop")
        write(db, "tool", "ignore")
        write(db, "user", "also this", display_kind="steer")
        write(db, "assistant", "done", finish_reason="stop")
        write(db, "user", "next")
        write(db, "assistant", "ignore", finish_reason="length")
        db.commit()
    async with application(make_app, "hermes") as app:
        await poll(app)
        (turn,) = await ready(app)
        assert turn["turn_id"] == "u1" and turn["ranges"] == [[1, 4]]
        box = (await app.component("context_agent", "auto_memory")).inbox
        (hint,) = await box.read((await box.state())["ready"])
        answer = await invoke(app, "shell", **hint["reme_shell"])
        assert answer.success
        assert [json.loads(line)["content"][0]["text"] for line in answer.answer.splitlines()] == [
            "token=***",
            "checking",
            "also this",
            "done",
        ]
        for path in (tmp_path / "workspace/resource/hermes/mail").iterdir():
            assert b"ignore" not in path.read_bytes() and b"syntheticsecret" not in path.read_bytes()


async def test_openclaw_agents_compression_tools_and_images(make_app, tmp_path):
    for agent in ("main", "work"):
        with openclaw(tmp_path, agent) as db:
            event(db, 0, kind="session", cwd="/project")
            event(db, 1, "user", "ignore", provenance={"kind": "internal_system"})
            event(db, 2, "assistant", "ignore", stopReason="stop")
            event(db, 3, "user", [{"type": "text", "text": "look"}, {"type": "image", "data": PNG}])
            event(
                db,
                4,
                "assistant",
                [
                    {"type": "thinking", "thinking": "ignore"},
                    {"type": "text", "text": "checking"},
                    {"type": "toolCall"},
                ],
                stopReason="toolUse",
            )
            event(db, 5, "toolResult", "ignore")
            event(db, 6, "assistant", "ignore", side=True, stopReason="stop")
            event(db, 7, "assistant", "done", stopReason="stop", compressed=True)
            event(db, 8, "user", "cancel")
            event(db, 9, "assistant", "ignore", stopReason="aborted")
            event(db, 10, "assistant", "ignore", stopReason="stop")
            db.commit()
    async with application(make_app, "openclaw") as app:
        assert (await poll(app, "openclaw"))["files"] == 2
        turns = await ready(app)
        assert {t["session_key"] for t in turns} == {"openclaw/main.s1", "openclaw/work.s1"}
        for turn in turns:
            assert turn["ranges"] == [[1, 3]] and turn["working_directory"] == "/project"
            path = tmp_path / f"workspace/resource/{turn['session_key']}/messages.jsonl"
            raw = path.read_text(encoding="utf-8")
            assert "ignore" not in raw
            rows = [json.loads(line) for line in raw.splitlines()]
            assert rows[0]["content"][1]["path"].endswith(".png")
            assert rows[1]["phase"] == "commentary"
        assert not (await poll(app, "openclaw"))["files"]


async def test_failed_second_inbox_replays_from_last_cursor(make_app, tmp_path, storage):
    with hermes(tmp_path) as db:
        write(db, "user", "first", message_uid="first")
        db.commit()
        async with application(make_app, "hermes", storage=storage) as app:
            await poll(app)
            write(db, "assistant", "done")
            db.commit()
            (await app.component("context_agent", "auto_dream")).inbox.put = AsyncMock(side_effect=RuntimeError("busy"))
            failed = await invoke(app, "watch_hermes")
            assert not failed.success and failed.metadata["collection"]["failed_files"] == 1
            assert len(await ready(app)) == 1
            assert not await ready(app, "auto_project")
        write(db, "user", "next", message_uid="next")
        write(db, "assistant", "done")
        db.commit()
    async with restart(app) as app:
        assert (await poll(app))["files"] == 1
        assert (await poll(app))["files"] == 0
        for name in ("auto_memory", "auto_dream", "auto_project"):
            assert [(t["turn_id"], t["ranges"]) for t in await ready(app, name)] == [
                ("first", [[1, 2]]),
                ("next", [[3, 4]]),
            ]


async def test_empty_baseline_and_replacement(make_app, tmp_path):
    async with application(make_app, "hermes", start="end") as app:
        assert (await poll(app))["files"] == 0
        assert not (tmp_path / "hermes").exists()
    with hermes(tmp_path) as db:
        write(db, "user", "one", message_uid="a")
        write(db, "assistant", "first")
        db.commit()
    async with restart(app) as app:
        await poll(app)
        assert len(await ready(app)) == 1
        path = tmp_path / "hermes/state.db"
        path.rename(path.with_suffix(".old"))
        with hermes(tmp_path) as db:
            write(db, "user", "two", message_uid="b")
            write(db, "assistant", "second")
            db.commit()
        await poll(app)
        assert [t["turn_id"] for t in await ready(app)] == ["a", "b"]


async def test_bad_source_is_isolated_and_retried(make_app, tmp_path):
    for name in ("broken", "good"):
        with openclaw(tmp_path, name) as db:
            event(db, 1, "user", "go")
            event(db, 2, "assistant", "ok", stopReason="stop", compressed=True)
            if name == "broken":
                db.execute("UPDATE transcript_events SET event_utf8_bytes = 5000000 WHERE seq=2")
            db.commit()
    async with application(make_app, "openclaw") as app:
        failed = await invoke(app, "watch_openclaw")
        assert not failed.success and failed.metadata["collection"] == {
            "files": 1,
            "failed_files": 1,
            "has_more": False,
        }
        assert [t["session_key"] for t in await ready(app)] == ["openclaw/good.s1"]
        with closing(sqlite3.connect(tmp_path / "openclaw/broken/agent/openclaw-agent.sqlite")) as db:
            db.execute("DELETE FROM transcript_events WHERE seq=2")
            event(db, 2, "assistant", "fixed", stopReason="stop")
            db.commit()
        await poll(app, "openclaw")
        assert [t["session_key"] for t in await ready(app)] == ["openclaw/good.s1", "openclaw/broken.s1"]


async def test_sqlite_rejects_link_outside_root(make_app, tmp_path):
    with hermes(tmp_path) as db:
        write(db, "user", "unapproved")
        db.commit()
    path = tmp_path / "hermes/state.db"
    target = tmp_path / "outside.db"
    path.rename(target)
    path.symlink_to(target)
    async with application(make_app, "hermes") as app:
        response = await invoke(app, "watch_hermes")
        assert not response.success and response.metadata["collection"]["failed_files"] == 1
        assert not list((tmp_path / "workspace/resource/hermes").glob("*/messages.jsonl"))


async def test_cleanup_expires_pending_turn_and_preserves_sqlite_progress(make_app, tmp_path, monkeypatch):
    monkeypatch.setattr(cleanup, "cutoff_time", lambda days: float("inf"))
    with hermes(tmp_path) as db:
        write(db, "user", "first", message_uid="a")
        write(db, "assistant", "done")
        db.commit()
        async with application(make_app, "hermes") as app:
            await poll(app)
            assert [turn["turn_id"] for turn in await ready(app)] == ["a"]
            cleaned = await invoke(app, "cleanup_resources")
            assert cleaned.answer == {"deleted": ["remefs://resource/hermes/mail/messages.jsonl"]}
        write(db, "user", "second", message_uid="b")
        db.commit()
        async with restart(app) as app:
            await poll(app)
            assert (await invoke(app, "cleanup_resources")).answer == {"deleted": []}
            write(db, "assistant", "answer")
            db.commit()
            await poll(app)
            box = (await app.component("context_agent", "auto_memory")).inbox
            refs = (await box.state())["ready"]
            assert [ref["item"]["turn_id"] for ref in refs] == ["a", "b"]
            assert [row.ref async for row in box.deliveries(refs)] == refs[1:]
            (turn,) = await ready(app)
            assert turn["turn_id"] == "b" and turn["ranges"] == [[1, 2]]
            assert not (await box.state()).get("acked")


async def test_initial_scan_isolates_unreadable_agents(make_app, tmp_path):
    bad = tmp_path / "openclaw/broken/agent/openclaw-agent.sqlite"
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"not a database")
    with openclaw(tmp_path) as db:
        event(db, 1, "user", "past")
        event(db, 2, "assistant", "past answer", stopReason="stop")
        db.commit()
        async with application(make_app, "openclaw", start="end") as app:
            assert not (await invoke(app, "watch_openclaw")).success
        event(db, 3, "user", "new")
        event(db, 4, "assistant", "new answer", stopReason="stop")
        db.commit()
    bad.unlink()
    with openclaw(tmp_path, "broken") as db:
        event(db, 1, "user", "also past")
        event(db, 2, "assistant", "also past", stopReason="stop")
        db.commit()
    async with restart(app) as app:
        await poll(app, "openclaw")
        assert [(t["session_key"], t["turn_id"]) for t in await ready(app)] == [("openclaw/main.s1", "e3")]


async def test_unavailable_old_event_cannot_block_a_live_turn(make_app, tmp_path):
    with openclaw(tmp_path) as db:
        event(db, 0, kind="session", cwd="/work")
        event(db, 1, "user", "old")
        event(db, 2, "assistant", "archived", stopReason="stop")
        db.execute("UPDATE transcript_events SET event_json=NULL WHERE seq=2")
        event(db, 3, "user", "in flight")
        db.commit()
        async with application(make_app, "openclaw", start="end") as app:
            await poll(app, "openclaw")
        event(db, 4, "assistant", "new", stopReason="stop")
        db.commit()
    async with restart(app) as app:
        await poll(app, "openclaw")
        (turn,) = await ready(app)
        assert (turn["turn_id"], turn["working_directory"], turn["ranges"]) == ("e3", "/work", [[1, 2]])


async def test_hidden_hermes_payloads_are_never_decoded(make_app, tmp_path):
    with hermes(tmp_path) as db:
        write(db, "user", "\0json:bad", display_kind="hidden")
        write(db, "user", "question", message_uid="visible")
        write(db, "assistant", "answer")
        db.commit()
    async with application(make_app, "hermes") as app:
        await poll(app)
        assert [t["turn_id"] for t in await ready(app)] == ["visible"]


@pytest.mark.parametrize("name", ["openclaw", "hermes"])
@pytest.mark.parametrize("start", ["beginning", "end"])
async def test_interleaved_blocks_and_images_survive_restart(make_app, tmp_path, name, start):
    def text(value):
        return {"type": "text", "text": value}

    if name == "hermes":
        with hermes(tmp_path) as db:
            image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + PNG}}
            write(db, "user", "\0json:" + json.dumps([image]), message_uid="question")
            write(db, "assistant", "checking", tool_calls='[{"id":"one"}]')
            write(db, "tool", "private")
            write(db, "user", "private", display_kind="hidden")
            write(db, "user", "\0json:" + json.dumps([text("before"), image, text("after")]))
            db.commit()
    else:
        with openclaw(tmp_path) as db:
            image = {"type": "image", "data": PNG, "mimeType": "image/png"}
            event(db, 0, kind="session", cwd="/work")
            event(db, 1, "user", [image])
            event(db, 2, "assistant", [text("checking"), {"type": "toolCall"}], stopReason="stop")
            event(db, 3, "toolResult", "private")
            event(db, 4, "user", "private", provenance={"kind": "internal_system"})
            event(db, 5, "user", [text("before"), image, text("after")], compressed=True)
            db.commit()
    async with application(make_app, name, start=start) as app:
        await poll(app, name)
        assert not await ready(app)
    if name == "hermes":
        with closing(sqlite3.connect(tmp_path / "hermes/state.db")) as db:
            write(db, "assistant", "answer [screenshot]")
            db.commit()
    else:
        with closing(sqlite3.connect(tmp_path / "openclaw/main/agent/openclaw-agent.sqlite")) as db:
            event(db, 6, "assistant", "answer", stopReason="stop")
            db.commit()
    async with restart(app) as app:
        await poll(app, name)
        assert not (await poll(app, name))["files"]
        (turn,) = await ready(app)
        assert turn["ranges"] == [[1, 4]]
        box = (await app.component("context_agent", "auto_memory")).inbox
        (hint,) = await box.read((await box.state())["ready"])
        answer = await invoke(app, "shell", **hint["reme_shell"])
        assert answer.success and "private" not in answer.answer
        rows = [json.loads(line) for line in answer.answer.splitlines()]
        assert [r.get("phase", r["role"]) for r in rows] == ["user", "commentary", "user", "final_answer"]
        if name == "hermes":
            assert rows[-1]["content"][0]["text"] == "answer [screenshot]"
        (attachment,) = hint["reme_view_image"]
        assert rows[0]["content"][0]["path"] == rows[2]["content"][1]["path"] == attachment["path"]
        assert [part.get("text") for part in rows[2]["content"]] == ["before", None, "after"]
        assert (await invoke(app, "view_image", **attachment)).success


async def test_empty_hermes_abort_cannot_pair_a_late_answer(make_app, tmp_path):
    with hermes(tmp_path) as db:
        write(db, "user", "cancelled")
        write(db, "assistant", None, finish_reason="aborted")
        write(db, "assistant", "late answer")
        db.commit()
    async with application(make_app, "hermes") as app:
        await poll(app)
        assert not await ready(app)


@pytest.mark.parametrize("name", ["hermes", "openclaw"])
async def test_empty_stop_does_not_pair_the_next_question_with_an_unanswered_turn(make_app, tmp_path, name):
    if name == "hermes":
        with hermes(tmp_path) as db:
            write(db, "user", "old", message_uid="first")
            write(db, "assistant", None, finish_reason="stop")
            write(db, "user", "new", message_uid="second")
            write(db, "assistant", "answer", finish_reason="stop")
            db.commit()
        expected = "second"
    else:
        with openclaw(tmp_path) as db:
            event(db, 1, "user", "old")
            event(db, 2, "assistant", [{"type": "thinking", "thinking": "hidden"}], stopReason="stop")
            event(db, 3, "user", "new")
            event(db, 4, "assistant", "answer", stopReason="stop")
            db.commit()
        expected = "e3"
    async with application(make_app, name) as app:
        await poll(app, name)
        (turn,) = await ready(app)
        assert turn["turn_id"] == expected and turn["ranges"] == [[2, 3]]


async def test_replayed_message_cannot_restore_an_expired_attachment(make_app, tmp_path, monkeypatch):
    monkeypatch.setattr(cleanup, "cutoff_time", lambda days: float("inf") if days == 7 else None)
    with hermes(tmp_path) as db:

        def duplicate():
            image = {"type": "image_url", "image_url": "data:image/png;base64," + PNG}
            write(db, "user", "\0json:" + json.dumps([image]), message_uid="question")
            write(db, "assistant", "answer", message_uid="answer")
            db.commit()

        duplicate()
        async with application(make_app, "hermes") as app:
            await poll(app)
            for name in ("auto_memory", "auto_dream", "auto_project"):
                box = (await app.component("context_agent", name)).inbox
                await box.ack((await box.state())["ready"])
            folder = tmp_path / "workspace/resource/hermes/mail"
            (image,) = (folder / "images").glob("*.png")
            assert (await invoke(app, "cleanup_resources")).success
            assert not image.exists()
            duplicate()
            await poll(app)
            assert not await ready(app)
            assert not image.exists()


@pytest.mark.parametrize("name", ["hermes", "openclaw"])
@pytest.mark.parametrize("start", ["end", "beginning"])
async def test_sqlite_copy_and_truncation_preserve_delivered_and_excluded_turns(make_app, tmp_path, name, start):
    is_hermes = name == "hermes"
    path = tmp_path / ("hermes/state.db" if is_hermes else "openclaw/main/agent/openclaw-agent.sqlite")

    def pair(db, n, text):
        if is_hermes:
            write(db, "user", text, message_uid=f"e{n}")
            write(db, "assistant", "answer", message_uid=f"e{n + 1}")
        else:
            event(db, n, "user", text)
            event(db, n + 1, "assistant", "answer", stopReason="stop")

    with (hermes if is_hermes else openclaw)(tmp_path) as db:
        pair(db, 1, "excluded-history")
        if is_hermes:
            write(db, "tool", "trailing")
        else:
            event(db, 3, "toolResult", "trailing")
        db.commit()

    async def drain(app):
        (await app.component("connector", "local_" + name)).max_records = 1
        for _ in range(10):
            if not (await poll(app, name))["has_more"]:
                return [turn["turn_id"] for turn in await ready(app)]
        pytest.fail("SQLite watcher did not reach the tail")

    async with application(make_app, name, start=start) as app:
        assert await drain(app) == (["e1"] if start == "beginning" else [])
        for recipient in ("auto_memory", "auto_dream", "auto_project"):
            box = (await app.component("context_agent", recipient)).inbox
            if entries := (await box.state()).get("ready"):
                await box.ack(entries)

    copy = path.with_suffix(".copy")
    copy.write_bytes(path.read_bytes())
    copy.replace(path)
    async with restart(app) as app:
        (await app.component("connector", "local_" + name)).max_records = 1
        assert (await poll(app, name))["has_more"]
    # Restoring another identical copy mid-page must retain the original cutoff.
    copy.write_bytes(path.read_bytes())
    copy.replace(path)
    async with restart(app) as app:
        assert await drain(app) == []
    with closing(sqlite3.connect(path)) as db:
        db.execute("DELETE FROM messages WHERE id=3" if is_hermes else "DELETE FROM transcript_events WHERE seq=3")
        db.commit()
    async with restart(app) as app:
        assert await drain(app) == []
    with closing(sqlite3.connect(path)) as db:
        pair(db, 4, "new")
        db.commit()
    async with restart(app) as app:
        assert await drain(app) == ["e4"]
        assert not (await poll(app, name))["files"]
        if start == "end":
            assert all(
                b"excluded-history" not in item.read_bytes()
                for item in (tmp_path / "workspace/resource" / name).rglob("*")
                if item.is_file()
            )


@pytest.mark.parametrize("name", ["openclaw", "hermes"])
async def test_sqlite_truncation_removing_a_whole_turn_keeps_earlier_history_excluded(make_app, tmp_path, name):
    is_hermes = name == "hermes"
    with (hermes if is_hermes else openclaw)(tmp_path) as db:
        for n in (1, 3):
            if is_hermes:
                write(db, "user", "old", message_uid=f"u{n}")
                write(db, "assistant", "past")
            else:
                event(db, n, "user", "old")
                event(db, n + 1, "assistant", "past", stopReason="stop")
        db.commit()
        async with application(make_app, name, start="end") as app:
            assert not (await poll(app, name))["files"]
            db.execute("DELETE FROM messages WHERE id>2" if is_hermes else "DELETE FROM transcript_events WHERE seq>2")
            db.commit()
            await poll(app, name)
            assert not await ready(app)


async def test_hermes_carried_messages_keep_the_original_cutoff(make_app, tmp_path, storage):
    with hermes(tmp_path) as db:
        for i in range(16):
            write(db, "user", "question", message_uid=f"u{i}")
            write(db, "assistant", "reply", message_uid=f"a{i}", finish_reason="stop")
        write(db, "user", "open", "other", message_uid="open")
        db.commit()
        async with application(make_app, "hermes", start="end", storage=storage) as app:
            assert not (await poll(app))["files"]
        db.execute("UPDATE messages SET active=0, compacted=0")
        db.execute("""
            INSERT INTO messages(session_id, role, content, timestamp, message_uid, finish_reason)
            SELECT session_id, role, content, timestamp, message_uid, finish_reason
            FROM messages WHERE id <= 3 OR id > 12 ORDER BY id
        """)
        db.commit()
        async with restart(app) as app:
            await poll(app)
            assert not await ready(app)
            write(db, "user", "question", message_uid="fresh")
            write(db, "assistant", "reply", message_uid="answer")
            write(db, "assistant", "late", "other", message_uid="late")
            db.commit()
            await poll(app)
            assert sorted(t["turn_id"] for t in await ready(app)) == ["fresh", "open"]
            assert not (await poll(app))["files"]


@pytest.mark.parametrize("start", ["beginning", "end"])
async def test_hermes_carried_uid_cannot_hide_an_edit(make_app, tmp_path, start):
    with hermes(tmp_path) as db:
        write(db, "user", "question", message_uid="same")
        write(db, "assistant", "reply", message_uid="answer")
        write(db, "user", "later", message_uid="latest")
        write(db, "assistant", "done", message_uid="last")
        db.commit()
        async with application(make_app, "hermes", start=start) as app:
            await poll(app)
            before = await ready(app)
            db.execute("UPDATE messages SET active=0 WHERE id <= 2")
            write(db, "user", "edited", message_uid="same")
            write(db, "assistant", "reply", message_uid="answer")
            db.commit()
            assert (await invoke(app, "watch_hermes")).metadata["collection"]["failed_files"] == 1
            assert await ready(app) == before


async def test_openclaw_tool_blocks_wait_for_the_final_answer(make_app, tmp_path):
    with openclaw(tmp_path) as db:
        event(db, 1, "user", "question")
        event(db, 2, "assistant", [{"type": "functionCall"}], stopReason="stop")
        for seq, kind in enumerate(("toolCall", "toolUse", "functionCall"), 3):
            event(db, seq, "assistant", [{"type": "text", "text": "checking"}, {"type": kind}], stopReason="stop")
        db.commit()
        async with application(make_app, "openclaw") as app:
            await poll(app, "openclaw")
            assert not await ready(app)
        event(db, 6, "toolResult", "output")
        event(db, 7, "assistant", "toolUse done", stopReason="stop")
        db.commit()
    async with restart(app) as app:
        await poll(app, "openclaw")
        assert not (await poll(app, "openclaw"))["files"]
        (turn,) = await ready(app)
        assert turn["ranges"] == [[1, 5]]
        path = tmp_path / "workspace/resource/openclaw/main.s1/messages.jsonl"
        rows = map(json.loads, path.read_text(encoding="utf-8").splitlines())
        assert [r["content"][0]["text"] for r in rows if r.get("phase") == "final_answer"] == ["toolUse done"]


async def test_hermes_large_bodies_are_limited_only_for_visible_rows(make_app, tmp_path):
    large = "x" * (21 << 20)
    with hermes(tmp_path) as db:
        write(db, "user", large, display_kind="hidden")
        write(db, "assistant", large, active=0)
        write(db, "user", large, display_metadata='{"model_only":true}')
        write(db, "assistant", large, _compressed_summary=1)
        write(db, "tool", large)
        db.commit()
        async with application(make_app, "hermes", start="end") as app:
            assert not (await poll(app))["files"]
            write(db, "user", "fresh", message_uid="fresh")
            write(db, "assistant", "done")
            db.commit()
            await poll(app)
            assert not (await poll(app))["files"]
            write(db, "user", large)
            write(db, "user", "healthy", "other", message_uid="other")
            write(db, "assistant", "reply", "other")
            db.commit()
            for _ in range(2):
                assert (await invoke(app, "watch_hermes")).metadata["collection"]["failed_files"] == 1
            assert [t["turn_id"] for t in await ready(app)] == ["fresh", "other"]


@pytest.mark.parametrize("start", ["end", "beginning"])
@pytest.mark.parametrize("same_time", [True, False])
@pytest.mark.parametrize("append_more", [False, True])
async def test_openclaw_reused_tail_keeps_only_the_unchanged_prefix(make_app, tmp_path, start, same_time, append_more):
    with openclaw(tmp_path) as db:
        for n in (1, 3):
            event(db, n, "user", "old")
            event(db, n + 1, "assistant", "past", stopReason="stop")
        db.commit()
        initial = [] if start == "end" else ["e1", "e3"]
        async with application(make_app, "openclaw", start=start) as app:
            await poll(app, "openclaw")
            assert [t["turn_id"] for t in await ready(app)] == initial
            # Truncate and refill in one transaction, between two observations.
            db.execute("DELETE FROM transcript_events WHERE seq >= 3")
            event(db, 3, "user", "new", uid="new")
            event(db, 4, "assistant", "reply", uid="reply", stopReason="stop", compressed=True)
            if not same_time:
                db.execute("UPDATE transcript_events SET created_at = created_at + 100 WHERE seq >= 3")
            if append_more:
                event(db, 5, "user", "later")
                event(db, 6, "assistant", "latest", stopReason="stop")
            db.commit()
            expected = [*initial, "new"] + (["e5"] if append_more else [])
            await poll(app, "openclaw")
            assert [t["turn_id"] for t in await ready(app)] == expected
        async with restart(app) as app:
            assert not (await poll(app, "openclaw"))["files"]
            assert [t["turn_id"] for t in await ready(app)] == expected


async def test_hermes_session_directory_is_not_message_identity(make_app, tmp_path):
    with hermes(tmp_path) as db:
        write(db, "user", "before", message_uid="u1")
        write(db, "assistant", "ok", message_uid="a1")
        db.commit()
        async with application(make_app, "hermes") as app:
            await poll(app)
        db.execute("UPDATE sessions SET cwd = '/work/next' WHERE id = 'mail'")
        write(db, "user", "after", message_uid="u2")
        write(db, "assistant", "ok", message_uid="a2")
        db.commit()
        async with restart(app) as app:
            await poll(app)
            assert [(t["turn_id"], t["working_directory"]) for t in await ready(app)] == [
                ("u1", "/work/mail"),
                ("u2", "/work/next"),
            ]
            db.execute("UPDATE messages SET content = 'changed' WHERE message_uid = 'u2'")
            write(db, "user", "another", message_uid="u3")
            db.commit()
            assert (await invoke(app, "watch_hermes")).metadata["collection"]["failed_files"] == 1
            assert [t["turn_id"] for t in await ready(app)] == ["u1", "u2"]


@pytest.mark.parametrize("withdraw", ["open", "turn", "previous", "reply"])
async def test_hermes_withdrawn_rows_do_not_own_new_replies(make_app, tmp_path, withdraw):
    with hermes(tmp_path) as db:
        for n in (1, 2):
            write(db, "user", "question", message_uid=f"u{n}")
            write(db, "assistant", "answer", message_uid=f"a{n}", finish_reason="stop")
        db.commit()
        async with application(make_app, "hermes", start="end") as app:
            await poll(app)
            if withdraw == "open":
                write(db, "user", "retracted", message_uid="retracted")
                db.commit()
                await poll(app)
            first = {"open": 5, "turn": 3, "previous": 1, "reply": 4}[withdraw]
            db.execute("UPDATE messages SET active=0 WHERE id >= ?", (first,))
            if withdraw == "previous":
                db.execute("""
                    INSERT INTO messages(session_id, role, content, timestamp, message_uid, finish_reason)
                    SELECT session_id, role, content, timestamp, message_uid, finish_reason
                    FROM messages WHERE id >= 3 ORDER BY id
                """)
            write(db, "user", "next", message_uid="next")
            write(db, "assistant", "ok", message_uid="ok")
            db.commit()
            await poll(app)
            assert [t["turn_id"] for t in await ready(app)] == ["next"]


@pytest.mark.parametrize("field", ["message_uid", "timestamp"])
async def test_hermes_unreadable_tail_does_not_block_another_session(make_app, tmp_path, field):
    with hermes(tmp_path) as db:
        write(db, "user", "old", message_uid="old")
        write(db, "assistant", "done")
        db.commit()
        async with application(make_app, "hermes", start="end") as app:
            await poll(app)
            write(db, "user", "question", message_uid="pending")
            db.execute(f"UPDATE messages SET {field}=CAST(x'ff' AS TEXT) WHERE id=3")
            write(db, "user", "healthy", "other", message_uid="other")
            write(db, "assistant", "answer", "other")
            db.commit()
            assert (await invoke(app, "watch_hermes")).metadata["collection"]["failed_files"] == 1
            assert [t["turn_id"] for t in await ready(app)] == ["other"]
        async with restart(app) as app:
            assert (await invoke(app, "watch_hermes")).metadata["collection"]["failed_files"] == 1
            db.execute("UPDATE messages SET message_uid='pending', timestamp=1767301200 WHERE id=3")
            write(db, "assistant", "repaired")
            db.commit()
            await poll(app)
            assert [t["turn_id"] for t in await ready(app)] == ["other", "pending"]


async def test_openclaw_oversized_tail_does_not_block_another_session(make_app, tmp_path):
    with openclaw(tmp_path) as db:
        event(db, 1, "user", "question")
        event(db, 2, "assistant", "answer", stopReason="stop")
        db.execute("INSERT INTO session_windows VALUES ('s2', 'agent:main:other', NULL)")
        db.execute("INSERT INTO transcript_events VALUES ('s2', 1, 1, ?, NULL, 0, 'user')", ("x" * (21 << 20),))
        db.commit()
        async with application(make_app, "openclaw") as app:
            result = await invoke(app, "watch_openclaw")
            assert result.metadata["collection"]["failed_files"] == 1
            assert [t["turn_id"] for t in await ready(app)] == ["e1"]


@pytest.mark.parametrize("removed", [3, 10])
async def test_openclaw_multi_turn_rewrite_cannot_import_an_excluded_prefix(make_app, tmp_path, removed):
    with openclaw(tmp_path) as db:

        def pair(n, prefix):
            event(db, n, "user", "q", uid=f"{prefix}{n}")
            event(db, n + 1, "assistant", "a", uid=f"{prefix}{n + 1}", stopReason="stop")

        for n in range(1, 25, 2):
            pair(n, "old")
        db.commit()
        async with application(make_app, "openclaw", start="end") as app:
            await poll(app, "openclaw")
            cutoff = 24 - 2 * removed
            db.execute("DELETE FROM transcript_events WHERE seq > ?", (cutoff,))
            for n in range(cutoff + 1, 25, 2):
                pair(n, "new")
            db.commit()
            (await app.component("connector", "local_openclaw")).max_records = 1
            first = await invoke(app, "watch_openclaw")
            if removed == 10:
                assert first.metadata["collection"]["failed_files"] == 1
                assert not await ready(app)
                return
            assert first.answer["has_more"]
        async with restart(app) as app:
            await poll(app, "openclaw")
            assert [t["turn_id"] for t in await ready(app)] == ["new19", "new21", "new23"]


@pytest.mark.parametrize("name", ["hermes", "openclaw"])
async def test_sqlite_temporary_rollback_preserves_initial_cutoff(make_app, tmp_path, name, storage):
    is_hermes = name == "hermes"
    path = tmp_path / ("hermes/state.db" if is_hermes else "openclaw/main/agent/openclaw-agent.sqlite")
    with (hermes if is_hermes else openclaw)(tmp_path) as db:
        for n in (1, 3, 5):
            if is_hermes:
                write(db, "user", "q", message_uid=f"e{n}")
                write(db, "assistant", "a", message_uid=f"e{n+1}")
            else:
                event(db, n, "user", "q")
                event(db, n + 1, "assistant", "a", stopReason="stop")
            db.commit()
            with closing(sqlite3.connect(tmp_path / f"{n}.db")) as copy:
                db.backup(copy)
                copy.execute("PRAGMA journal_mode=DELETE")

    (tmp_path / "3.db").replace(path)
    async with application(make_app, name, start="end", storage=storage) as app:
        await poll(app, name)
        (tmp_path / "1.db").replace(path)
        assert not (await poll(app, name))["has_more"]
        assert not await ready(app)
    (tmp_path / "5.db").replace(path)
    async with restart(app) as app:
        await poll(app, name)
        assert [turn["turn_id"] for turn in await ready(app)] == ["e5"]


@pytest.mark.parametrize("name", ["hermes", "openclaw"])
@pytest.mark.parametrize("first", [1, 3])
async def test_removed_sqlite_turn_keeps_later_history_excluded(make_app, tmp_path, storage, name, first):
    with (hermes if name == "hermes" else openclaw)(tmp_path) as db:

        def pair(n):
            if name == "hermes":
                write(db, "user", "question", message_uid=f"u{n}")
                write(db, "assistant", "answer", message_uid=f"a{n}")
            else:
                event(db, n, "user", "question", uid=f"u{n}")
                event(db, n + 1, "assistant", "answer", stopReason="stop")

        for n in (1, 3, 5):
            pair(n)
        db.commit()
        async with application(make_app, name, start="end", storage=storage) as app:
            assert not (await poll(app, name))["files"]
        db.execute(
            (
                "DELETE FROM messages WHERE id IN (?,?)"
                if name == "hermes"
                else "DELETE FROM transcript_events WHERE seq IN (?,?)"
            ),
            (first, first + 1),
        )
        pair(7)
        db.commit()
        async with restart(app) as app:
            (await app.component("connector", "local_" + name)).max_records = 1
            assert (await poll(app, name))["has_more"]
            assert not await ready(app)
        async with restart(app) as app:
            (await app.component("connector", "local_" + name)).max_records = 1
            for _ in range(6):
                if not (await poll(app, name))["has_more"]:
                    break
            assert [turn["turn_id"] for turn in await ready(app)] == ["u7"]


@pytest.mark.parametrize("change", ["missing_reply", "changed_reply", "replaced_middle", "renumbered"])
async def test_ambiguous_sqlite_history_pauses_before_delivery(make_app, tmp_path, change):
    with openclaw(tmp_path) as db:
        for n in (1, 3, 5):
            event(db, n, "user", "old")
            event(db, n + 1, "assistant", "past", stopReason="stop")
        db.commit()
        async with application(make_app, "openclaw", start="end") as app:
            await poll(app, "openclaw")
            if change in ("missing_reply", "changed_reply"):
                db.execute("DELETE FROM transcript_events WHERE seq=6")
                if change == "changed_reply":
                    event(db, 6, "assistant", "changed", uid="different", stopReason="stop")
            else:
                db.execute("DELETE FROM transcript_events WHERE seq IN (3,4)")
                if change == "renumbered":
                    db.execute("UPDATE transcript_events SET seq=seq-2 WHERE seq>=5")
                else:
                    event(db, 3, "user", "substitute", uid="replacement")
                    event(db, 4, "assistant", "different", uid="other", stopReason="stop")
            event(db, 7, "user", "new")
            event(db, 8, "assistant", "reply", stopReason="stop")
            db.commit()
            result = await invoke(app, "watch_openclaw")
            assert result.metadata["collection"]["failed_files"] == 1
            assert not await ready(app)


@pytest.mark.parametrize(("name", "turns"), [("openclaw", 2), ("openclaw", 5), ("hermes", 5)])
@pytest.mark.parametrize("remove", [False, True])
async def test_skipped_sqlite_message_cannot_return_under_a_new_position(
    make_app, tmp_path, storage, name, turns, remove
):
    is_hermes = name == "hermes"
    session = "mail" if is_hermes else "s1"
    with (hermes if is_hermes else openclaw)(tmp_path) as db:

        def pair(seq, uid, text, target=session):
            if is_hermes:
                write(db, "user", text, target, message_uid=uid)
                write(db, "assistant", "reply", target, message_uid=uid + "-answer", finish_reason="stop")
            else:
                event(db, seq, "user", text, session=target, uid=uid)
                event(db, seq + 1, "assistant", "reply", session=target, uid=uid + "-answer", stopReason="stop")

        # Five turns put the first pair outside the eight most recent rows.
        next_seq = turns * 2 + 1
        pair(1, "first", "excluded")
        for seq in range(3, next_seq, 2):
            pair(seq, f"e{seq}", "question")
        db.commit()
        async with application(make_app, name, start="end", storage=storage) as app:
            await poll(app, name)
            assert not await ready(app)
            if remove:
                db.execute(
                    "DELETE FROM messages WHERE id<=2" if is_hermes else "DELETE FROM transcript_events WHERE seq<=2"
                )
            pair(next_seq, "live", "question")  # Same content, fresh IDs.
            db.commit()
            await poll(app, name)
            (live,) = await ready(app)
            assert live["turn_id"] == "live"

        async with restart(app) as app:
            pair(next_seq + 2, "first", "excluded")
            if not is_hermes:
                db.execute("INSERT INTO session_windows VALUES ('other', 'agent:main:other', NULL)")
            pair(1, "first", "independent", target="other")
            db.commit()
            result = await invoke(app, "watch_" + name)
            other = "hermes/other" if is_hermes else "openclaw/main.other"
            assert [(t["session_key"], t["turn_id"]) for t in await ready(app)] == [
                (live["session_key"], "live"),
                (other, "first"),
            ]
            assert result.metadata["collection"]["failed_files"] == 1
            rows = await invoke(app, "shell", cmd=f"cat remefs://resource/{live['session_key']}/messages.jsonl")
            assert rows.success
            texts = [json.loads(line)["content"][0]["text"] for line in rows.answer.splitlines()]
            assert texts == ["question", "reply"]


async def test_openclaw_retry_keeps_the_original_history_boundary(make_app, tmp_path):
    with openclaw(tmp_path) as db:
        event(db, 1, "user", "old", compressed=True)
        event(db, 2, "assistant", "past", stopReason="stop")
        for seq in range(3, 11, 2):
            event(db, seq, "user", "history")
            event(db, seq + 1, "assistant", "answer", stopReason="stop")
        size = db.execute("SELECT event_utf8_bytes FROM transcript_events WHERE seq=1").fetchone()[0]
        db.execute("UPDATE transcript_events SET event_utf8_bytes=5000000 WHERE seq=1")
        db.commit()
        async with application(make_app, "openclaw", start="end") as app:
            result = await invoke(app, "watch_openclaw")
            assert result.metadata["collection"]["failed_files"] == 1
            assert not await ready(app)

        db.execute("UPDATE transcript_events SET event_utf8_bytes=? WHERE seq=1", (size,))
        event(db, 11, "user", "live")
        event(db, 12, "assistant", "reply", stopReason="stop")
        db.commit()
        async with restart(app) as app:
            await poll(app, "openclaw")
            assert [item["turn_id"] for item in await ready(app)] == ["e11"]


async def test_openclaw_history_survives_multiple_levels_of_baseline_pages(make_app, tmp_path):
    def start():
        return make_app(
            "default",
            jobs={"watch_openclaw": {"enabled": True}},
            components=storage_components("local", limits={"max_file_bytes": 4096}),
        )

    with openclaw(tmp_path) as db:
        # Even the list of page digests exceeds one 4 KiB file.
        for seq in range(1, 4001, 2):
            event(db, seq, "user", "old", compressed=seq == 1)
            event(db, seq + 1, "assistant", "answer", stopReason="stop")
        db.execute("UPDATE transcript_events SET message_role=NULL WHERE seq<=2")
        db.commit()
        async with start() as app:
            await poll(app, "openclaw")
            assert not await ready(app)

        db.execute("DELETE FROM transcript_events WHERE seq<=3992")
        event(db, 4001, "user", "live")
        event(db, 4002, "assistant", "answer", stopReason="stop")
        db.commit()
        async with restart(app) as app:
            await poll(app, "openclaw")
            assert [item["turn_id"] for item in await ready(app)] == ["e4001"]
            event(db, 4003, "user", "old", uid="e1")
            event(db, 4004, "assistant", "answer", uid="e2", stopReason="stop")
            db.commit()
            result = await invoke(app, "watch_openclaw")
            assert result.metadata["collection"]["failed_files"] == 1
            assert [item["turn_id"] for item in await ready(app)] == ["e4001"]


async def test_openclaw_archiving_an_earlier_turn_preserves_the_cutoff(make_app, tmp_path):
    with openclaw(tmp_path) as db:
        for n in (1, 3):
            event(db, n, "user", "old")
            event(db, n + 1, "assistant", "past", stopReason="stop")
        db.commit()
        async with application(make_app, "openclaw", start="end") as app:
            await poll(app, "openclaw")
            db.execute("UPDATE transcript_events SET event_json=NULL WHERE seq <= 2")
            event(db, 5, "user", "new")
            event(db, 6, "assistant", "answer", stopReason="stop")
            db.commit()
            await poll(app, "openclaw")
            assert [turn["turn_id"] for turn in await ready(app)] == ["e5"]


@pytest.mark.parametrize("field", ["position", "marks", "file", "stamp"])
async def test_damaged_sqlite_cursor_only_pauses_its_session(make_app, tmp_path, field):
    with hermes(tmp_path) as db:
        write(db, "user", "q", message_uid="first")
        write(db, "assistant", "a")
        db.commit()
        async with application(make_app, "hermes") as app:
            await poll(app)
        path = tmp_path / "workspace/resource/hermes/mail/cursor.json"
        saved = json.loads(path.read_bytes())
        del saved["cursor"][field]
        damaged = json.dumps(saved).encode()
        path.write_bytes(damaged)
        for session in ("mail", "other"):
            write(db, "user", "next", session=session, message_uid=session)
            write(db, "assistant", "done", session=session)
        db.commit()
        async with restart(app) as app:
            for _ in range(2):
                assert (await invoke(app, "watch_hermes")).metadata["collection"]["failed_files"] == 1
            assert [turn["turn_id"] for turn in await ready(app)] == ["first", "other"]
            assert path.read_bytes() == damaged


async def test_large_sqlite_baseline_survives_restart_with_a_small_file_limit(make_app, tmp_path, storage):
    def start():
        return make_app(
            "default",
            jobs={"watch_hermes": {"enabled": True}},
            components={
                **storage_components(storage, limits={"max_file_bytes": 4096}),
            },
        )

    with hermes(tmp_path) as db:
        for i in range(30):
            session = f"session-{i}"
            db.execute("INSERT INTO sessions(id,source) VALUES(?, 'cli')", (session,))
            write(db, "user", "old", session=session, message_uid=f"user-{i}")
            write(db, "assistant", "answer", session=session, message_uid=f"answer-{i}")
        db.commit()
        async with start() as app:
            await poll(app)
            assert not await ready(app)
        for i in (0, 29):
            write(db, "user", "new", session=f"session-{i}", message_uid=f"new-{i}")
            write(db, "assistant", "done", session=f"session-{i}")
        db.commit()
    async with restart(app) as app:
        await poll(app)
        assert sorted(turn["turn_id"] for turn in await ready(app)) == ["new-0", "new-29"]


@pytest.mark.parametrize("turns", [100, 150])
async def test_sftp_baseline_leaves_room_for_verification_on_restart(storage_workspace, tmp_path, turns):
    start, _ = storage_workspace

    async def collect(app):
        fs = await app.component("file_system", "default")
        fs.limits = fs.limits.model_copy(update={"max_total_read_bytes": 16384})
        await poll(app, "openclaw")
        return [turn["turn_id"] for turn in await ready(app)]

    with openclaw(tmp_path) as db:
        # Without verification headroom, either the root or a data page is too large to reopen.
        for seq in range(1, 2 * turns + 1, 2):
            event(db, seq, "user", "old")
            event(db, seq + 1, "assistant", "answer", stopReason="stop")
        db.commit()
        async with start("default", jobs={"watch_openclaw": {"enabled": True}}) as app:
            assert await collect(app) == []

        db.execute("INSERT INTO session_windows VALUES ('other', 'agent:main:other', NULL)")
        event(db, 1, "user", "new", session="other", uid="live")
        event(db, 2, "assistant", "reply", session="other", stopReason="stop")
        db.commit()
        async with restart(app) as app:
            assert await collect(app) == ["live"]
            assert await collect(app) == ["live"]


async def test_interrupted_baseline_publication_leaves_the_prior_cutoff(make_app, tmp_path, monkeypatch):
    from reme.plugins.file_system.runtime.files import ScopedFileOps

    with hermes(tmp_path) as db:
        write(db, "user", "past", message_uid="old")
        write(db, "assistant", "answer")
        db.commit()
        async with application(make_app, "hermes", start="end") as app:
            await poll(app)
            watcher = await app.component("connector", "local_hermes")
            journal = watcher.journal
            journal.fs.limits = journal.fs.limits.model_copy(update={"max_file_bytes": 4096})
            original = ScopedFileOps.write_bytes
            written = []

            async def interrupt(files, path, data, **kwargs):
                if path == journal.baseline_path:
                    raise OSError("interrupted publication")
                written.append(path)
                return await original(files, path, data, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(ScopedFileOps, "write_bytes", interrupt)
                with pytest.raises(OSError, match="interrupted publication"):
                    await journal.save_baseline(watcher.scope, {"state.db": {"test": "x" * 5000}})
            assert len(written) == 2
        write(db, "user", "new", message_uid="new")
        write(db, "assistant", "ok")
        db.commit()
    async with restart(app) as app:
        await poll(app)
        assert [turn["turn_id"] for turn in await ready(app)] == ["new"]


@pytest.mark.parametrize(
    "name,damage",
    [
        ("openclaw", "json"),
        ("openclaw", "zstd"),
        ("openclaw", "size"),
        ("openclaw", "blob"),
        ("hermes", "json"),
        ("hermes", "utf8"),
        ("hermes", "blob"),
        ("hermes", "timestamp"),
        ("hermes", "unicode"),
    ],
)
async def test_invalid_sqlite_event_breaks_only_its_turn(make_app, tmp_path, name, damage, caplog):
    with (hermes if name == "hermes" else openclaw)(tmp_path) as db:

        def add(seq, role, content):
            if name == "hermes":
                write(db, role, content, message_uid=f"e{seq}")
            else:
                event(db, seq, role, content, stopReason="stop")

        add(1, "user", "question")
        add(2, "assistant", "before")
        add(3, "user", "open")
        add(4, "assistant", "\0json:{broken" if damage == "json" else "bad")
        if damage == "unicode":
            db.execute("UPDATE messages SET content=? WHERE id=4", ('\0json:"\\ud800"',))
        elif damage == "timestamp":
            db.execute("UPDATE messages SET timestamp=1e400 WHERE id=4")
        elif damage == "blob":
            if name == "hermes":
                db.execute("UPDATE messages SET message_uid=x'00' WHERE id=4")
            else:
                db.execute("UPDATE transcript_events SET event_json=x'00' WHERE seq=4")
        elif damage == "size":
            db.execute(
                "UPDATE transcript_events SET event_json=NULL, event_zstd=x'00', event_utf8_bytes=-1 WHERE seq=4"
            )
        elif damage == "zstd":
            db.execute("UPDATE transcript_events SET event_json=NULL, event_zstd=x'00' WHERE seq=4")
        elif damage == "utf8":
            db.execute("UPDATE messages SET message_uid=CAST(x'ff' AS TEXT) WHERE id=4")
        elif name == "openclaw":
            db.execute("UPDATE transcript_events SET event_json='{' WHERE seq=4")
        db.commit()
        async with application(make_app, name) as app:
            assert (await invoke(app, "watch_" + name)).metadata["collection"]["failed_files"] == 1
            assert [t["turn_id"] for t in await ready(app)] == ["e1"]
        add(5, "assistant", "orphan")
        add(6, "user", "next")
        add(7, "assistant", "answer")
        db.commit()
        async with restart(app) as app:
            watcher = await app.component("connector", "local_" + name)
            watcher.max_records = 1
            assert (await poll(app, name))["has_more"]
            assert [t["turn_id"] for t in await ready(app)] == ["e1"]
            assert f"invalid record(s) in {name}/" in caplog.text
        async with restart(app) as app:
            for _ in range(2):
                await poll(app, name)
                assert [t["turn_id"] for t in await ready(app)] == ["e1", "e6"]
            add(8, "user", "later")
            add(9, "assistant", "ok")
            db.commit()
            await poll(app, name)
            assert [t["turn_id"] for t in await ready(app)] == ["e1", "e6", "e8"]
            transcript = next((tmp_path / f"workspace/resource/{name}").glob("*/messages.jsonl"))
            assert b"orphan" not in transcript.read_bytes()

"""Exercise the tool arguments returned by a real harness batch."""

import asyncio
import base64
import json
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from unittest.mock import AsyncMock

import pytest
from native_cases import collector_config, invoke, restart, storage_components

from reme import ReMe
from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.context.components.resource_store.harness import cleanup
from reme.plugins.context.schema.inbox import ExpiredSession
from reme.plugins.file_system.runtime.files import ScopedFileOps

IMAGES = [
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
    "iVBORw0KGgoAAAANSUhEUgAAAAMAAAACCAIAAAASFvFNAAAAEElEQVR4nGMQaPgHQQxwFgBXyAlV9mmW3QAAAABJRU5ErkJggg==",
]


def immediate_inboxes():
    return {
        "connector": {"local_codex": {"start_at": "beginning"}},
        "context_agent": {name: {"inbox": {"min_items": 1}} for name in ("auto_project", "auto_dream")},
    }


@pytest.mark.parametrize("job", ["run_auto_memory", "run_auto_dream", "run_auto_project"])
@pytest.mark.parametrize("single_recipient", [True, False])
async def test_harness_inbox_supplies_scoped_tool_arguments(make_app, tmp_path, job, single_recipient):
    source = tmp_path / "codex/2026/01/02/rollout-abc.jsonl"
    source.parent.mkdir(parents=True)
    events = [{"type": "session_meta", "payload": {"id": "abc", "cwd": "/work/mailer"}}]
    for turn_id, images in [("none", []), ("one", IMAGES[:1]), ("many", [*IMAGES, IMAGES[0]])]:
        user = dict(type="user_message", turn_id=turn_id, message=turn_id, images=images)
        done = dict(type="task_complete", turn_id=turn_id, last_agent_message="done")
        events.extend({"type": "event_msg", "payload": payload} for payload in (user, done))
    source.write_text("".join(json.dumps(event) + "\n" for event in events))
    expected = [
        {"path": f"remefs://resource/codex/abc/images/{sha256(base64.b64decode(raw)).hexdigest()}.png"}
        for raw in IMAGES
    ]
    options = immediate_inboxes()
    agent_name = job.removeprefix("run_")
    if single_recipient:
        options["connector"]["local_codex"]["recipients"] = [agent_name]
    async with make_app("default", components=options) as app:
        if job == "run_auto_project":
            assert (
                await invoke(app, "manage_project", action="bind", project_name="mailer", paths=["/work/mailer"])
            ).success
            task = await invoke(
                app, "manage_project", action="update_task", project_name="mailer", task="Review {path}."
            )
            assert task.success
        assert (await invoke(app, "watch_codex")).success
        agent = await app.component("context_agent", agent_name)
        other = tmp_path / "workspace/resource/codex/abc/images/other.png"
        other.write_bytes(base64.b64decode(IMAGES[0]))

        async def reply(query, *, injected_job_kwargs):
            if job == "run_auto_project":
                assert query == "Review remefs://project/mailer/SUMMARY.md."
            assert injected_job_kwargs["_context_agent"] == agent_name
            note_image = agent.active.path.parent.child("note.png")
            (tmp_path / "workspace" / note_image.relative).write_bytes(other.read_bytes())
            assert (await invoke(app, "view_image", path=str(note_image), **injected_job_kwargs)).success
            assert (await invoke(app, "view_image", **expected[0], **injected_job_kwargs)).success
            inbox = await invoke(app, "read_inbox", **injected_job_kwargs)
            assert inbox.success, inbox.answer
            none, one, many = inbox.answer["items"]
            assert "reme_view_image" not in none
            assert one["reme_view_image"] == expected[:1]
            assert many["reme_view_image"] == expected
            for item in inbox.answer["items"]:
                assert set(item["reme_shell"]) == {"cmd"}
                assert "reme_shell.cmd" not in item and "reme_view_image.path" not in item
                text = await invoke(app, "shell", **item["reme_shell"], **injected_job_kwargs)
                assert text.success and item["turn_id"] in text.answer
                for image in item.get("reme_view_image", []):
                    preview = await invoke(app, "view_image", **image, **injected_job_kwargs)
                    assert preview.success and preview.answer["image_url"].startswith("data:image/png;base64,")
            invalid = await invoke(
                app, "shell", **none["reme_shell"], expected_generation="manual", **injected_job_kwargs
            )
            assert not invalid.success and "expected_generation" in invalid.metadata["error"]["message"]
            assert "file_system" not in invalid.metadata
            original = none["reme_shell"]["cmd"]
            none["reme_shell"]["cmd"] = "sed -n '1,6p' remefs://resource/codex/abc/messages.jsonl"
            one["reme_view_image"][0]["path"] = "remefs://resource/codex/abc/images/other.png"
            expanded = await invoke(app, "shell", **none["reme_shell"], **injected_job_kwargs)
            assert expanded.success and all(name in expanded.answer for name in ("none", "one", "many"))
            assert (await invoke(app, "view_image", **one["reme_view_image"][0], **injected_job_kwargs)).success
            reread = await invoke(app, "read_inbox", **injected_job_kwargs)
            assert reread.answer["items"][0]["reme_shell"] == {"cmd": original}
            assert reread.answer["items"][1]["reme_view_image"] == expected[:1]
            return {"status": "completed"}

        agent.agent_wrapper.reply = reply
        result = await invoke(app, job)
        assert result.success and result.answer["status"] == "completed", result.answer


def write_session(tmp_path, key, *, cwd=None, turn=None, images=()):
    source = tmp_path / f"codex/2026/01/02/rollout-{key}.jsonl"
    source.parent.mkdir(parents=True, exist_ok=True)
    events = []
    if not source.exists():
        events.append({"type": "session_meta", "payload": {"id": key, "cwd": cwd}})
    question = {"images": images} if images else {"message": "question"}
    for payload in (
        dict(type="user_message", turn_id=turn or key, **question),
        dict(type="task_complete", turn_id=turn or key, last_agent_message="done"),
    ):
        events.append({"type": "event_msg", "payload": payload})
    with source.open("a") as stream:
        stream.writelines(json.dumps(event) + "\n" for event in events)


async def acknowledge_turn(app, turn):
    for name in ("auto_memory", "auto_dream", "auto_project"):
        box = (await app.component("context_agent", name)).inbox
        (ref,) = (await box.state())["ready"]
        assert ref["item"]["turn_id"] == turn
        await box.ack([ref])


async def read_sources(app, injected_job_kwargs, items):
    for item in items:
        result = await invoke(app, "shell", **item["reme_shell"], **injected_job_kwargs)
        assert result.success and not result.metadata["reme_shell"]["truncated"], result.answer


async def test_sftp_full_inbox_can_be_acknowledged_after_restart(storage_workspace, tmp_path):
    start, _ = storage_workspace
    config = collector_config(tmp_path, subscribe=True)

    def inbox(app):
        box = app.loaded_component("context_agent", "auto_memory").inbox
        fs = box.file_system
        fs.limits = fs.limits.model_copy(update={"max_total_read_bytes": 16384})
        return box

    async with start(config) as app:
        box = inbox(app)
        assert (await invoke(app, "watch_codex")).success
        for index in range(15):
            write_session(tmp_path, f"session-{index:02d}")
        result = await invoke(app, "watch_codex")
        accepted = (await box.state())["ready"]
        assert 1 < len(accepted) < 15
        assert result.metadata["collection"]["failed_files"] == 15 - len(accepted)

    async with start(config) as app:
        box = inbox(app)
        assert (await box.state())["ready"] == accepted
        await box.ack(accepted[:1])
        await box.ack(accepted[1:])
        assert not await box.has_pending()
        assert (await invoke(app, "watch_codex")).success
        retried = (await box.state())["ready"]
        assert len(retried) == 15 - len(accepted)
        assert len({ref["item"]["session_key"] for ref in accepted + retried}) == 15


async def test_full_inbox_reclaims_only_retired_receipts(make_app, tmp_path, monkeypatch):
    from reme.plugins.file_system.runtime.records import encode_record

    write_session(tmp_path, "first")
    async with make_app("default", components=immediate_inboxes()) as app:
        assert (await invoke(app, "watch_codex")).success
        await acknowledge_turn(app, "first")
        with monkeypatch.context() as patch:
            patch.setattr(cleanup, "cutoff_time", lambda days: float("inf"))
            assert (await invoke(app, "cleanup_resources")).success

        write_session(tmp_path, "other")
        assert (await invoke(app, "watch_codex")).success
        box = (await app.component("context_agent", "auto_memory")).inbox
        (other,) = (await box.state())["ready"]
        await acknowledge_turn(app, "other")
        state = await box.state()
        assert len(state["acked"]) == 2
        # One more turn fits only after reclaiming the retired session's receipt.
        box.enqueue(state, other["item"])
        limit = len(encode_record(state)) - 20
        monkeypatch.setattr("reme.plugins.context.components.inbox.batch.record_capacity", lambda *a, **kw: limit)
        write_session(tmp_path, "third")
        assert not (await invoke(app, "watch_codex")).answer["failed_files"]
        state = await box.state()
        assert list(state["acked"]) == [box._key(other["item"])]
        assert [ref["item"]["turn_id"] for ref in state["ready"]] == ["third"]


async def test_restart_keeps_citations_and_pending_turns(make_app, tmp_path, monkeypatch):
    write_session(tmp_path, "first")
    workspace = tmp_path / "workspace"
    path = workspace / "resource/codex/first/messages.jsonl"
    meta = path.with_name("meta.json")
    async with make_app("default", components=immediate_inboxes()) as app:
        assert (await invoke(app, "watch_codex")).success
        inbox = (await app.component("context_agent", "auto_memory")).inbox
        refs = (await inbox.state())["ready"]
        (item,) = await inbox.read(refs)
        citation = item["reme_shell"]
        original = await invoke(app, "shell", **citation)
        assert original.success
        metadata = meta.read_bytes()
        messages = path.read_bytes()

    async with restart(app) as app:
        current = await invoke(app, "shell", **citation)
        assert current.success and current.answer == original.answer
        wrong = await invoke(app, "shell", **item["reme_shell"], expected_generation="other")
        assert not wrong.success and "expected_generation" in wrong.metadata["error"]["message"]
        assert (await invoke(app, "watch_codex")).success
        inbox = (await app.component("context_agent", "auto_memory")).inbox
        assert [row.ref async for row in inbox.deliveries(refs)] == refs
        assert await inbox.read(refs) == [item]
        assert meta.read_bytes() == metadata
        assert (await inbox.state())["ready"] == refs

        monkeypatch.setattr(cleanup, "cutoff_time", lambda days: float("inf"))
        assert (await invoke(app, "cleanup_resources")).answer == {"deleted": [item["resource_path"]]}
        path.write_bytes(messages)
        expired = await invoke(app, "shell", **citation)
        assert expired.success
        assert (await invoke(app, "cleanup_resources")).answer == {"deleted": []}
        assert path.exists()


async def test_session_checks_identity_and_digest(make_app, tmp_path, monkeypatch):
    write_session(tmp_path, "first")
    async with make_app("default", components=immediate_inboxes()) as app:
        assert (await invoke(app, "watch_codex")).success
        inbox = (await app.component("context_agent", "auto_memory")).inbox
        refs = (await inbox.state())["ready"]
        (item,) = await inbox.read(refs)
        citation = item["reme_shell"]
        storage = inbox.file_system.storage
        path = tmp_path / "workspace/resource/codex/first/messages.jsonl"
        meta = path.with_name("meta.json")
        record = json.loads(meta.read_bytes())
        record["change_token"] = "previous-instance"
        meta.write_text(json.dumps(record), encoding="utf-8")
        expired = await invoke(app, "shell", **citation)
        assert expired.success
        with pytest.raises(ExpiredSession, match="Session changed or expired"):
            await inbox.read(refs)

        stat = storage.stat

        async def no_token(path):
            return replace(await stat(path), change_token=None)

        monkeypatch.setattr(storage, "stat", no_token)
        from reme.core.schema.file_path import BackendPath

        source = BackendPath(("resource", "codex", "first", "messages.jsonl"))
        record["change_token"] = f"sha256:{path.stat().st_size}:{sha256(path.read_bytes()).hexdigest()}"
        meta.write_text(json.dumps(record), encoding="utf-8")
        assert (await invoke(app, "shell", **citation)).success
        assert await inbox.read(refs) == [item]
        monkeypatch.setattr(storage, "stat", stat)

        path.write_bytes(path.read_bytes().replace(b"question", b"modified"))
        record["change_token"] = (await storage.stat(source)).change_token
        meta.write_text(json.dumps(record), encoding="utf-8")
        expired = await invoke(app, "shell", **citation)
        assert expired.success
        with pytest.raises(ExpiredSession, match="Session changed or expired"):
            await inbox.read(refs)


async def test_partial_read_does_not_block_writes_reminders_or_ack(make_app, tmp_path, storage):
    options = immediate_inboxes()
    options.update(storage_components(storage))
    write_session(tmp_path, "one")
    write_session(tmp_path, "two")
    async with make_app("default", components=options) as app:
        assert (await invoke(app, "watch_codex")).success
        agent = await app.component("context_agent", "auto_dream")

        async def reply(query, *, injected_job_kwargs):
            batch = await invoke(app, "read_inbox", **injected_job_kwargs)
            items = batch.answer["items"]
            assert len(items) == 2
            await read_sources(app, injected_job_kwargs, items[:1])
            note = agent.active.path.parent.child("note.md")
            write = await invoke(app, "shell", cmd=f"echo update > {note}", **injected_job_kwargs)
            assert write.success, write.answer
            notice = await invoke(
                app, "reminder_outbox", action="add", priority="P1", content="Review", **injected_job_kwargs
            )
            assert notice.success, notice.answer
            return {"status": "completed"}

        agent.agent_wrapper.reply = AsyncMock(side_effect=reply)
        assert await agent.run() == "completed"
        agent.agent_wrapper.reply.assert_awaited_once()
        assert not await agent.inbox.has_pending()


async def test_long_source_parts_are_scoped_and_truncation_does_not_force_retry(make_app, tmp_path, monkeypatch):
    options = immediate_inboxes()
    options["connector"]["local_codex"]["max_message_chars"] = 100000
    write_session(tmp_path, "long")
    log = next((tmp_path / "codex").rglob("*.jsonl"))
    text = log.read_text(encoding="utf-8")
    log.write_text(text.replace("question", "长🍀" * 11000), encoding="utf-8")
    async with make_app("default", components=options) as app:
        assert not (await invoke(app, "watch_codex")).answer["failed_files"]
        write_session(tmp_path, "short")
        assert not (await invoke(app, "watch_codex")).answer["failed_files"]
        agent = await app.component("context_agent", "auto_memory")
        shell = agent.file_system.shell
        outputs = []

        async def truncate(request, **kwargs):
            result = await shell(request, **kwargs)
            if request.cmd.startswith("cat "):
                return result.model_copy(update={"truncated": True})
            return result

        monkeypatch.setattr(agent.file_system, "shell", truncate)

        async def reply(query, *, injected_job_kwargs):
            batch = await invoke(app, "read_inbox", **injected_job_kwargs)
            rows = batch.answer["items"]
            if rows[0]["session_id"] == "short":
                await read_sources(app, injected_job_kwargs, rows)
                outputs.append("short")
                return {"status": "completed"}
            assert len(rows) == 3
            cmd = rows[0]["reme_shell"]["cmd"]
            fragment = cmd.split()[-1]

            @contextmanager
            def bound_shell(**limits):
                job = agent.tool("file-system.shell")
                kwargs = {"injected_job_kwargs": {**injected_job_kwargs, **limits}}
                with agent.agent_wrapper._invocation(kwargs) as options:
                    yield next(tool for tool in options["bound_tools"] if tool.job is job)

            skill = "remefs://skills/builtin/reme-record/SKILL.md"
            with bound_shell(_allowed_paths=[fragment, skill]) as limited:
                assert not (await limited.invoke({"cmd": cmd})).success
                assert (await limited.invoke({"cmd": f"cat {skill}"})).success
            assert rows[0]["ranges"] == rows[1]["ranges"] == [[1, 1]]
            chunks = []
            with bound_shell() as tool:
                for row in rows:
                    result = await tool.invoke(row["reme_shell"])
                    assert result.success, result.answer
                    if row["reme_shell"]["cmd"] == cmd:
                        assert result.metadata["reme_shell"]["truncated"]
                    chunks.append(result.metadata["reme_shell"]["stdout"])
            outputs.append("".join(chunks).encode())
            return {"status": "completed"}

        agent.agent_wrapper.reply = reply
        assert await agent.run() == "completed"
        assert outputs == [(tmp_path / "workspace/resource/codex/long/messages.jsonl").read_bytes(), "short"]
        assert not await agent.inbox.has_pending()
        assert not list((tmp_path / "workspace/resource").glob("inbox-*"))


@pytest.mark.parametrize("budget", ["manifest", "source"])
async def test_over_budget_session_keeps_order_and_allows_other_sessions(make_app, tmp_path, budget):
    options = immediate_inboxes()
    options["connector"]["local_codex"]["max_message_chars"] = 100000
    options["file_system"] = {"default": {"limits": {"display_bytes": 1024}}}
    options["context_agent"]["auto_memory"] = {"inbox": {"batch_max_bytes": 1024}}
    write_session(tmp_path, "long")
    log = next((tmp_path / "codex").rglob("*.jsonl"))
    log.write_text(log.read_text().replace("question", "x" * 90000))
    async with make_app("default", components=options) as app:
        assert not (await invoke(app, "watch_codex")).answer["failed_files"]
        append_turn(tmp_path, "long", "later")
        write_session(tmp_path, "short")
        assert not (await invoke(app, "watch_codex")).answer["failed_files"]
        agent = await app.component("context_agent", "auto_memory")
        if budget == "source":
            fs = agent.file_system
            fs.limits = fs.limits.model_copy(update={"max_total_read_bytes": 32768})
        seen = []

        async def reply(query, *, injected_job_kwargs):
            result = await invoke(app, "read_inbox", **injected_job_kwargs)
            rows = result.answer["items"]
            seen.extend(row["session_id"] for row in rows)
            await read_sources(app, injected_job_kwargs, rows)
            return {"status": "completed"}

        agent.agent_wrapper.reply = reply
        if budget == "source":
            assert await agent.run() == "completed"
        else:
            with pytest.raises(FileSystemError, match="part list"):
                await agent.run()
        assert seen == ["short"]
        pending = (await agent.inbox.state())["ready"]
        assert [r["item"]["turn_id"] for r in pending] == ["long", "later"]


@pytest.mark.parametrize(
    "damage", ["edit", "delete", "missing_meta", "invalid_meta", "large_int", "generation", "turn"]
)
async def test_stale_turn_does_not_block_next_session(make_app, tmp_path, damage, subtests):
    write_session(tmp_path, "first")
    async with make_app("default", components=immediate_inboxes()) as app:
        assert (await invoke(app, "watch_codex")).success
        write_session(tmp_path, "next")
        assert (await invoke(app, "watch_codex")).success
        root = tmp_path / "workspace/resource/codex"
        if damage == "edit":
            assert (
                await invoke(
                    app, "shell", cmd="sed -i 's/question/changed/' remefs://resource/codex/first/messages.jsonl"
                )
            ).success
        elif damage == "delete":
            (root / "first/messages.jsonl").unlink()
        elif damage == "missing_meta":
            (root / "first/meta.json").unlink()
        elif damage == "invalid_meta":
            (root / "first/meta.json").write_text("{")
        elif damage == "large_int":
            (root / "first/meta.json").write_text("9" * 5000)
        elif damage == "generation":
            meta = root / "first/meta.json"
            meta.write_text(json.dumps({**json.loads(meta.read_text()), "generation": "new"}))

        for name in ("auto_memory", "auto_dream"):
            with subtests.test(agent=name):
                await check_next_session(app, await app.component("context_agent", name), damage)


async def check_next_session(app, agent, damage):
    inbox = agent.inbox
    _, second = (await inbox.state())["ready"]
    if damage == "turn":
        await inbox.update_state(lambda state: state["ready"][0]["item"].update(turn_id="old"))

    async def reply(query, *, injected_job_kwargs):
        result = await invoke(app, "read_inbox", **injected_job_kwargs)
        assert result.success
        assert [item["session_id"] for item in result.answer["items"]] == ["next"]
        assert (await inbox.state())["ready"] == [second]
        await read_sources(app, injected_job_kwargs, result.answer["items"])
        return {"status": "completed"}

    agent.agent_wrapper.reply = AsyncMock(side_effect=reply)
    assert await agent.run() == "completed"
    agent.agent_wrapper.reply.assert_awaited_once()
    assert not await inbox.has_pending()
    assert (await inbox.state())["acked"] == {inbox._key(second["item"]): second["item"]["ranges"]}


@pytest.mark.parametrize("name", ["meta.json", "messages.jsonl", "images"])
async def test_unreadable_session_stays_queued_without_blocking_others(make_app, tmp_path, name):
    write_session(tmp_path, "first", images=IMAGES[:1])
    async with make_app("default", components=immediate_inboxes()) as app:
        assert (await invoke(app, "watch_codex")).success
        agent = await app.component("context_agent", "auto_memory")
        (first,) = (await agent.inbox.state())["ready"]
        write_session(tmp_path, "healthy")
        assert (await invoke(app, "watch_codex")).success
        path = tmp_path / "workspace/resource/codex/first" / name
        original = path.rename(path.with_suffix(".saved"))
        if name == "images":
            path.write_bytes(b"blocked")
        else:
            path.mkdir()
        seen = []

        async def reply(query, *, injected_job_kwargs):
            batch = await invoke(app, "read_inbox", **injected_job_kwargs)
            items = batch.answer["items"]
            await read_sources(app, injected_job_kwargs, items)
            seen.extend(item["turn_id"] for item in items)
            return {"status": "completed"}

        agent.agent_wrapper.reply = reply
        assert await agent.run() == "completed"
        assert seen == ["healthy"]
        assert (await agent.inbox.state())["ready"] == [first]
        with pytest.raises(FileSystemError):
            await agent.inbox.read([first])
        if name == "images":
            path.unlink()
        else:
            path.rmdir()
        original.rename(path)
        # A rename changes the storage token. Let the watcher verify the original prefix.
        append_turn(tmp_path, "first", "later")
        assert (await invoke(app, "watch_codex")).success
        assert await agent.run() == "completed"
        assert seen == ["healthy", "first", "later"]
        assert not await agent.inbox.has_pending()


async def test_transient_read_retries_and_all_expired_skip(make_app, tmp_path, monkeypatch):
    write_session(tmp_path, "first")
    async with make_app("default", components=immediate_inboxes()) as app:
        agent = await app.component("context_agent", "auto_memory")
        agent.agent_wrapper.reply = AsyncMock()
        assert (await invoke(app, "watch_codex")).success
        inbox = agent.inbox
        before = await inbox.state()
        read_blob = ScopedFileOps.read_blob

        async def conflict(files, path, **kwargs):
            if path.parent.name == "first" and path.name == "messages.jsonl":
                raise FileSystemError("file_conflict", "concurrent change")
            return await read_blob(files, path, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(ScopedFileOps, "read_blob", conflict)
            with pytest.raises(FileSystemError, match="concurrent change"):
                await agent.run()
        assert await inbox.state() == before
        assert list((await inbox.snapshot(agent.memory_dir)).values()) == [before["ready"]]
        (tmp_path / "workspace/resource/codex/first/messages.jsonl").unlink()
        assert await agent.run() == "skipped"
        agent.agent_wrapper.reply.assert_not_awaited()
        assert not await inbox.has_pending()
        assert not (await inbox.state()).get("acked")
    async with restart(app) as app:
        assert not await (await app.component("context_agent", "auto_memory")).inbox.has_pending()


async def test_take_waits_for_watcher_commit(make_app, tmp_path, monkeypatch):
    write_session(tmp_path, "first")
    async with make_app("default", components=immediate_inboxes()) as app:
        assert (await invoke(app, "watch_codex")).success
        inbox = (await app.component("context_agent", "auto_memory")).inbox
        before = await inbox.state()
        path = tmp_path / "workspace/resource/codex/first/meta.json"
        metadata = path.read_bytes()
        waiting = asyncio.Event()
        guard = inbox.file_system.storage.resource_lock
        acquire = guard.acquire

        async def signal():
            waiting.set()
            return await acquire()

        monkeypatch.setattr(guard, "acquire", signal)
        async with asyncio.timeout(5):
            task = asyncio.create_task(anext(inbox.deliveries(before["ready"])))
            async with guard:
                waiting.clear()
                path.write_text("{}")
                await waiting.wait()
                assert not task.done()
                path.write_bytes(metadata)
            assert (await task).ref == before["ready"][0]
        assert await inbox.state() == before


@pytest.mark.parametrize("name", ["auto_memory", "auto_dream", "auto_project"])
async def test_completed_batch_without_reads_stays_acknowledged_after_restart(make_app, tmp_path, name):
    write_session(tmp_path, "unread", cwd="/work/mail")
    async with make_app("default", components=immediate_inboxes()) as app:
        if name == "auto_project":
            result = await invoke(app, "manage_project", action="bind", project_name="mail", paths=["/work/mail"])
            assert result.success
        assert (await invoke(app, "watch_codex")).success
        agent = await app.component("context_agent", name)
        assert await agent.inbox.has_pending()
        agent.agent_wrapper.reply = AsyncMock(return_value={"status": "completed"})
        assert await agent.run() == "completed"
        agent.agent_wrapper.reply.assert_awaited_once()
        assert not await agent.inbox.has_pending()

    async with restart(app) as app:
        assert (await invoke(app, "watch_codex")).success
        agent = await app.component("context_agent", name)
        assert not await agent.inbox.has_pending()


async def test_trigger_counts_are_per_destination(make_app, tmp_path):
    config = {"connector": {"local_codex": {"start_at": "beginning"}}}
    async with make_app("default", components=config) as app:
        for name, paths in (("mail", ["/a", "/b"]), ("other", ["/c"])):
            assert (await invoke(app, "manage_project", action="bind", project_name=name, paths=paths)).success
        agents = {agent.name: agent for agent in (await app.component("connector", "local_codex")).recipients}
        calls = []

        async def reply(query, *, injected_job_kwargs):
            agent = agents[injected_job_kwargs["_context_agent"]]
            result = await invoke(app, "read_inbox", **injected_job_kwargs)
            assert result.success, result.answer
            await read_sources(app, injected_job_kwargs, result.answer["items"])
            calls.append((agent.active.path.parent.relative, {it["session_id"] for it in result.answer["items"]}))
            return {"status": "completed"}

        for agent in agents.values():
            agent.agent_wrapper.reply = reply
        for i, cwd in enumerate(["/a", "/b", "/b", "/c", "/c"]):
            write_session(tmp_path, f"s{i}", cwd=cwd)
        assert (await invoke(app, "watch_codex")).success
        assert await agents["auto_project"].run() == "skipped"
        assert await agents["auto_dream"].run() == "completed"
        assert calls.pop() == ("global", {f"s{i}" for i in range(5)})
        assert await agents["auto_memory"].run() == "completed"
        assert sorted(calls) == [(f"session/codex/s{i}", {f"s{i}"}) for i in range(5)]
        calls.clear()
        write_session(tmp_path, "s5", cwd="/b/work")
        write_session(tmp_path, "s6", cwd="/a")
        assert (await invoke(app, "watch_codex")).success
        assert await agents["auto_project"].run() == "completed"
        assert calls == [("project/mail", {"s0", "s1", "s2", "s5", "s6"})]
        state = await agents["auto_project"].inbox.state()
        assert {ref["item"]["session_key"] for ref in state["ready"]} == {"codex/s3", "codex/s4"}
        assert await agents["auto_dream"].run() == "skipped"


def append_turn(tmp_path, session, turn):
    source = tmp_path / f"codex/2026/01/02/rollout-{session}.jsonl"
    with source.open("a", encoding="utf-8") as log:
        for payload in (
            {"type": "user_message", "turn_id": turn, "message": "another question"},
            {"type": "task_complete", "turn_id": turn, "last_agent_message": "another answer"},
        ):
            log.write(json.dumps({"type": "event_msg", "payload": payload}) + "\n")


async def test_interrupted_append_defers_only_the_uncommitted_session(make_app, tmp_path, monkeypatch):
    from reme.plugins.context.components.connector.harness import journal

    write_session(tmp_path, "first")
    async with make_app("default", components=immediate_inboxes()) as app:
        inbox = (await app.component("context_agent", "auto_memory")).inbox
        assert (await invoke(app, "watch_codex")).success
        (first,) = (await inbox.state())["ready"]
        append_turn(tmp_path, "first", "second")
        write_session(tmp_path, "healthy")
        save = journal.save

        async def interrupt(files, path, data, previous):
            if path.parent.name == "first" and path.name == "meta.json":
                raise OSError("Interrupted metadata write")
            return await save(files, path, data, previous)

        with monkeypatch.context() as patch:
            patch.setattr(journal, "save", interrupt)
            assert (await invoke(app, "watch_codex")).metadata["collection"]["failed_files"] == 1
        refs = (await inbox.state())["ready"]
        assert [row.ref async for row in inbox.deliveries(refs)] == refs[1:]
        assert (await inbox.state())["ready"] == refs
        result = await invoke(
            app,
            "shell",
            cmd="cat remefs://resource/codex/first/messages.jsonl",
            expected_generation=first["item"]["generation"],
        )
        assert not result.success and "expected_generation" in result.metadata["error"]["message"]
        path = tmp_path / "workspace/resource/codex/first/messages.jsonl"
        pending = path.read_bytes()
        path.write_bytes(pending + pending.splitlines(keepends=True)[-1])
        assert (await invoke(app, "watch_codex")).metadata["collection"]["failed_files"] == 1
        assert (await inbox.state())["ready"] == refs
        path.write_bytes(pending)

    async with restart(app) as app:
        inbox = (await app.component("context_agent", "auto_memory")).inbox
        for _ in range(2):
            assert (await invoke(app, "watch_codex")).answer["failed_files"] == 0
        refs = (await inbox.state())["ready"]
        assert refs[0] == first
        assert [row.ref["item"]["turn_id"] async for row in inbox.deliveries(refs)] == ["first", "healthy", "second"]


@pytest.mark.parametrize("change", ["rewrite", "replaced", "retire", "append"])
async def test_ack_revalidates_read_turn_after_file_writes(make_app, tmp_path, change):
    write_session(tmp_path, "first")
    async with make_app("default", components=immediate_inboxes()) as app:
        assert (await invoke(app, "watch_codex")).success
        agent = await app.component("context_agent", "auto_memory")
        before = await agent.inbox.state()

        async def reply(query, *, injected_job_kwargs):
            batch = await invoke(app, "read_inbox", **injected_job_kwargs)
            await read_sources(app, injected_job_kwargs, batch.answer["items"])
            if change == "append":
                append_turn(tmp_path, "first", "second")
                assert (await invoke(app, "watch_codex")).success
            elif change == "retire":
                meta = tmp_path / "workspace/resource/codex/first/meta.json"
                meta.write_text(json.dumps({**json.loads(meta.read_bytes()), "change_token": None}), encoding="utf-8")
            else:
                result = await invoke(
                    app, "shell", cmd="sed -i 's/question/modified/' remefs://resource/codex/first/messages.jsonl"
                )
                assert result.success
                if change == "replaced":
                    # Even a consistent replacement with the same turn ID and line numbers
                    # is different from the messages the model read.
                    path = tmp_path / "workspace/resource/codex/first/messages.jsonl"
                    meta = path.with_name("meta.json")
                    record = json.loads(meta.read_bytes())
                    record["digest"] = sha256(path.read_bytes()).hexdigest()
                    meta.write_text(json.dumps(record), encoding="utf-8")
            patch = f"*** Begin Patch\n*** Update File: {agent.active.path}\n@@\n+saved\n*** End Patch"
            assert (await invoke(app, "apply_patch", patch=patch, **injected_job_kwargs)).success
            return {"status": "completed"}

        agent.agent_wrapper.reply = AsyncMock(side_effect=reply)
        if change == "append":
            assert await agent.run() == "completed"
            state = await agent.inbox.state()
            assert [row["item"]["turn_id"] for row in state["ready"]] == ["second"]
            assert list(state["acked"].values()) == [[[1, 2]]]
        else:
            with pytest.raises(PermissionError):
                await agent.run()
            assert await agent.inbox.state() == before
        note = await invoke(app, "shell", cmd="cat remefs://session/codex/first/SUMMARY.md")
        assert note.success and note.answer.count("saved") == 1
        agent.agent_wrapper.reply.assert_awaited_once()


@pytest.mark.parametrize("retire", [True, False])
async def test_ttl_expires_managed_copies_independently_of_pending_turns(
    make_app, tmp_path, monkeypatch, storage, retire
):
    def cutoff(days):
        return float("inf") if (days == 90) == retire else 0

    monkeypatch.setattr(cleanup, "cutoff_time", cutoff)
    options = immediate_inboxes()
    options.update(storage_components(storage))
    for key in ("finished", "pending"):
        write_session(tmp_path, key, images=IMAGES[:1] * 2)
    async with make_app("default", components=options) as app:
        assert (await invoke(app, "watch_codex")).success
        image = sha256(base64.b64decode(IMAGES[0])).hexdigest() + ".png"
        root = "remefs://resource/codex"
        for name in ("auto_memory", "auto_dream", "auto_project"):
            box = (await app.component("context_agent", name)).inbox
            refs = (await box.state())["ready"]
            hints = await box.read(refs)
            assert {h["turn_id"] for h in hints} == {"finished", "pending"}
            for hint in hints:
                key = hint["turn_id"]
                assert hint["reme_view_image"] == [{"path": f"{root}/{key}/images/{image}"}]
            await box.ack([ref for ref in refs if ref["item"]["turn_id"] == "finished"])
        expected = {f"{root}/{key}/images/{image}" for key in ("finished", "pending")}
        if retire:
            expected.update(f"{root}/{key}/messages.jsonl" for key in ("finished", "pending"))
        before = await box.state()
        result = await invoke(app, "cleanup_resources")
        assert result.success and set(result.answer["deleted"]) == expected
        assert await box.state() == before
        assert (await invoke(app, "cleanup_resources")).answer == {"deleted": []}

    async with restart(app) as app:
        assert (await invoke(app, "watch_codex")).answer["files"] == 0
        agent = await app.component("context_agent", "auto_memory")

        async def reply(query, *, injected_job_kwargs):
            result = await invoke(app, "read_inbox", **injected_job_kwargs)
            (hint,) = result.answer["items"]
            assert hint["turn_id"] == "pending" and "reme_view_image" not in hint
            await read_sources(app, injected_job_kwargs, [hint])
            return {"status": "completed"}

        agent.agent_wrapper.reply = AsyncMock(side_effect=reply)
        if retire:
            receipts = (await agent.inbox.state())["acked"]
            assert await agent.run() == "skipped"
            agent.agent_wrapper.reply.assert_not_awaited()
            assert (await agent.inbox.state())["acked"] == receipts
        else:
            assert await agent.run() == "completed"
            agent.agent_wrapper.reply.assert_awaited_once()
        assert not await agent.inbox.has_pending()

    # Replacing the client log forces a full replay even though its bytes match.
    log = tmp_path / "codex/2026/01/02/rollout-finished.jsonl"
    copy = log.with_suffix(".copy")
    copy.write_bytes(log.read_bytes())
    copy.replace(log)
    write_session(tmp_path, "finished", turn="new")
    async with restart(app) as app:
        assert not (await invoke(app, "watch_codex")).answer["failed_files"]
        box = (await app.component("context_agent", "auto_memory")).inbox
        assert {ref["item"]["turn_id"] for ref in (await box.state())["ready"]} == {"new"}
        assert not (await invoke(app, "view_image", path=f"{root}/finished/images/{image}")).success


@pytest.mark.parametrize("after_unlink", [False, True])
async def test_interrupted_retirement_resumes_without_replaying_messages(make_app, tmp_path, monkeypatch, after_unlink):
    write_session(tmp_path, "first")
    folder = tmp_path / "workspace/resource/codex/first"
    monkeypatch.setattr(cleanup, "cutoff_time", lambda days: float("inf"))
    unlink = ScopedFileOps.unlink

    async def interrupt(files, path, *, expected_token):
        assert path.name == "messages.jsonl"
        if after_unlink:
            await unlink(files, path, expected_token=expected_token)
        raise OSError("interrupted cleanup")

    async with make_app("default", components=immediate_inboxes()) as app:
        assert (await invoke(app, "watch_codex")).success
        await acknowledge_turn(app, "first")
        with monkeypatch.context() as m:
            m.setattr(ScopedFileOps, "unlink", interrupt)
            assert not (await invoke(app, "cleanup_resources")).success
        assert json.loads((folder / "meta.json").read_text())["retired_token"]
        assert (folder / "messages.jsonl").exists() != after_unlink

    async with restart(app) as app:
        assert (await invoke(app, "cleanup_resources")).success
        assert not (folder / "messages.jsonl").exists()
        assert "generation" not in json.loads((folder / "meta.json").read_text())
        assert (await invoke(app, "watch_codex")).answer["files"] == 0
        state = await (await app.component("context_agent", "auto_memory")).inbox.state()
        assert not state.get("ready") and list(state["acked"].values()) == [[[1, 2]]]


async def test_failed_image_cleanup_keeps_ownership_when_session_resumes(make_app, tmp_path, monkeypatch):
    monkeypatch.setattr(cleanup, "cutoff_time", lambda days: float("inf"))
    folder = tmp_path / "workspace/resource/codex/chat"
    write_session(tmp_path, "chat", turn="first", images=IMAGES[:1])
    async with make_app("default", components=immediate_inboxes()) as app:
        assert (await invoke(app, "watch_codex")).success
        await acknowledge_turn(app, "first")
        (image,) = (folder / "images").glob("*.png")
        with monkeypatch.context() as m:
            m.setattr(ScopedFileOps, "unlink", AsyncMock(side_effect=OSError("image busy")))
            assert not (await invoke(app, "cleanup_resources")).success
        assert image.exists()
    write_session(tmp_path, "chat", turn="second")
    async with restart(app) as app:
        assert (await invoke(app, "watch_codex")).success
        await acknowledge_turn(app, "second")
        assert (await invoke(app, "cleanup_resources")).success
        assert not image.exists()
        assert not await (await app.component("context_agent", "auto_memory")).inbox.has_pending()


async def test_resource_grant_alone_cannot_write_inboxes(make_app, tmp_path):
    write_session(tmp_path, "first")
    async with make_app("default", components=immediate_inboxes()) as app:
        paths = ["remefs://resource"]
        assert not (await invoke(app, "watch_codex", _allowed_paths=paths)).success
        assert not (await invoke(app, "cleanup_resources", _allowed_paths=[])).success
        assert (await invoke(app, "cleanup_resources", _allowed_paths=paths)).success
        assert not (tmp_path / "workspace/resource/codex/first").exists()
        assert (await invoke(app, "watch_codex")).success
        assert len((await (await app.component("context_agent", "auto_memory")).inbox.state())["ready"]) == 1


async def test_watcher_cannot_write_outside_its_store_sources(make_app, tmp_path):
    write_session(tmp_path, "first")
    options = immediate_inboxes()
    options["resource_store"] = {"harness": {"sources": ["hermes"]}}
    async with make_app("default", components=options) as app:
        result = await invoke(app, "watch_codex")
        assert not result.success and "Unknown source 'codex'" in result.metadata["error"]["message"]
        assert not (tmp_path / "workspace/resource/codex").exists()


@pytest.mark.parametrize("damage", ["json", "directory", "oversize"])
async def test_damaged_cursor_blocks_only_its_own_session(make_app, tmp_path, damage):
    write_session(tmp_path, "first")
    async with make_app("default", components=immediate_inboxes()) as app:
        assert (await invoke(app, "watch_codex")).success
        await acknowledge_turn(app, "first")
    folder = tmp_path / "workspace/resource/codex/first"
    cursor = folder / "cursor.json"
    saved = cursor.read_bytes()
    if damage == "directory":
        cursor.unlink()
        cursor.mkdir()
    else:
        cursor.write_bytes(b"{" if damage == "json" else b" " * (9 << 20))
    write_session(tmp_path, "healthy")
    async with restart(app) as app:
        result = await invoke(app, "watch_codex")
        assert not result.success and result.metadata["collection"]["failed_files"] == 1
        await acknowledge_turn(app, "healthy")
        assert (await invoke(app, "cleanup_resources")).success
        assert (folder / "messages.jsonl").exists()
    if damage == "directory":
        cursor.rmdir()
    else:
        assert cursor.read_bytes() == (b"{" if damage == "json" else b" " * (9 << 20))
    cursor.write_bytes(saved)
    async with restart(app) as app:
        assert (await invoke(app, "watch_codex")).answer["files"] == 0


@pytest.fixture
def evidence_app(make_app, tmp_path, storage):
    write_session(tmp_path, "first")
    options = immediate_inboxes()
    options.update(storage_components(storage))
    return make_app("default", components=options)


async def test_agent_shell_uses_job_paths_and_reads_current_files(evidence_app):
    async with evidence_app as app:
        assert (await invoke(app, "watch_codex")).success
        agent = await app.component("context_agent", "auto_memory")
        before = await agent.inbox.state()
        other = "remefs://project/other.md"
        assert (await invoke(app, "shell", cmd=f"echo historical > {other}")).success

        async def reply(query, *, injected_job_kwargs):
            async def shell(cmd, **kwargs):
                return await invoke(app, "shell", cmd=cmd, **injected_job_kwargs, **kwargs)

            batch = await invoke(app, "read_inbox", **injected_job_kwargs)
            (item,) = batch.answer["items"]
            matches = await shell(f"grep historical {other} | head -n 1")
            assert matches.success and matches.answer.strip() == "historical"
            paths = [str(agent.active.path.parent)]
            assert not (await shell(f"cat {other}", _allowed_paths=paths)).success
            assert not (await shell(f"echo blocked > {other}", _allowed_paths=paths)).success
            assert (await shell(f"echo updated > {other}")).success

            cmd = item["reme_shell"]["cmd"]
            assert "question" in (await shell(cmd)).answer
            edit = await invoke(app, "shell", cmd=f"sed -i 's/question/revised/' {item['resource_path']}")
            assert edit.success, edit.answer
            current = await shell(cmd)
            assert current.success and "revised" in current.answer
            assert (await shell(f"echo revised >> {other}")).success
            return {"status": "completed"}

        agent.agent_wrapper.reply = AsyncMock(side_effect=reply)
        with pytest.raises(PermissionError, match="Input evidence expired"):
            await agent.run()
        agent.agent_wrapper.reply.assert_awaited_once()
        assert await agent.inbox.state() == before
        note = await invoke(app, "shell", cmd=f"cat {other}")
        assert note.success and note.answer.splitlines() == ["updated", "revised"]


@pytest.mark.parametrize("change", ["replaced", "missing", "invalid"])
async def test_image_preview_uses_current_bytes_without_blocking_ack(evidence_app, tmp_path, change):
    write_session(tmp_path, "first", turn="pictures", images=IMAGES)
    async with evidence_app as app:
        assert (await invoke(app, "watch_codex")).success
        agent = await app.component("context_agent", "auto_memory")

        async def reply(query, *, injected_job_kwargs):
            batch = await invoke(app, "read_inbox", **injected_job_kwargs)
            first, second = batch.answer["items"][-1]["reme_view_image"]
            original = await invoke(app, "view_image", **first, **injected_job_kwargs)
            assert original.success and original.answer["width"] == 1
            path = first["path"]
            cmd = {
                "replaced": f"cp {second['path']} {path}",
                "missing": f"rm {path}",
                "invalid": f"echo invalid > {path}",
            }[change]
            assert (await invoke(app, "shell", cmd=cmd, **injected_job_kwargs)).success
            current = await invoke(app, "view_image", **first, **injected_job_kwargs)
            if change == "replaced":
                assert current.success and current.answer["width"] == 3
            else:
                error = "not_found" if change == "missing" else "invalid_image"
                assert not current.success and current.metadata["file_system"]["error"]["code"] == error
            patch = f"*** Begin Patch\n*** Update File: {agent.active.path}\n@@\n+approved\n*** End Patch"
            assert (await invoke(app, "apply_patch", patch=patch, **injected_job_kwargs)).success
            return {"status": "completed"}

        agent.agent_wrapper.reply = AsyncMock(side_effect=reply)
        assert await agent.run() == "completed"
        agent.agent_wrapper.reply.assert_awaited_once()
        assert list((await agent.inbox.state())["acked"].values()) == [[[1, 4]]]


@pytest.mark.parametrize("change", ["rewrite", "metadata", "disable", "append"])
async def test_recheck_sources_at_ack_after_writes(evidence_app, tmp_path, change):
    async with evidence_app as app, asyncio.timeout(10):
        assert (await invoke(app, "watch_codex")).success
        agent = await app.component("context_agent", "auto_memory")
        before = await agent.inbox.state()
        saved, resume = asyncio.Event(), asyncio.Event()

        async def reply(query, *, injected_job_kwargs):
            batch = await invoke(app, "read_inbox", **injected_job_kwargs)
            await read_sources(app, injected_job_kwargs, batch.answer["items"])
            patch = f"*** Begin Patch\n*** Update File: {agent.active.path}\n@@\n+approved\n*** End Patch"
            assert (await invoke(app, "apply_patch", patch=patch, **injected_job_kwargs)).success
            saved.set()
            await resume.wait()
            return {"status": "completed"}

        agent.agent_wrapper.reply = AsyncMock(side_effect=reply)
        task = asyncio.create_task(agent.run())
        await saved.wait()
        try:
            if change == "disable":
                await agent.control.switch(False)
            elif change == "metadata":
                cmd = "echo '{}' > remefs://resource/codex/first/meta.json"
                assert (await invoke(app, "shell", cmd=cmd)).success
            elif change == "append":
                append_turn(tmp_path, "first", "second")
                assert not (await invoke(app, "watch_codex")).answer["failed_files"]
            else:
                cmd = "sed -i 's/question/revised/' remefs://resource/codex/first/messages.jsonl"
                assert (await invoke(app, "shell", cmd=cmd)).success
        finally:
            resume.set()
        if change == "append":
            assert await task == "completed"
            state = await agent.inbox.state()
            assert [r["item"]["turn_id"] for r in state["ready"]] == ["second"]
            assert list(state["acked"].values()) == [[[1, 2]]]
        else:
            if change == "disable":
                assert await task == "disabled"
            else:
                with pytest.raises(PermissionError):
                    await task
            assert await agent.inbox.state() == before
        agent.agent_wrapper.reply.assert_awaited_once()
        note = await invoke(app, "shell", cmd="cat remefs://session/codex/first/SUMMARY.md")
        assert note.success and note.answer.count("approved") == 1


async def test_missing_turn_requires_matching_receipt(evidence_app):
    async with evidence_app as app:
        assert (await invoke(app, "watch_codex")).success
        inbox = (await app.component("context_agent", "auto_memory")).inbox
        refs = (await inbox.state())["ready"]
        await inbox.ack(refs)
        committed = await inbox.state()
        await inbox.ack(refs)
        assert await inbox.state() == committed

        (ref,) = refs
        for change in ({"generation": "other"}, {"ranges": [[1, 3]]}):
            different = {**ref, "item": {**ref["item"], **change}}
            with pytest.raises(PermissionError, match="changed"):
                await inbox.ack([different])
        assert await inbox.state() == committed


@pytest.fixture
def draft_session(make_app, storage):
    from reme.core.schema.file_path import RemePath

    options = immediate_inboxes()
    options.update(storage_components(storage))

    def start(**limits):
        options["file_system"]["default"]["limits"] = limits
        return make_app("default", components=options)

    folder = RemePath.parse("remefs://resource/codex/draft")
    images = [folder.child("images").child(sha256(base64.b64decode(raw)).hexdigest() + ".png") for raw in IMAGES]
    return start, folder.child("messages.jsonl"), *images


@pytest.fixture
def first_collection(draft_session, tmp_path):
    write_session(tmp_path, "draft", images=IMAGES)
    return draft_session


@pytest.mark.parametrize("limit", ["max_file_bytes", "max_total_write_bytes"])
async def test_first_collection_checks_limits_before_publication(first_collection, tmp_path, limit):
    start, path, first, second = first_collection
    log = next((tmp_path / "codex").rglob("*.jsonl"))
    text = log.read_text(encoding="utf-8")
    log.write_text(text.replace('"images":', '"message": "' + "字" * 1000 + '", "images":'), encoding="utf-8")
    async with start(**{limit: 2048}) as app:
        assert (await invoke(app, "watch_codex")).metadata["collection"]["failed_files"] == 1
        store = await app.component("resource_store", "harness")
        async with store.file_system.files(scope=store.scope) as files:
            for target in (path, first, second, path.parent.child("meta.json"), path.parent.child("cursor.json")):
                assert not await files.exists(target)
        for recipient in (await app.component("connector", "local_codex")).recipients:
            box = recipient.inbox
            assert not await box.has_pending()


@pytest.mark.parametrize("published", [False, True])
async def test_first_cursor_survives_interrupted_metadata_cleanup(first_collection, tmp_path, monkeypatch, published):
    start, path, *_ = first_collection
    meta = path.parent.child("meta.json")
    cursor = path.parent.child("cursor.json")
    write = ScopedFileOps.write_bytes

    async def interrupt(files, target, data, **options):
        if target == meta and await files.exists(cursor):
            if published:
                await write(files, target, data, **options)
            raise OSError("Interrupted after cursor commit")
        return await write(files, target, data, **options)

    async with start() as app:
        with monkeypatch.context() as patch:
            patch.setattr(ScopedFileOps, "write_bytes", interrupt)
            assert (await invoke(app, "watch_codex")).metadata["collection"]["failed_files"] == 1
        write_session(tmp_path, "draft", turn="next")
        for _ in range(2):
            assert (await invoke(app, "watch_codex")).success
        for recipient in (await app.component("connector", "local_codex")).recipients:
            box = recipient.inbox
            assert [r["item"]["turn_id"] for r in (await box.state())["ready"]] == ["draft", "next"]


@pytest.mark.parametrize("failure", ["reserve", "transcript", "publish", "published", "retry", "edited", "cursor"])
async def test_first_collection_ownership(first_collection, tmp_path, monkeypatch, failure):
    start, path, first, second = first_collection
    meta = path.parent.child("meta.json")
    cursor = path.parent.child("cursor.json")
    write = ScopedFileOps.write_bytes
    interrupted = []
    boundary = {"transcript": path, "cursor": cursor}.get(failure, meta)

    async def interrupt(files, target, data, **options):
        stop = target == boundary
        if stop and target == meta:
            stop = ("change_token" in json.loads(data)) == (failure != "reserve")
        if stop:
            interrupted.append(target)
            if failure == "published":
                await write(files, target, data, **options)
            raise OSError("Interrupted first collection")
        return await write(files, target, data, **options)

    async with start() as app:
        store = await app.component("resource_store", "harness")
        # Even a byte-identical file in the session's images directory can belong to the user.
        async with store.file_system.files(scope=store.scope) as files:
            await files.mkdir(second.parent, parents=True)
            await files.write_bytes(second, base64.b64decode(IMAGES[1]))
        with monkeypatch.context() as patch:
            patch.setattr(ScopedFileOps, "write_bytes", interrupt)
            assert (await invoke(app, "watch_codex")).metadata["collection"]["failed_files"] == 1
        assert interrupted == [boundary]
        for recipient in (await app.component("connector", "local_codex")).recipients:
            box = recipient.inbox
            assert bool(await box.has_pending()) == (failure == "cursor")
        async with store.file_system.files(scope=store.scope) as files:
            assert not await files.exists(cursor)
            assert bool(await files.exists(meta)) == (failure != "reserve")
            assert bool(await files.exists(first)) == (failure != "reserve")
            assert bool(await files.exists(path)) == (failure not in ("reserve", "transcript"))
            if failure == "edited":
                await files.write_bytes(path, b"user transcript")
                await files.write_bytes(first, base64.b64decode(IMAGES[1]))

    retry = failure in ("retry", "cursor")
    if not retry:
        next((tmp_path / "codex").rglob("*.jsonl")).rename(tmp_path / "rotated.jsonl")
    async with restart(app) as app:
        store = await app.component("resource_store", "harness")
        assert (await invoke(app, "cleanup_resources")).answer == {"deleted": []}
        if retry:
            if failure == "cursor":
                with monkeypatch.context() as expired:
                    expired.setattr(cleanup, "cutoff_time", lambda days: float("inf"))
                    result = await invoke(app, "cleanup_resources")
                    assert result.success and set(result.answer["deleted"]) == {str(first), str(path)}
            for _ in range(2):
                assert not (await invoke(app, "watch_codex")).answer["failed_files"]
            for recipient in (await app.component("connector", "local_codex")).recipients:
                box = recipient.inbox
                (ref,) = (await box.state())["ready"]
                (item,) = await box.read([ref])
                assert item["reme_view_image"] == [{"path": str(first)}, {"path": str(second)}]
            await acknowledge_turn(app, "draft")

        monkeypatch.setattr(cleanup, "cutoff_time", lambda days: float("inf") if days == 7 else 0)
        owns_image = retry or failure in ("publish", "published", "transcript")
        assert (await invoke(app, "cleanup_resources")).answer == {"deleted": [str(first)] if owns_image else []}
        monkeypatch.setattr(cleanup, "cutoff_time", lambda days: float("inf"))
        owns_text = retry or failure in ("publish", "published")
        assert (await invoke(app, "cleanup_resources")).answer == {"deleted": [str(path)] if owns_text else []}
        assert (await invoke(app, "cleanup_resources")).answer == {"deleted": []}
        async with store.file_system.files(scope=store.scope) as files:
            assert await files.collect(second) == base64.b64decode(IMAGES[1])
            if failure == "edited":
                assert await files.collect(path) == b"user transcript"
                assert await files.collect(first) == base64.b64decode(IMAGES[1])
            else:
                assert not await files.exists(first) and not await files.exists(path)
                assert bool(await files.exists(meta)) == (retry or failure == "published")
                if failure == "published":
                    assert json.loads(await files.collect(meta))["change_token"] is None


@pytest.mark.parametrize("name", ["messages.jsonl", "meta.json"])
async def test_first_collection_does_not_adopt_user_files(first_collection, monkeypatch, name):
    start, path, first, second = first_collection
    user_file = path.parent.child(name)
    data = b"{}" if name == "meta.json" else b""
    async with start() as app:
        store = await app.component("resource_store", "harness")
        async with store.file_system.files(scope=store.scope) as files:
            await files.mkdir(path.parent, parents=True)
            version = (await files.write_bytes(user_file, data)).change_token
        assert (await invoke(app, "watch_codex")).metadata["collection"]["failed_files"] == 1
        monkeypatch.setattr(cleanup, "cutoff_time", lambda days: float("inf"))
        assert (await invoke(app, "cleanup_resources")).answer == {"deleted": []}
        async with store.file_system.files(scope=store.scope) as files:
            assert (await files.stat(user_file)).change_token == version
            assert not await files.exists(first) and not await files.exists(second)


@pytest.mark.parametrize("resume", ["cleanup", "watch"])
async def test_retirement_resumes_after_interrupted_metadata_write(first_collection, tmp_path, monkeypatch, resume):
    start, path, *_ = first_collection
    original = ScopedFileOps.write_bytes

    async def interrupt(files, target, data, **options):
        if target == path.parent.child("meta.json") and "generation" not in json.loads(data):
            raise OSError("Interrupted retirement")
        return await original(files, target, data, **options)

    monkeypatch.setattr(cleanup, "cutoff_time", lambda days: float("inf"))
    async with start() as app:
        assert not (await invoke(app, "watch_codex")).answer["failed_files"]
        await acknowledge_turn(app, "draft")
        with monkeypatch.context() as patch:
            patch.setattr(ScopedFileOps, "write_bytes", interrupt)
            assert not (await invoke(app, "cleanup_resources")).success
        store = await app.component("resource_store", "harness")
        async with store.file_system.files(scope=store.scope) as files:
            assert not await files.exists(path)
            assert json.loads(await files.collect(path.parent.child("meta.json")))["retired_token"]

    async with restart(app) as app:
        write_session(tmp_path, "draft", turn="next")
        if resume == "watch":
            assert (await invoke(app, "watch_codex")).metadata["collection"]["failed_files"] == 1
        assert (await invoke(app, "cleanup_resources")).success
        monkeypatch.setattr(cleanup, "cutoff_time", lambda days: 0)
        for _ in range(2):
            assert not (await invoke(app, "watch_codex")).answer["failed_files"]
            assert (await invoke(app, "cleanup_resources")).answer == {"deleted": []}
        for recipient in (await app.component("connector", "local_codex")).recipients:
            box = recipient.inbox
            state = await box.state()
            (ref,) = state["ready"]
            assert box._key(ref["item"]) not in state["acked"]
            assert ref["item"]["turn_id"] == "next" and (await box.read([ref]))


@pytest.mark.parametrize("grow", [False, True])
async def test_source_budget_splits_batches_and_rechecks_growth(make_app, tmp_path, storage, grow, monkeypatch):
    options = immediate_inboxes()
    options["connector"]["local_codex"]["max_message_chars"] = 16000
    options["storage"] = {storage: {"backend": storage}}
    options["file_system"] = {"default": {"storage": storage, "limits": {"max_total_read_bytes": 32500}}}
    for i in range(5):
        write_session(tmp_path, str(i))
    for source in (tmp_path / "codex").rglob("*.jsonl"):
        source.write_text(source.read_text().replace("question", "x" * 6400))
    async with make_app("default", components=options) as app:
        assert not (await invoke(app, "watch_codex")).answer["failed_files"]
        agent = await app.component("context_agent", "auto_dream")
        if grow:
            # Force the read to discover the overrun after an optimistic estimate.
            monkeypatch.setattr(agent.inbox, "_fits", AsyncMock(return_value=True))
        seen = []

        async def reply(query, *, injected_job_kwargs):
            result = await invoke(app, "read_inbox", **injected_job_kwargs)
            items = result.answer["items"]
            await read_sources(app, injected_job_kwargs, items)
            seen.append([item["turn_id"] for item in items])
            if len(seen) == 1:
                append_turn(tmp_path, items[0]["session_id"], "later")
                await invoke(app, "watch_codex")
            return {"status": "completed"}

        agent.agent_wrapper.reply = reply
        assert await agent.run() == "completed"
        assert list(map(len, seen)) == [4, 1]
        assert sorted(sum(seen, [])) == list("01234")
        assert await agent.run() == "completed" and seen[-1] == ["later"]
        assert not await agent.inbox.has_pending()


@pytest.mark.parametrize("same_project", [False, True])
async def test_project_rechecks_each_batch_before_starting(make_app, tmp_path, storage, same_project):
    options = immediate_inboxes()
    options.update(storage_components(storage))
    async with make_app("default", components=options) as app, asyncio.timeout(15):
        agent = await app.component("context_agent", "auto_project")
        original = "first" if same_project else "second"
        await agent.configure_project("bind", "first", paths=["/work"])
        if not same_project:
            await agent.configure_project("bind", original, paths=["/other"])
        folder = "/work" if same_project else "/other"
        for start in (0, 5):
            for i in range(start, start + 5):
                write_session(tmp_path, str(i), cwd=folder if start else "/work")
            assert not (await invoke(app, "watch_codex")).answer["failed_files"]
        seen = []

        async def reply(query, *, injected_job_kwargs):
            result = await invoke(app, "read_inbox", **injected_job_kwargs)
            rows = result.answer["items"]
            await read_sources(app, injected_job_kwargs, rows)
            seen.append((agent.active.path.parent.name, sorted(row["session_id"] for row in rows)))
            if len(seen) == 1:
                await agent.configure_project("unbind", original, paths=[folder])
                await agent.configure_project("bind", "next", paths=[folder])
            return {"status": "completed"}

        agent.agent_wrapper.reply = reply
        assert await agent.run() == "completed"
        assert seen == [("first", list("01234"))]
        assert len((await agent.inbox.state())["ready"]) == 5
        assert await agent.run() == "completed"
        assert seen[1:] == [("next", list("56789"))]
        assert not await agent.inbox.has_pending()


@pytest.mark.parametrize("failure", ["status", "error", "permission"])
async def test_model_rejection_stops_only_its_directory(make_app, tmp_path, storage, failure):
    options = immediate_inboxes()
    options.update(storage_components(storage))
    calls = []
    reject = True

    async def reply(query, *, injected_job_kwargs):
        listing = await invoke(app, "read_inbox", **injected_job_kwargs)
        rows = listing.answer["items"]
        calls.append([row["turn_id"] for row in rows])
        rejected = reject and rows[0]["session_id"] == "a"
        await read_sources(app, injected_job_kwargs, rows)
        if rejected and failure == "error":
            raise RuntimeError("Provider rejected this input")
        if rejected and failure == "permission":
            raise PermissionError("Input evidence expired")
        return {"status": "failed" if rejected else "completed"}

    async with make_app("default", components=options) as app:
        for turn in range(6):
            write_session(tmp_path, "a", turn=str(turn))
        assert not (await invoke(app, "watch_codex")).answer["failed_files"]
        write_session(tmp_path, "b")
        assert not (await invoke(app, "watch_codex")).answer["failed_files"]
        agent = await app.component("context_agent", "auto_memory")
        agent.agent_wrapper.reply = reply
        if failure == "permission":
            with pytest.raises(PermissionError, match="expired"):
                await agent.run()
            assert calls == [list("01234")]
            assert len((await agent.inbox.state())["ready"]) == 7
            return
        if failure == "status":
            assert await agent.run() == "failed"
        else:
            with pytest.raises(RuntimeError, match="Provider rejected"):
                await agent.run()
        assert calls == [list("01234")] * 3 + [["b"]]
        state = await agent.inbox.state()
        assert [ref["item"]["turn_id"] for ref in state["ready"]] == list("012345")
        assert len(state["acked"]) == 1

    async with restart(app) as app:
        agent = await app.component("context_agent", "auto_memory")
        agent.agent_wrapper.reply = reply
        reject = False
        calls.clear()
        assert await agent.run() == "completed"
        assert calls == [list("01234"), ["5"]]
        state = await agent.inbox.state()
        assert not state["ready"] and sorted(state["acked"].values()) == [[[1, 2]], [[1, 12]]]


@pytest.mark.parametrize("stop", ["image", "transcript"])
async def test_append_keeps_image_ownership_across_interruption(draft_session, tmp_path, monkeypatch, stop):
    start, path, first, second = draft_session
    write_session(tmp_path, "draft", turn="old")
    meta = path.parent.child("meta.json")
    write = ScopedFileOps.write_bytes

    async def interrupt(files, dest, data, **kwargs):
        result = await write(files, dest, data, **kwargs)
        if dest == (first if stop == "image" else path):
            raise OSError("lost write acknowledgement")
        return result

    async with start() as app:
        assert not (await invoke(app, "watch_codex")).answer["failed_files"]
        await acknowledge_turn(app, "old")
        store = await app.component("resource_store", "harness")
        async with store.file_system.files(scope=store.scope) as files:
            committed = json.loads(await files.collect(meta))
            await files.mkdir(second.parent, parents=True)
            await files.write_bytes(second, base64.b64decode(IMAGES[1]))
        write_session(tmp_path, "draft", turn="new", images=IMAGES)
        with monkeypatch.context() as patch:
            patch.setattr(ScopedFileOps, "write_bytes", interrupt)
            assert (await invoke(app, "watch_codex")).metadata["collection"]["failed_files"] == 1
        async with store.file_system.files(scope=store.scope) as files:
            pending = json.loads(await files.collect(meta))
            assert set(pending.pop("images")) == {first.name}
            assert pending == committed
        for recipient in (await app.component("connector", "local_codex")).recipients:
            box = recipient.inbox
            assert not await box.has_pending()

    async with restart(app) as app:
        assert not (await invoke(app, "watch_codex")).answer["failed_files"]
        await acknowledge_turn(app, "new")
        monkeypatch.setattr(cleanup, "cutoff_time", lambda days: float("inf") if days == 7 else 0)
        assert (await invoke(app, "cleanup_resources")).answer == {"deleted": [str(first)]}
        store = await app.component("resource_store", "harness")
        async with store.file_system.files(scope=store.scope) as files:
            assert await files.collect(second) == base64.b64decode(IMAGES[1])
            assert await files.exists(path)


@pytest.mark.parametrize("mode", ["disabled_job", "paused_agent", "agent_removed", "source_denied", "archive_only"])
async def test_subscription_and_pause_are_independent(make_app, tmp_path, mode):
    write_session(tmp_path, "sample")
    config = (
        collector_config(tmp_path, subscribe=mode == "agent_removed")
        if mode in {"archive_only", "agent_removed"}
        else "default"
    )
    jobs = {"run_auto_dream": {"enabled": False}} if mode == "disabled_job" else {}

    def start():
        source = {"settings": {"start_at": "beginning"}}
        if mode == "source_denied":
            source["refs"] = {"recipients": ["auto_memory", "auto_project"]}
        components = {"connector": {"local_codex": source}}
        return ReMe(
            config=config,
            workspace={"root": str(tmp_path / "workspace")},
            components=components,
            jobs=jobs,
        )

    async with start() as app:
        if mode == "paused_agent":
            assert (await app.call("manage_agent", action="disable", agent_name="auto_dream")).success
        assert (await app.call("watch_codex")).success
        assert (tmp_path / "workspace/resource/codex/sample/messages.jsonl").exists()
    async with start() as app:
        assert (await app.call("watch_codex")).success
        boxes = {key: (await app.component("context_agent", key)).inbox for key in app.component_names("context_agent")}
        if mode == "archive_only":
            assert not boxes
            return
        assert len((await boxes["auto_memory"].state())["ready"]) == 1
        if mode == "agent_removed":
            assert "auto_project" not in boxes
            assert "auto_dream" not in boxes
            assert not (tmp_path / "workspace/agents/auto_dream").exists()
        else:
            assert len((await boxes["auto_project"].state())["ready"]) == 1
            assert bool((await boxes["auto_dream"].state()).get("ready")) == (mode == "disabled_job")


@pytest.mark.parametrize("expired", [False, True])
async def test_invalid_source_blocks_ack_without_rolling_back_shell_writes(make_app, tmp_path, monkeypatch, expired):
    write_session(tmp_path, "changed")
    source = tmp_path / "workspace/resource/codex/changed/messages.jsonl"
    async with make_app("default", components=immediate_inboxes()) as app:
        assert (await app.call("watch_codex")).success
        agent = await app.component("context_agent", "auto_memory")
        state = await agent.inbox.state()

        async def reply(query, *, injected_job_kwargs):
            result = await invoke(app, "read_inbox", **injected_job_kwargs)
            await read_sources(app, injected_job_kwargs, result.answer["items"])
            if expired:
                monkeypatch.setattr(cleanup, "cutoff_time", lambda days: float("inf"))
                assert (await invoke(app, "cleanup_resources")).success and not source.exists()
            else:
                source.write_bytes(source.read_bytes().replace(b"question", b"modified"))
            target = agent.active.path.parent.child("stale.md")
            assert (await invoke(app, "shell", cmd=f"echo stale > {target}", **injected_job_kwargs)).success
            return {"status": "completed"}

        agent.agent_wrapper.reply = AsyncMock(side_effect=reply)
        with pytest.raises(PermissionError, match="Input evidence expired") as blocked:
            await agent.run()
        assert isinstance(blocked.value.__cause__, ExpiredSession)
        assert await agent.inbox.state() == state
        note = await invoke(app, "shell", cmd="cat remefs://session/codex/changed/stale.md")
        assert note.success and note.answer.strip() == "stale"
        if expired:
            assert await agent.run() == "skipped"
            agent.agent_wrapper.reply.assert_awaited_once()
            assert not await agent.inbox.has_pending()
            assert not (await agent.inbox.state()).get("acked")


@pytest.mark.parametrize("subscribers", [0, 1, 3])
async def test_lazy_cleanup_is_independent_of_subscribers(make_app, tmp_path, monkeypatch, subscribers):
    config = "default" if subscribers == 3 else collector_config(tmp_path, subscribe=bool(subscribers))
    write_session(tmp_path, "pending")
    log = next((tmp_path / "codex").rglob("*.jsonl"))
    before = log.read_bytes()
    path = tmp_path / "workspace/resource/codex/pending/messages.jsonl"
    async with make_app("default", components=immediate_inboxes()) as app:
        assert (await app.call("watch_codex")).success and path.exists()

    monkeypatch.setattr(cleanup, "cutoff_time", lambda _: float("inf"))
    async with ReMe(config=config, workspace={"root": str(tmp_path / "workspace")}, lazy_components=True) as app:
        assert not app.graph.items
        result = await app.call("cleanup_resources")
        assert result.answer == {"deleted": ["remefs://resource/codex/pending/messages.jsonl"]}
        assert not path.exists() and log.read_bytes() == before
        assert all(
            app.loaded_component(kind, name) is None
            for kind in ("context_agent", "agent_wrapper")
            for name in app.component_names(kind)
        )

    async with make_app("default", components=immediate_inboxes()) as app:
        agent = await app.component("context_agent", "auto_memory")
        agent.agent_wrapper.reply = AsyncMock()
        assert await agent.run() == "skipped"
        agent.agent_wrapper.reply.assert_not_awaited()
        assert not await agent.inbox.has_pending()


async def test_resource_store_does_not_load_agent_dependencies(tmp_path):
    components = {
        "file_system": {"other": {"backend": "base"}},
        "context_agent": {"separate": {"backend": "remy", "refs": {"file_system": "other"}}},
    }
    async with ReMe(workspace={"root": str(tmp_path)}, components=components, lazy_components=True) as app:
        store = await app.component("resource_store", "harness")
        assert not hasattr(store, "inboxes")
        assert app.loaded_component("context_agent", "separate") is None
        assert app.loaded_component("file_system", "other") is None

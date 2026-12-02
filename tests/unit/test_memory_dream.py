"""File-native memory input, scoped tools and optional summary delivery without models."""

# pylint: disable=missing-function-docstring,protected-access,redefined-outer-name

import asyncio
from contextlib import asynccontextmanager
import json
import os

import pytest

from reme.core.context import ApplicationContext, RuntimeContext
from reme.components.proactive.connector.controls import ConnectorControls
from reme.constants import PROACTIVE_MESSAGE_ID_PREFIX
from reme.schema import FileLink, StreamChunk
from reme.steps.index import SearchStep
from reme.steps.proactive.connector.daily_memory import DailyMemoryStep
from reme.steps.proactive.tools.list_digest_memory import ListDigestMemoryStep
from reme.utils.documents.markdown_parser import markdown_file_links
from reme.utils.files.workspace_files import WorkspaceFiles
from reme.utils.proactive_record import RoundRecord
from .proactive_helpers import queue_event, running_system, runtime_config
from .test_search_step import TaggedFakeSearchStore, _chunk

NAMES = ["dream_personal", "dream_procedural", "dream_wiki"]


def memory_runtimes():
    return [
        runtime_config("proactive_memory", name="proactive_memory"),
        *[runtime_config(name, name=name) for name in NAMES],
    ]


def scanner(context, manager, name=NAMES[0], source="proactive_memory"):
    return DailyMemoryStep(
        app_context=context,
        agent_manager=manager,
        connector_job=f"{name}_cron",
        source_runtime=source,
        runtime_names=[name],
    )


def source_note(tmp_path, suffix="120000", daily="daily", day="2026-12-01"):
    path = tmp_path / daily / day / f"proactive_memory_{suffix}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("Evidence", encoding="utf-8")
    return path


@pytest.mark.parametrize("daily", ["daily", "journal"])
@pytest.mark.asyncio
async def test_source_filter_and_independent_checkpoints_survive_restart(tmp_path, daily):
    note = source_note(tmp_path, daily=daily)
    for path in (
        note.with_name("proactive_fin_120000.md"),
        note.with_name("manual.md"),
        note.with_name("proactive_memory_invalid.md"),
        note.with_name("proactive_memory_120000_extra.md"),
        note.parent / "nested/proactive_memory_120000.md",
        note.parent.parent / "not-a-date/proactive_memory_120000.md",
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("Not an upstream record", encoding="utf-8")
    snapshots = tmp_path / "metadata/memory_dream"
    relative = note.relative_to(tmp_path).as_posix()
    observed = note.stat().st_mtime_ns
    async with running_system(tmp_path, runtimes=memory_runtimes()) as (manager, context, _):
        context.app_config.daily_dir = daily
        first = await scanner(context, manager)(RuntimeContext())
        assert first.answer["scanned"] == first.answer["queued"] == 1
        assert len(await (await manager.resolve(NAMES[0])).inbox.pending_ids()) == 1
        assert not await (await manager.resolve(NAMES[1])).inbox.pending_ids()
        assert not (snapshots / f"{NAMES[1]}.json").exists()
        for name in NAMES:
            if name != NAMES[0]:
                assert (await scanner(context, manager, name)(RuntimeContext())).answer["queued"] == 1
            assert json.loads((snapshots / f"{name}.json").read_text()) == {relative: observed}
            runtime = await manager.resolve(name)
            batch = await runtime.inbox.claim()
            assert batch["items"][0]["paths"] == [relative]
            await runtime.inbox.ack(batch["token"])
    async with running_system(tmp_path, runtimes=memory_runtimes()) as (manager, context, _):
        context.app_config.daily_dir = daily
        assert (await scanner(context, manager)(RuntimeContext())).answer["queued"] == 0
        note.write_text("New evidence", encoding="utf-8")
        os.utime(note, ns=(observed + 2_000_000_000, observed + 2_000_000_000))
        for name in NAMES:
            assert (await scanner(context, manager, name)(RuntimeContext())).answer["queued"] == 1
            assert len(await (await manager.resolve(name)).inbox.pending_ids()) == 1
        note.unlink()
        for name in NAMES:
            assert (await scanner(context, manager, name)(RuntimeContext())).answer["queued"] == 0
            assert json.loads((snapshots / f"{name}.json").read_text()) == {}


@pytest.mark.parametrize("replace_date_with_file", [False, True], ids=["record-removed", "date-became-file"])
@pytest.mark.asyncio
async def test_scanner_skips_a_record_removed_during_scan(tmp_path, monkeypatch, replace_date_with_file):
    removed = source_note(tmp_path)
    kept = source_note(tmp_path, "120001", day="2026-12-02" if replace_date_with_file else "2026-12-01")
    async with running_system(tmp_path, runtimes=memory_runtimes()) as (manager, context, _):
        source = await manager.resolve("proactive_memory")
        owns_record = source.owns_record

        def remove_after_match(relative):
            owned = owns_record(relative)
            if owned and relative == removed.relative_to(tmp_path).as_posix():
                removed.unlink()
                if replace_date_with_file:
                    removed.parent.rmdir()
                    removed.parent.touch()
            return owned

        monkeypatch.setattr(source, "owns_record", remove_after_match)
        result = await scanner(context, manager)()
        assert result.answer["scanned"] == result.answer["queued"] == 1
        kept_path = kept.relative_to(tmp_path).as_posix()
        runtime = await manager.resolve(NAMES[0])
        batch = await runtime.inbox.claim()
        assert [event["paths"] for event in batch["items"]] == [[kept_path]]
        snapshot = tmp_path / f"metadata/memory_dream/{NAMES[0]}.json"
        assert json.loads(snapshot.read_text()) == {kept_path: kept.stat().st_mtime_ns}


@pytest.mark.parametrize("validation_error", [ValueError, NotADirectoryError])
@pytest.mark.asyncio
async def test_scanner_rechecks_each_matched_record_before_checkpointing(tmp_path, monkeypatch, validation_error):
    stale = source_note(tmp_path)
    kept = source_note(tmp_path, "120001")
    async with running_system(tmp_path, runtimes=memory_runtimes()) as (manager, context, _):
        source = await manager.resolve("proactive_memory")
        owns_record = source.owns_record
        checked = WorkspaceFiles.checked
        matched = False

        def track_match(relative):
            nonlocal matched
            owned = owns_record(relative)
            if owned and relative == stale.relative_to(tmp_path).as_posix():
                matched = True
            return owned

        def check_after_match(files, path, *args, **kwargs):
            if matched and path == stale:
                raise validation_error("record directory changed")
            return checked(files, path, *args, **kwargs)

        monkeypatch.setattr(source, "owns_record", track_match)
        monkeypatch.setattr(WorkspaceFiles, "checked", check_after_match)
        result = await scanner(context, manager)()
        assert result.answer["scanned"] == result.answer["queued"] == 1
        snapshot = tmp_path / f"metadata/memory_dream/{NAMES[0]}.json"
        assert json.loads(snapshot.read_text()) == {kept.relative_to(tmp_path).as_posix(): kept.stat().st_mtime_ns}


@pytest.mark.asyncio
async def test_scanner_skips_linked_records_and_date_directories(tmp_path):
    kept = source_note(tmp_path)
    target = source_note(tmp_path, "120001", daily="archive")
    try:
        kept.with_name(target.name).symlink_to(target)
        kept.parent.with_name("2026-12-02").symlink_to(target.parent, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Symlinks unavailable: {exc}")

    async with running_system(tmp_path, runtimes=memory_runtimes()) as (manager, context, _):
        result = await scanner(context, manager)()
        assert result.answer["scanned"] == result.answer["queued"] == 1
        runtime = await manager.resolve(NAMES[0])
        batch = await runtime.inbox.claim()
        assert [event["paths"] for event in batch["items"]] == [[kept.relative_to(tmp_path).as_posix()]]


@pytest.mark.asyncio
async def test_failed_admission_keeps_checkpoint_and_other_recipients_independent(tmp_path, monkeypatch):
    for index in range(32):
        source_note(tmp_path, f"120000_{index}")
    async with running_system(tmp_path, runtimes=memory_runtimes()) as (manager, context, _):
        append = manager.append_events
        calls = 0

        async def fail_after_first_batch(name, events, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise TimeoutError("Recipient queue is full")
            return await append(name, events, **kwargs)

        monkeypatch.setattr(manager, "append_events", fail_after_first_batch)
        with pytest.raises(RuntimeError, match="Daily memory delivery failed"):
            await scanner(context, manager)(RuntimeContext())
        snapshot = tmp_path / f"metadata/memory_dream/{NAMES[0]}.json"
        assert len(json.loads(snapshot.read_text())) == 20
        assert not await (await manager.resolve(NAMES[1])).inbox.pending_ids()
        monkeypatch.setattr(manager, "append_events", append)
        assert (await scanner(context, manager)(RuntimeContext())).answer["queued"] == 12
        runtime = await manager.resolve(NAMES[0])
        assert len(await runtime.inbox.pending_ids()) == 32
        for count in (30, 2):
            response = await context.jobs["run_proactive_agent"](agent_name=NAMES[0])
            assert response.success, response.answer
            assert response.answer["processed"] == count
            assert len((await runtime.inbox.receipts())[-1].item_ids) == count
        assert not await runtime.inbox.pending_ids()
        for name in NAMES[1:]:
            assert (await scanner(context, manager, name)(RuntimeContext())).answer["queued"] == 32


@pytest.mark.asyncio
async def test_write_interruption_retries_the_same_file_event_without_duplication(tmp_path, monkeypatch):
    source_note(tmp_path)
    async with running_system(tmp_path, runtimes=memory_runtimes()) as (manager, context, _):
        append = manager.append_events

        async def queued_then_interrupted(name, events, **kwargs):
            await append(name, events, **kwargs)
            raise TimeoutError("Interrupted after admission")

        monkeypatch.setattr(manager, "append_events", queued_then_interrupted)
        with pytest.raises(RuntimeError, match="Interrupted after admission"):
            await scanner(context, manager)(RuntimeContext())
        assert not (tmp_path / f"metadata/memory_dream/{NAMES[0]}.json").exists()
        monkeypatch.setattr(manager, "append_events", append)
        await scanner(context, manager)(RuntimeContext())
        assert len(await (await manager.resolve(NAMES[0])).inbox.pending_ids()) == 1


@pytest.mark.parametrize("order", [NAMES, NAMES[::-1], [NAMES[1], NAMES[0], NAMES[2]]])
@pytest.mark.asyncio
async def test_shared_collector_attempts_all_recipients_and_preserves_successful_checkpoints(tmp_path, order):
    note = source_note(tmp_path)
    expected = {note.relative_to(tmp_path).as_posix(): note.stat().st_mtime_ns}
    async with running_system(tmp_path, runtimes=memory_runtimes()) as (manager, context, _):
        blocked = [await manager.resolve(name) for name in (NAMES[0], NAMES[2])]
        for runtime in blocked:
            runtime.inbox.max_pending_items = 1
            await queue_event(manager, name=runtime.name, identifier="occupied")
        await ConnectorControls(tmp_path, "metadata").update(f"{NAMES[0]}_cron", runtime_names=order)
        for _ in range(2):
            with pytest.raises(RuntimeError) as failure:
                await scanner(context, manager)(RuntimeContext())
            assert "Daily memory delivery failed" in str(failure.value)
            for runtime in blocked:
                assert runtime.name in str(failure.value) and "capacity" in str(failure.value)
                assert await runtime.inbox.pending_ids() == {"occupied"}
                assert not (tmp_path / f"metadata/memory_dream/{runtime.name}.json").exists()
            healthy = await manager.resolve(NAMES[1])
            assert len(await healthy.inbox.pending_ids()) == 1
            checkpoint = tmp_path / f"metadata/memory_dream/{NAMES[1]}.json"
            assert json.loads(checkpoint.read_text()) == expected
        for runtime in blocked:
            batch = await runtime.inbox.claim()
            await runtime.inbox.ack(batch["token"])
        assert (await scanner(context, manager)(RuntimeContext())).answer["queued"] == 2
        for name in NAMES:
            assert len(await (await manager.resolve(name)).inbox.pending_ids()) == 1
            assert json.loads((tmp_path / f"metadata/memory_dream/{name}.json").read_text()) == expected
    async with running_system(tmp_path, runtimes=memory_runtimes()) as (manager, context, _):
        assert (await scanner(context, manager)(RuntimeContext())).answer["queued"] == 0
        for name in NAMES:
            assert len(await (await manager.resolve(name)).inbox.pending_ids()) == 1


@pytest.mark.parametrize("invalid", ["missing", "proactive_memory", "clock"])
@pytest.mark.asyncio
async def test_invalid_recipient_does_not_block_another_subscriber(tmp_path, invalid):
    source_note(tmp_path)
    async with running_system(tmp_path, runtimes=memory_runtimes()) as (manager, context, _):
        if invalid == "clock":
            await manager.create({"agent_name": "clock", "agent_type": "time", "schedule": "0 8 * * *"})
        await ConnectorControls(tmp_path, "metadata").update(
            f"{NAMES[0]}_cron",
            runtime_names=[invalid, NAMES[1]],
        )
        with pytest.raises(RuntimeError, match=invalid):
            await scanner(context, manager)(RuntimeContext())
        assert len(await (await manager.resolve(NAMES[1])).inbox.pending_ids()) == 1
        assert (tmp_path / f"metadata/memory_dream/{NAMES[1]}.json").exists()
        assert not (tmp_path / f"metadata/memory_dream/{invalid}.json").exists()


@pytest.mark.asyncio
async def test_collector_cancellation_stops_the_remaining_fanout(tmp_path, monkeypatch):
    source_note(tmp_path)
    async with running_system(tmp_path, runtimes=memory_runtimes()) as (manager, context, _):
        await ConnectorControls(tmp_path, "metadata").update(f"{NAMES[0]}_cron", runtime_names=NAMES[:2])
        append = manager.append_events

        async def interrupted(name, *args, **kwargs):
            if name == NAMES[0]:
                raise asyncio.CancelledError
            return await append(name, *args, **kwargs)

        monkeypatch.setattr(manager, "append_events", interrupted)
        with pytest.raises(asyncio.CancelledError):
            await scanner(context, manager)(RuntimeContext())
        assert not await (await manager.resolve(NAMES[1])).inbox.pending_ids()
        assert not (tmp_path / "metadata/memory_dream").exists()


@pytest.mark.parametrize("status", ["completed", "failed"])
@pytest.mark.asyncio
async def test_scan_waits_for_source_commit_or_failed_draft_cleanup(tmp_path, monkeypatch, status):
    async with running_system(tmp_path, runtimes=memory_runtimes()) as (manager, context, wrapper):
        source = await manager.resolve("proactive_memory")
        target = await manager.resolve(NAMES[0])
        written, release, waiting = asyncio.Event(), asyncio.Event(), asyncio.Event()
        prepare, execution = RoundRecord.prepare, source.execution
        record_path = None

        async def remember_path(record, path):
            nonlocal record_path
            await prepare(record, path)
            record_path = path

        @asynccontextmanager
        async def observe_execution():
            if source.execution_lock.locked():
                waiting.set()
            async with execution():
                yield

        async def generate(_query, **options):
            source.files.write(
                record_path,
                '---\nreminder_priority: skip\nreminder_message: ""\n---\nVerified evidence.\n',
            )
            written.set()
            await release.wait()
            yield reply_end(options["resume"], status)

        monkeypatch.setattr(RoundRecord, "prepare", remember_path)
        monkeypatch.setattr(source, "execution", observe_execution)
        monkeypatch.setattr(wrapper, "reply_stream", generate)
        await queue_event(manager, name=source.name)
        round_task = asyncio.create_task(context.jobs["run_proactive_agent"](agent_name=source.name))
        await asyncio.wait_for(written.wait(), timeout=5)
        scan_task = asyncio.create_task(scanner(context, manager)(RuntimeContext()))
        try:
            await asyncio.wait_for(waiting.wait(), timeout=5)
            assert not scan_task.done() and not await target.inbox.pending_ids()
        finally:
            release.set()
        response, scanned = await asyncio.gather(round_task, scan_task)
        completed = status == "completed"
        assert response.success is completed
        assert scanned.answer["queued"] == int(completed)
        assert record_path.exists() is completed
        assert bool(await target.inbox.pending_ids()) is completed
        assert len(await source.inbox.receipts()) == int(completed)


@pytest.mark.parametrize(
    "source,target,error",
    [
        ("missing", NAMES[0], ValueError),
        (NAMES[0], NAMES[1], ValueError),
        ("proactive_memory", "proactive_memory", RuntimeError),
    ],
)
@pytest.mark.asyncio
async def test_invalid_source_never_falls_back_to_scanning_everything(tmp_path, source, target, error):
    source_note(tmp_path)
    async with running_system(tmp_path, runtimes=memory_runtimes()) as (manager, context, _):
        with pytest.raises(error):
            await scanner(context, manager, target, source)(RuntimeContext())
        assert not (tmp_path / "metadata/memory_dream").exists()


@pytest.mark.asyncio
async def test_list_reads_all_source_metadata_in_the_injected_bucket(tmp_path):
    async with running_system(tmp_path) as (_, context, _):
        context.app_config.digest_dir = "knowledge"
        directory = tmp_path / "knowledge/personal"
        directory.mkdir(parents=True)
        for i in range(105):
            (directory / f"{i:03}.md").write_text(
                f"---\nname: Item {i}\ndescription: >-\n  Long\n  description {i}\n---\nBody",
                encoding="utf-8",
            )
        (directory / "broken.md").write_text("---\nname: [broken\n---\n", encoding="utf-8")
        other = tmp_path / "knowledge/wiki"
        other.mkdir()
        (other / "hidden.md").write_text("---\nname: Other category\n---\n", encoding="utf-8")
        response = await ListDigestMemoryStep(app_context=context)(RuntimeContext(_digest_bucket="personal"))
        result = json.loads(response.answer)
        assert result["directory"] == "knowledge/personal"
        assert result["total"] == 106
        assert result["items"][0]["description"] == "Long description 0"
        assert "error" in result["items"][-1]
        assert all(item["path"].startswith("knowledge/personal/") for item in result["items"])
        with pytest.raises(ValueError):
            await ListDigestMemoryStep(app_context=context)(RuntimeContext(_digest_bucket="../wiki"))
        with pytest.raises(ValueError):
            await ListDigestMemoryStep(app_context=context)(RuntimeContext(_digest_bucket="personal", path="wiki"))


@pytest.mark.asyncio
async def test_search_scope_filters_recall_and_default_link_expansion(tmp_path, monkeypatch):
    chunks = [
        _chunk("outside", "daily/evidence.md", "Outside", "keyword", 100),
        _chunk("prefix", "knowledge-other/fake.md", "Similar prefix", "keyword", 90),
        _chunk("inside", "knowledge/personal/preference.md", "Inside", "keyword", 1),
        _chunk("related", "knowledge/wiki/concept.md", "Related", "keyword", 0.5),
    ]
    store = TaggedFakeSearchStore(chunks=chunks)

    async def outlinks(path):
        return [
            FileLink(source_path=path, target_path="daily/source.md"),
            FileLink(source_path=path, target_path="knowledge-other/outside.md"),
            FileLink(source_path=path, target_path="knowledge/procedure/method.md"),
        ]

    async def inlinks(path):
        return [
            FileLink(source_path="daily/another.md", target_path=path),
            FileLink(source_path="knowledge/wiki/upstream.md", target_path=path),
        ]

    monkeypatch.setattr(store, "get_outlinks", outlinks)
    monkeypatch.setattr(store, "get_inlinks", inlinks)
    async with running_system(tmp_path) as (_, context, _):
        context.app_config.digest_dir = "knowledge"
        step = SearchStep(app_context=context, file_store=store, max_links_per_direction=1)
        response = await step(
            RuntimeContext(
                query="memory",
                limit=2,
                _search_scope="digest",
                search_filter={"prefixes": ["daily/"]},
            ),
        )
        assert {item["path"] for item in response.metadata["results"]} == {
            "knowledge/personal/preference.md",
            "knowledge/wiki/concept.md",
        }
        for expansion in response.metadata["link_expansion"].values():
            assert [item["path"] for item in expansion["outlinks"]] == ["knowledge/procedure/method.md"]
            assert [item["path"] for item in expansion["inlinks"]] == ["knowledge/wiki/upstream.md"]
        assert all(call[-1]["path_prefix"] == "knowledge/" for call in store.calls)
        disabled = await step(RuntimeContext(query="memory", _search_scope="digest", expand_links=False))
        assert disabled.metadata["link_expansion"] == {}


def reply_end(session_id, status="completed"):
    return StreamChunk(
        chunk_type="reply_end",
        status=status,
        chunk={
            "session_id": session_id,
            "status": status,
            "result": "Processed",
            "structured_output": None,
            "usage": None,
            "error": None,
            "raw": {},
        },
    )


@pytest.mark.parametrize("preset", NAMES)
@pytest.mark.parametrize("language", ["en", "zh"])
@pytest.mark.asyncio
async def test_memory_round_queues_one_p2_summary_directly(tmp_path, monkeypatch, preset, language):
    async with running_system(tmp_path, language=language, runtimes=[runtime_config(preset)]) as (
        manager,
        context,
        wrapper,
    ):
        runtime = await manager.resolve("monitor")
        await queue_event(manager)

        async def generate(query, **options):
            assert runtime.task_path.read_text() in query
            assert f"`{tmp_path.resolve()}`" in query
            assert len(options["skills"]) == 1 and options["skills"][0]["name"].startswith("memory-dream-")
            injected = options["injected_job_kwargs"]
            rejected = await context.jobs["submit_summary"](
                content="From an earlier round",
                **{**injected, "_run_id": "expired"},
            )
            assert not rejected.success and not await runtime.outbox.entries()
            listing = await context.jobs["list_digest_memory"](**injected)
            assert listing.success, listing.answer
            assert json.loads(listing.answer)["directory"].endswith(injected["_digest_bucket"])
            response = await context.jobs["submit_summary"](content="Updated a useful memory.", **injected)
            assert response.success, response.answer
            assert runtime.active_run["notification_requested"] is True
            queued = await runtime.outbox.entries()
            assert len(queued) == 1 and queued[0].notification.record_path is None
            assert queued[0].notification.message == "Updated a useful memory."
            assert queued[0].notification.priority == "P2"
            # Same call is idempotent; another message cannot replace an already queued one.
            repeated = await context.jobs["submit_summary"](content="Updated a useful memory.", **injected)
            assert repeated.success and repeated.answer == response.answer
            different = await context.jobs["submit_summary"](content="Different", **injected)
            assert not different.success
            empty = await context.jobs["submit_summary"](content=" ", **injected)
            assert empty.success and not empty.answer["submitted"]
            assert len(await runtime.outbox.entries()) == 1
            await runtime.recover_handoffs()
            chat = context.components["agent_runtime"]["Remy"]
            assert len(await chat.inbox.pending_ids()) == 1  # No need to wait for the model's final reply.
            yield reply_end(options["resume"])

        monkeypatch.setattr(wrapper, "reply_stream", generate)
        response = await context.jobs["run_proactive_agent"](agent_name="monitor")
        assert response.success, response.answer
        assert not await runtime.inbox.pending_ids()
        receipt = (await runtime.inbox.receipts())[-1]
        assert receipt.metadata["record_paths"] == [] and receipt.metadata["notification"] is None
        assert receipt.metadata["notification_requested"] is True
        assert receipt.metadata["notification_requested"] is True
        assert runtime.last_run["notification_requested"] is True
        assert not (tmp_path / "daily").exists()
        assert not list(runtime.directory.rglob("summary_*.md"))
        chat = context.components["agent_runtime"]["Remy"]
        references = await chat.inbox.pending_references()
        assert len(references) == 1
        item = await chat.reminder_item(references[0])
        assert item["priority"] == "P2" and item["message"] == "Updated a useful memory."
        stale = await context.jobs["submit_summary"](content="Late", _agent_name="monitor", _run_id="expired")
        assert not stale.success


@pytest.mark.parametrize("content,status", [(None, "completed"), (" ", "completed"), ("Saved", "failed")])
@pytest.mark.asyncio
async def test_no_submission_is_silent_and_queued_summary_survives_later_model_failure(
    tmp_path,
    monkeypatch,
    content,
    status,
):
    async with running_system(tmp_path, runtimes=[runtime_config("dream_personal")]) as (manager, context, wrapper):
        runtime = await manager.resolve("monitor")
        await queue_event(manager)

        async def generate(_query, **options):
            if content is not None:
                response = await context.jobs["submit_summary"](content=content, **options["injected_job_kwargs"])
                assert response.success
            yield reply_end(options["resume"], status)

        monkeypatch.setattr(wrapper, "reply_stream", generate)
        response = await context.jobs["run_proactive_agent"](agent_name="monitor")
        assert response.success is (status == "completed")
        assert bool(await runtime.inbox.pending_ids()) is (status != "completed")
        submitted = bool(content and content.strip())
        assert bool(await runtime.outbox.entries()) is submitted
        if status == "completed":
            assert (await runtime.inbox.receipts())[-1].metadata["notification_requested"] is submitted
        assert runtime.last_run.get("notification_requested", False) is submitted
        await runtime.recover_handoffs()
        assert bool(await context.components["agent_runtime"]["Remy"].inbox.pending_ids()) is submitted
        assert not list(tmp_path.rglob("summary_*.md"))


def test_standard_markdown_links_resolve_relative_paths_and_ignore_code_and_external_targets():
    text = """See [method](../procedure/a%20b.md#Checks) and [source](../../daily/note.md).
    [external](https://example.com/doc.md) [escape](../../../outside.md)
    `[code](ignored.md)` ![image](picture.png)
    """
    links = markdown_file_links(text, "digest/personal/preference.md")
    assert {(link.target_path, link.target_anchor) for link in links} == {
        ("digest/procedure/a b.md", "Checks"),
        ("daily/note.md", None),
    }


@pytest.mark.parametrize(
    "example",
    [
        "> ~~~markdown\n> [example](example.md)\n> ~~~",
        "- ~~~markdown\n  [example](example.md)\n  ~~~",
        "> - ~~~markdown\n>   [example](example.md)\n>   ~~~",
        "> ~~~markdown\n> [example](example.md)",
        "- ~~~markdown\n  [example](example.md)",
        "~~~markdown\n- ~~~\n[example](example.md)\n~~~",
        "~~~markdown\n> ~~~\n[example](example.md)\n~~~",
    ],
)
def test_container_code_examples_do_not_create_graph_edges(example):
    content = f"[Before](before.md)\n\n{example}\n\n[After](after.md)\n"
    assert {link.target_path for link in markdown_file_links(content, "note.md")} == {"before.md", "after.md"}


@pytest.mark.parametrize("later_round", [None, {"run_id": "later", "notification_requested": False}])
@pytest.mark.asyncio
async def test_summary_submission_does_not_mutate_a_later_round(tmp_path, monkeypatch, later_round):
    async with running_system(tmp_path, runtimes=[runtime_config("dream_personal")]) as (manager, context, _):
        runtime = await manager.resolve("monitor")
        await queue_event(manager)
        batch = await runtime.inbox.claim()
        runtime.last_started_at = runtime.now()
        runtime.begin_run(batch)
        original = runtime.active_run
        prepare = runtime.outbox.prepare_reference

        async def finish_during_write(reference):
            delivery = await prepare(reference)
            runtime.active_run = later_round
            return delivery

        monkeypatch.setattr(runtime.outbox, "prepare_reference", finish_during_write)
        response = await context.jobs["submit_summary"](
            content="Verified change",
            _agent_name=runtime.name,
            _run_id=original["run_id"],
        )
        assert response.success, response.answer
        assert original["notification_requested"] is True
        assert runtime.active_run is later_round
        if later_round is not None:
            assert later_round["notification_requested"] is False
        assert len(await runtime.outbox.entries()) == 1


@pytest.mark.asyncio
async def test_queued_summary_recovers_delivery_after_restart(tmp_path, monkeypatch):
    definition = runtime_config("dream_personal")
    async with running_system(tmp_path, runtimes=[definition]) as (manager, context, wrapper):
        runtime = await manager.resolve("monitor")
        await queue_event(manager)

        async def generate(_query, **options):
            response = await context.jobs["submit_summary"](content="Saved change", **options["injected_job_kwargs"])
            assert response.success
            yield reply_end(options["resume"])

        async def unavailable(_identifier):
            raise TimeoutError("Receiver temporarily unavailable")

        monkeypatch.setattr(wrapper, "reply_stream", generate)
        monkeypatch.setattr(runtime.outbox, "deliver", unavailable)
        response = await context.jobs["run_proactive_agent"](agent_name="monitor")
        assert response.success, response.answer
        await runtime.recover_handoffs()
        assert not await runtime.inbox.pending_ids() and runtime.delivery_error
        assert not await context.components["agent_runtime"]["Remy"].inbox.pending_ids()
    async with running_system(tmp_path, runtimes=[definition]) as (manager, context, _):
        runtime = await manager.resolve("monitor")
        receipt = (await runtime.inbox.receipts())[-1]
        assert receipt.metadata["notification_requested"] is True
        await runtime.recover_handoffs()
        chat = context.components["agent_runtime"]["Remy"]
        references = await chat.inbox.pending_references()
        assert len(references) == 1
        assert (await chat.reminder_item(references[0]))["message"] == "Saved change"
        await runtime.recover_handoffs()
        assert len(await chat.inbox.pending_references()) == 1


@pytest.mark.asyncio
async def test_large_markdown_still_indexes_standard_links_without_a_block_ast(tmp_path, monkeypatch):
    from reme.components.file_chunker.markdown_file_chunker import MarkdownFileChunker
    import mistletoe.block_token

    source = tmp_path / "note.md"
    source.write_text(
        "# One\n\n[Related](digest/wiki/topic.md)\n\n# Two\n\n[[digest/wiki/topic.md]]\n",
        encoding="utf-8",
    )

    def forbidden_ast(*_args, **_kwargs):
        raise AssertionError("Large-document fallback must not construct a block AST")

    monkeypatch.setattr(mistletoe.block_token, "Document", forbidden_ast)
    context = ApplicationContext(workspace_dir=str(tmp_path))
    async with MarkdownFileChunker(max_ast_sections=1, app_context=context) as chunker:
        node, chunks = await chunker.chunk(source)
    assert chunks
    assert [(link.source_path, link.target_path) for link in node.links] == [("note.md", "digest/wiki/topic.md")]


@pytest.mark.parametrize("action", ["send", "skip"])
@pytest.mark.asyncio
async def test_inline_and_record_reminders_share_chat_delivery_and_readonly_views(tmp_path, monkeypatch, action):
    from reme.steps.proactive.chat import ProcessChatNotificationsStep
    from reme.steps.proactive.tools import SubmitChatReplyStep
    from .proactive_helpers import emit_notification
    from .test_proactive_overview import overview_views

    async with running_system(tmp_path, runtimes=[runtime_config("dream_personal")]) as (manager, context, wrapper):
        runtime = await manager.resolve("monitor")
        await queue_event(manager)

        async def generate(_query, **options):
            response = await context.jobs["submit_summary"](
                content="Updated preference",
                **options["injected_job_kwargs"],
            )
            assert response.success
            yield reply_end(options["resume"])

        monkeypatch.setattr(wrapper, "reply_stream", generate)
        await context.jobs["run_proactive_agent"](agent_name="monitor")
        await runtime.recover_handoffs()
        record = await emit_notification(manager, context, name="legacy", priority="P2")
        chat = context.components["agent_runtime"]["Remy"]
        references = await chat.inbox.pending_references()
        inline = next(ref for ref in references if ref.record_path is None)
        views = overview_views(manager, context)
        for name in ("monitor", "Remy"):
            item = await views.views.read_reminder(name, inline.id)
            assert item["message"] == "Updated preference" and item["trace"]["record_paths"] == []
        overview = await views.read()
        assert not overview["errors"]
        assert any(row["notification"]["id"] == inline.id for row in overview["remy_inbox"]["items"])
        assert all(row["path"] != inline.id for row in overview["workspace"])

        async def reply(query, **options):
            assert "Updated preference" in query and "Verified result" in query
            return await SubmitChatReplyStep(app_context=context, agent_runtime="Remy")(
                action=action,
                **({"content": "Memory and legacy updates"} if action == "send" else {}),
                **options["injected_job_kwargs"],
            )

        monkeypatch.setattr(wrapper, "reply", reply)
        response = await ProcessChatNotificationsStep(app_context=context, agent_runtime="Remy")(
            priority="P2",
            msg_ids=[ref.id for ref in references],
        )
        assert response.success and response.answer["sent"] is (action == "send")
        assert not await chat.inbox.pending_ids()
        for ref in references:
            assert (await chat.inbox.processed(ref.id)).metadata["decision"] == action
        if action == "send":
            delivery = (await chat.outbox.entries())[0]
            assert delivery.status == "acknowledged"
            assert set(delivery.record_versions) == {inline.id, record.record_path}
            message = await views.views.read_reminder("Remy", PROACTIVE_MESSAGE_ID_PREFIX + delivery.message_id)
            assert message["trace"]["record_paths"] == [record.record_path]
            overview = await views.read()
            assert overview["reminders"][0]["record_paths"] == [record.record_path]
        assert not (tmp_path / inline.id).exists()

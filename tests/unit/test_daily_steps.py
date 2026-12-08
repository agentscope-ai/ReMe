"""Tests for daily-aware steps: daily_list / daily_reindex / daily_write.

Sets up a small ``daily/`` tree with mixed dates and exercises note
listing / index-rebuild operations. Body authoring and frontmatter
mutations are generic CRUD (covered in test_crud_steps and
test_property_steps).

A daily note is the single file ``daily/<YYYY-MM-DD>/<name>.md``
(no folder, no sibling materials).

``daily_list`` is a **pure read** — it never refreshes the index.
Use ``daily_reindex`` explicitly when the index page needs to be
rebuilt (e.g. after batch flows or a ``frontmatter_update`` that
touched ``name`` / ``description``).

Note: status / lifecycle / scope / role / source are no longer
core-reserved fields — the reme schema reserves only name /
description (both optional). Opinionated state machines belong
to the plugin layer.
"""

# pylint: disable=protected-access

import asyncio
from contextlib import chdir as temp_chdir
import tempfile
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import frontmatter

from reme.core.context import ApplicationContext
from reme.components.file_store import LocalFileStore
from reme.enumeration import ComponentEnum
from reme.schema import ApplicationConfig
from reme.core.context import RuntimeContext
from reme.components.agent_wrapper import BaseAgentWrapper
from reme.steps.evolve.auto_memory import AutoMemoryStep
from reme.steps.file_io.daily_write import DailyWriteStep
from reme.steps.file_io import (
    daily_list as daily_list_step,
    daily_reindex as daily_reindex_step,
    daily_write as daily_write_step,
)

warnings.filterwarnings("ignore", category=DeprecationWarning, module="jieba")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="pkg_resources")


def _today() -> str:
    from reme.steps.evolve import now

    return now(ApplicationConfig().timezone).strftime("%Y-%m-%d")


async def _make_store_with_dailies(entries: list[tuple[str, str, str]]) -> LocalFileStore:
    """Seed the workspace with daily notes.

    entries: list of (date, name, body). Each tuple creates
    ``daily/<date>/<name>.md`` with a minimal ``name``-only frontmatter —
    no opinionated status / lifecycle axes.
    """
    store = LocalFileStore(name="t", embedding_store="")
    await store.start()
    for day, name, body in entries:
        day_dir = Path.cwd() / "daily" / day
        day_dir.mkdir(parents=True, exist_ok=True)
        text = f"---\nname: {name}\n---\n{body}\n"
        (day_dir / f"{name}.md").write_text(text, encoding="utf-8")
    return store


def _metadata(step) -> dict:
    return step.context.response.metadata


async def _seed_note(date: str, filename: str, name: str = "", description: str = "", **metadata) -> None:
    """Write ``daily/<date>/<filename>.md`` with optional frontmatter."""
    day_dir = Path.cwd() / "daily" / date
    day_dir.mkdir(parents=True, exist_ok=True)
    fm_lines = [f"name: {name or filename}"]
    if description:
        fm_lines.append(f"description: {description}")
    for key, value in metadata.items():
        fm_lines.append(f"{key}: {value}")
    text = "---\n" + "\n".join(fm_lines) + "\n---\nbody\n"
    (day_dir / f"{filename}.md").write_text(text, encoding="utf-8")


async def _make_daily_write_step(store: LocalFileStore, workspace_dir: str):
    """Build ``daily_write`` in a minimal app context."""
    app_context = ApplicationContext(workspace_dir=workspace_dir)
    app_context.components[ComponentEnum.FILE_STORE] = {"default": store}
    return daily_write_step.DailyWriteStep(app_context=app_context)


# -- daily_list_step ----------------------------------------------------------


@pytest.mark.asyncio
async def test_daily_list_default_date_is_today():
    """No ``date`` arg ⇒ falls back to today; only today's notes returned."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store_with_dailies(
            [
                (_today(), "today-a", "today a"),
                (_today(), "today-b", "today b"),
                ("2026-05-17", "yesterday", "y"),
            ],
        )
        app_context = ApplicationContext(workspace_dir=tmp)
        app_context.components[ComponentEnum.FILE_STORE] = {"default": store}
        step = daily_list_step.DailyListStep(file_store=store, app_context=app_context)
        await step()
        payload = _metadata(step)
        assert payload["date"] == _today()
        assert payload["count"] == 2
        answer = step.context.response.answer
        assert f"daily/{_today()}/today-a.md" in answer
        assert f"daily/{_today()}/today-b.md" in answer
        await store.close()


@pytest.mark.asyncio
async def test_daily_list_filters_by_date():
    """Explicit ``date`` scopes to that day's folder."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store_with_dailies(
            [
                ("2026-05-18", "a", "a"),
                ("2026-05-17", "b", "b"),
            ],
        )
        step = daily_list_step.DailyListStep(file_store=store)
        await step(date="2026-05-18")
        payload = _metadata(step)
        assert payload["date"] == "2026-05-18"
        assert payload["count"] == 1
        answer = step.context.response.answer
        assert "daily/2026-05-18/a.md" in answer
        await store.close()


@pytest.mark.asyncio
async def test_daily_list_returns_path_and_frontmatter_notes():
    """Each note row exposes path plus the full frontmatter dict."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = LocalFileStore(name="t", embedding_store="")
        await store.start()
        await _seed_note(
            "2026-05-18",
            "Alpha Project",
            name="Alpha Project",
            description="JWT auth migration",
            session_id="session-123",
            source_conversation='"[[sessions/dialog/session-123.jsonl]]"',
        )
        step = daily_list_step.DailyListStep(file_store=store)
        await step(date="2026-05-18")
        payload = _metadata(step)
        assert payload["count"] == 1
        assert payload["notes"] == [
            {
                "path": "daily/2026-05-18/Alpha Project.md",
                "name": "Alpha Project",
                "description": "JWT auth migration",
                "session_id": "session-123",
                "source_conversation": "[[sessions/dialog/session-123.jsonl]]",
            },
        ]
        answer = step.context.response.answer
        assert "daily/2026-05-18/Alpha Project.md" in answer
        assert "Alpha Project" in answer
        assert "JWT auth migration" in answer
        assert "session-123" in answer
        assert "[[sessions/dialog/session-123.jsonl]]" in answer
        await store.close()


@pytest.mark.asyncio
async def test_daily_list_ignores_subdirectories():
    """Subdirectories under the day folder are skipped — only direct .md files count."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store_with_dailies(
            [
                ("2026-05-18", "main", "main body"),
            ],
        )
        stray = Path(tmp) / "daily" / "2026-05-18" / "old-folder"
        stray.mkdir(parents=True, exist_ok=True)
        (stray / "old-folder.md").write_text(
            "---\nname: old\n---\nstale\n",
            encoding="utf-8",
        )

        step = daily_list_step.DailyListStep(file_store=store)
        await step(date="2026-05-18")
        payload = _metadata(step)
        assert payload["count"] == 1
        answer = step.context.response.answer
        assert "daily/2026-05-18/main.md" in answer
        await store.close()


@pytest.mark.asyncio
async def test_daily_list_empty_when_no_daily_dir():
    """No daily/ folder ⇒ empty notes list, no crash."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = LocalFileStore(name="t", embedding_store="")
        await store.start()
        step = daily_list_step.DailyListStep(file_store=store)
        await step(date="2026-05-18")
        payload = _metadata(step)
        assert payload == {"date": "2026-05-18", "count": 0, "notes": []}
        await store.close()


@pytest.mark.asyncio
async def test_daily_list_does_not_refresh_index():
    """daily_list is a pure read — it must NOT touch daily/<date>.md."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store_with_dailies(
            [
                ("2026-05-18", "alpha", "a"),
                ("2026-05-18", "beta", "b"),
            ],
        )
        index_path = Path(tmp) / "daily" / "2026-05-18.md"
        assert not index_path.exists()

        step = daily_list_step.DailyListStep(file_store=store)
        await step(date="2026-05-18")

        assert not index_path.exists(), "daily_list must not refresh the day index — use daily_reindex"
        await store.close()


@pytest.mark.asyncio
async def test_daily_list_response_shape():
    """daily_list returns {date, count, notes}."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store_with_dailies(
            [
                ("2026-05-18", "alpha", "a"),
            ],
        )
        step = daily_list_step.DailyListStep(file_store=store)
        await step(date="2026-05-18")
        payload = _metadata(step)
        assert set(payload.keys()) == {"date", "count", "notes"}
        assert payload["notes"] == [{"path": "daily/2026-05-18/alpha.md", "name": "alpha"}]
        await store.close()


# -- daily_write_step ---------------------------------------------------------


@pytest.mark.asyncio
async def test_daily_write_delegates_to_write_and_refreshes_index():
    """``daily_write`` writes body/frontmatter through ``write_step`` and refreshes the day index."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store_with_dailies([])
        step = await _make_daily_write_step(store, tmp)

        await step(
            name="project-plan",
            description="Plan note",
            session_id="2f85a30f4faa41b39380cabb647c1b5b",
            content="body text",
            metadata={"tag": "kept"},
        )
        payload = _metadata(step)

        assert step.context.response.success is True
        assert payload["path"] == f"daily/{_today()}/project-plan.md"
        assert payload["source_conversation"] == "[[session/dialog/2f85a30f4faa41b39380cabb647c1b5b.jsonl]]"

        note = Path(tmp) / "daily" / _today() / "project-plan.md"
        post = frontmatter.loads(note.read_text(encoding="utf-8"))
        assert post.metadata["name"] == "project-plan"
        assert post.metadata["description"] == "Plan note"
        assert post.metadata["session_id"] == "2f85a30f4faa41b39380cabb647c1b5b"
        assert post.metadata["source_conversation"] == "[[session/dialog/2f85a30f4faa41b39380cabb647c1b5b.jsonl]]"
        assert post.metadata["tag"] == "kept"
        assert post.content.strip() == "body text"

        index = Path(tmp) / "daily" / f"{_today()}.md"
        assert index.is_file()
        assert f"[[daily/{_today()}/project-plan.md]]" in index.read_text(encoding="utf-8")
        await store.close()


@pytest.mark.asyncio
async def test_daily_write_reports_unreadable_index_without_losing_note(tmp_path):
    """A successful note write remains durable when its derived index is unreadable."""

    with temp_chdir(tmp_path):
        store = LocalFileStore(name="t", embedding_store="")
        index = tmp_path / "daily" / "2026-05-18.md"
        index.parent.mkdir(parents=True)
        damaged = b"---\ntags: [\n---\nold index\n"
        index.write_bytes(damaged)
        step = await _make_daily_write_step(store, str(tmp_path))

        async def write_note(_specs, **kwargs):
            note = tmp_path / kwargs["path"]
            note.parent.mkdir(parents=True, exist_ok=True)
            note.write_text(
                f"---\nname: {kwargs['name']}\ndescription: {kwargs['description']}\n"
                f"session_id: {kwargs['metadata']['session_id']}\n---\n{kwargs['content']}\n",
                encoding="utf-8",
            )
            return [SimpleNamespace(success=True, answer="note written")]

        async def failed_refresh(*_args, **_kwargs):
            return {
                "date": "2026-05-18",
                "path": "daily/2026-05-18.md",
                "notes": [],
                "created": False,
                "changed": False,
                "error": "daily index is unreadable: malformed YAML",
            }

        step.dispatch_steps = write_note

        with patch("reme.steps.file_io.daily_write.refresh_day_index", new=failed_refresh):
            await step(
                name="project-plan",
                description="Plan note",
                session_id="session-1",
                content="body text",
                date="2026-05-18",
            )

        response = step.context.response
        assert response.success is False
        assert response.answer.startswith("Error: daily index is unreadable:")
        assert response.metadata["index"]["changed"] is False
        assert (tmp_path / "daily/2026-05-18/project-plan.md").is_file()
        assert index.read_bytes() == damaged


@pytest.mark.asyncio
async def test_daily_write_preserves_notes_when_different_sessions_choose_same_name():
    """A name collision gets a unique path and keeps each note's provenance."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store_with_dailies([])
        first = await _make_daily_write_step(store, tmp)
        second = await _make_daily_write_step(store, tmp)

        await first(
            name="project-plan",
            description="First session",
            session_id="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            content="facts from session A",
            date="2026-05-18",
        )
        await second(
            name="project-plan",
            description="Second session",
            session_id="bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            content="facts from session B",
            date="2026-05-18",
        )
        await second(
            name="project-plan",
            description="Second session refined",
            session_id="bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            content="updated facts from session B",
            date="2026-05-18",
        )

        first_path = Path(tmp) / "daily/2026-05-18/project-plan.md"
        second_path = Path(tmp) / "daily/2026-05-18/project-plan-2.md"
        first_note = frontmatter.loads(first_path.read_text(encoding="utf-8"))
        second_note = frontmatter.loads(second_path.read_text(encoding="utf-8"))
        assert first_note.content.strip() == "facts from session A"
        assert first_note.metadata["session_id"] == "a" * 32
        assert second_note.content.strip() == "updated facts from session B"
        assert second_note.metadata["description"] == "Second session refined"
        assert second_note.metadata["session_id"] == "b" * 32
        assert _metadata(second)["path"] == "daily/2026-05-18/project-plan-2.md"
        index = (Path(tmp) / "daily/2026-05-18.md").read_text(encoding="utf-8")
        assert "[[daily/2026-05-18/project-plan.md]]" in index
        assert "[[daily/2026-05-18/project-plan-2.md]]" in index
        await store.close()


@pytest.mark.asyncio
async def test_daily_write_concurrent_collisions_claim_distinct_paths():
    """Concurrent sessions cannot claim the same daily-note path."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store_with_dailies([])
        steps = [await _make_daily_write_step(store, tmp) for _ in range(2)]
        sessions = ("a" * 32, "b" * 32)

        await asyncio.gather(
            *(
                step(
                    name="shared-topic",
                    description=f"Session {session[0]}",
                    session_id=session,
                    content=f"facts from {session[0]}",
                    date="2026-05-18",
                )
                for step, session in zip(steps, sessions)
            ),
        )

        note_dir = Path(tmp) / "daily/2026-05-18"
        notes = [frontmatter.loads(path.read_text(encoding="utf-8")) for path in sorted(note_dir.glob("*.md"))]
        assert len(notes) == 2
        assert {note.metadata["session_id"] for note in notes} == set(sessions)
        assert {note.content.strip() for note in notes} == {"facts from a", "facts from b"}
        await store.close()


@pytest.mark.asyncio
async def test_daily_write_same_session_race_reuses_claimed_path():
    """Overlapping writes from one session retry its claimed path instead of duplicating it."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store_with_dailies([])
        steps = [await _make_daily_write_step(store, tmp) for _ in range(2)]
        session_id = "a" * 32

        await asyncio.gather(
            *(
                step(
                    name="shared-topic",
                    description=f"Revision {index}",
                    session_id=session_id,
                    content=f"facts revision {index}",
                    date="2026-05-18",
                )
                for index, step in enumerate(steps)
            ),
        )

        note_dir = Path(tmp) / "daily/2026-05-18"
        notes = sorted(note_dir.glob("*.md"))
        assert [path.name for path in notes] == ["shared-topic.md"]
        post = frontmatter.loads(notes[0].read_text(encoding="utf-8"))
        assert post.metadata["session_id"] == session_id
        assert post.content.strip() in {"facts revision 0", "facts revision 1"}
        await store.close()


@pytest.mark.asyncio
async def test_daily_write_rechecks_note_ownership_before_overwriting():
    """A note replaced by another session after the ownership scan is not overwritten."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store_with_dailies([])
        step = await _make_daily_write_step(store, tmp)
        day = "2026-05-18"
        note_dir = Path(tmp) / "daily" / day
        note_dir.mkdir(parents=True)
        base_path = note_dir / "project-plan.md"
        base_path.write_text(
            "---\nname: project-plan\nsession_id: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n---\noriginal A\n",
            encoding="utf-8",
        )
        original_dispatch = step.dispatch_steps
        changed = False

        async def replace_after_ownership_scan(specs, **kwargs):
            nonlocal changed
            if not changed:
                replacement = note_dir / "replacement.tmp"
                replacement.write_text(
                    "---\nname: project-plan\nsession_id: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\n---\nnew B\n",
                    encoding="utf-8",
                )
                replacement.replace(base_path)
                changed = True
            return await original_dispatch(specs, **kwargs)

        step.dispatch_steps = replace_after_ownership_scan
        await step(
            name="project-plan",
            description="Session A",
            session_id="a" * 32,
            content="new A",
            date=day,
        )

        assert step.context.response.success is True
        assert step.context.response.metadata["path"] == f"daily/{day}/project-plan-2.md"
        base = frontmatter.loads(base_path.read_text(encoding="utf-8"))
        suffixed = frontmatter.loads((note_dir / "project-plan-2.md").read_text(encoding="utf-8"))
        assert base.metadata["session_id"] == "b" * 32
        assert base.content.strip() == "new B"
        assert suffixed.metadata["session_id"] == "a" * 32
        assert suffixed.content.strip() == "new A"
        await store.close()


@pytest.mark.asyncio
async def test_auto_memory_keeps_suffixed_daily_note_path_on_unchanged_update():
    """An unchanged semantic name does not move a collision-allocated note onto another session's file."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        workspace = Path(tmp)
        app_context = ApplicationContext(workspace_dir=tmp)
        store = await _make_store_with_dailies([])
        app_context.components[ComponentEnum.FILE_STORE] = {"default": store}

        async def daily_list_job(**kwargs):
            step = daily_list_step.DailyListStep(app_context=app_context, file_store=store)
            response = await step(**kwargs)
            return response or step.context.response

        app_context.jobs["daily_list"] = daily_list_job
        day = "2026-05-18"
        session_a = "a" * 32
        session_b = "b" * 32
        for session_id, content in ((session_a, "session A"), (session_b, "session B")):
            writer = DailyWriteStep(app_context=app_context, file_store=store)
            await writer(
                name="project-plan",
                description="Plan",
                session_id=session_id,
                content=content,
                date=day,
            )

        class NoopWrapper(BaseAgentWrapper):
            """Return a fixed response without changing the suffixed note."""

            async def reply(self, _inputs, **_kwargs):
                return self._reply_result(session_id=session_b, result="unchanged", raw={})

        step = AutoMemoryStep(app_context=app_context, file_store=store, agent_wrapper=NoopWrapper())
        response = await step(
            RuntimeContext(
                messages=[
                    {"name": "user", "role": "user", "content": "remember this", "created_at": f"{day}T12:00:00"},
                ],
                session_id=session_b,
            ),
        )
        response = response or step.context.response

        assert response.success is True, response.answer
        assert response.metadata["path"] == f"daily/{day}/project-plan-2.md"
        base = frontmatter.loads((workspace / f"daily/{day}/project-plan.md").read_text(encoding="utf-8"))
        suffix = frontmatter.loads((workspace / f"daily/{day}/project-plan-2.md").read_text(encoding="utf-8"))
        assert base.metadata["session_id"] == session_a
        assert suffix.metadata["session_id"] == session_b
        assert suffix.content.strip() == "session B"
        assert sorted(path.name for path in (workspace / f"daily/{day}").glob("*.md")) == [
            "project-plan-2.md",
            "project-plan.md",
        ]
        await store.close()


@pytest.mark.asyncio
async def test_daily_write_same_session_reuses_its_note_path():
    """A session can refine its own note without creating another file."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store_with_dailies([])
        step = await _make_daily_write_step(store, tmp)
        kwargs = {"name": "project-plan", "session_id": "a" * 32, "date": "2026-05-18"}

        await step(**kwargs, description="First", content="initial")
        await step(**kwargs, description="Updated", content="refined")

        note_dir = Path(tmp) / "daily/2026-05-18"
        assert sorted(path.name for path in note_dir.glob("*.md")) == ["project-plan.md"]
        note = frontmatter.loads((note_dir / "project-plan.md").read_text(encoding="utf-8"))
        assert note.content.strip() == "refined"
        assert note.metadata["description"] == "Updated"
        await store.close()


@pytest.mark.asyncio
async def test_daily_write_rejects_model_session_id_mismatch(tmp_path):
    """Auto-memory's trusted session binding overrides model tool arguments."""
    store = await _make_store_with_dailies([])
    step = await _make_daily_write_step(store, str(tmp_path))

    await step(
        name="project-plan",
        description="Plan",
        session_id="b" * 32,
        _trusted_session_id="a" * 32,
        content="untrusted attribution",
        date="2026-05-18",
    )

    assert step.context.response.success is False
    assert "does not match the trusted session" in step.context.response.answer
    assert not (tmp_path / "daily/2026-05-18/project-plan.md").exists()
    await store.close()


@pytest.mark.asyncio
async def test_daily_write_accepts_explicit_date():
    """``daily_write`` can write historical notes instead of always using today's folder."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store_with_dailies([])
        step = await _make_daily_write_step(store, tmp)

        await step(
            name="historical-event",
            description="Historical note",
            session_id="locomo-session",
            content="body text",
            date="2023-01-19",
        )
        payload = _metadata(step)

        assert step.context.response.success is True
        assert payload["date"] == "2023-01-19"
        assert payload["path"] == "daily/2023-01-19/historical-event.md"
        assert (Path(tmp) / "daily" / "2023-01-19" / "historical-event.md").is_file()
        assert "[[daily/2023-01-19/historical-event.md]]" in (Path(tmp) / "daily" / "2023-01-19.md").read_text(
            encoding="utf-8",
        )
        await store.close()


@pytest.mark.asyncio
async def test_daily_write_rejects_timestamp_as_explicit_date():
    """Explicit ``date`` is strict YYYY-MM-DD, not a timestamp-like value."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store_with_dailies([])
        step = await _make_daily_write_step(store, tmp)

        await step(
            name="historical-event",
            description="Historical note",
            session_id="locomo-session",
            content="body text",
            date="2023-01-19T08:00:00",
        )

        assert step.context.response.success is False
        assert step.context.response.answer == "Error: date must be YYYY-MM-DD"
        assert step.context.response.metadata["date"] == "2023-01-19T08:00:00"
        assert not (Path(tmp) / "daily").exists()
        await store.close()


@pytest.mark.asyncio
async def test_daily_write_reserved_metadata_keys_are_overridden():
    """User metadata cannot override daily_write's fixed frontmatter fields."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store_with_dailies([])
        step = await _make_daily_write_step(store, tmp)

        await step(
            name="real-name",
            description="Real description",
            session_id="real-session",
            content="body",
            metadata={
                "name": "bad-name",
                "description": "bad-description",
                "session_id": "bad-session",
                "source_conversation": "[[bad]]",
                "priority": 2,
            },
        )

        post = frontmatter.loads((Path(tmp) / "daily" / _today() / "real-name.md").read_text(encoding="utf-8"))
        assert post.metadata["name"] == "real-name"
        assert post.metadata["description"] == "Real description"
        assert post.metadata["session_id"] == "real-session"
        assert post.metadata["source_conversation"] == "[[session/dialog/real-session.jsonl]]"
        assert post.metadata["priority"] == 2
        await store.close()


@pytest.mark.asyncio
async def test_daily_write_rejects_invalid_name_and_session_id():
    """Path-bearing fields are validated before write job execution."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store_with_dailies([])
        step = await _make_daily_write_step(store, tmp)

        await step(name="bad/name", description="d", session_id="ok", content="body")
        assert step.context.response.success is False
        await step(name="ok", description="d", session_id="bad/session", content="body")
        assert step.context.response.success is False
        assert not (Path(tmp) / "daily" / _today()).exists()
        await store.close()


# -- day index: daily/<date>.md ------------------------------------------


def _day_index_text(tmp: str, day: str) -> str:
    return (Path(tmp) / "daily" / f"{day}.md").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_day_index_lists_each_note():
    """Multiple notes all show up in the index notes block with name."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = LocalFileStore(name="t", embedding_store="")
        await store.start()
        await _seed_note("2026-05-18", "alpha", name="Alpha Project")
        await _seed_note("2026-05-18", "beta", name="Beta Project")

        await daily_reindex_step.DailyReindexStep(file_store=store)(date="2026-05-18")
        text = _day_index_text(tmp, "2026-05-18")
        assert "[[daily/2026-05-18/alpha.md]]" in text
        assert "[[daily/2026-05-18/beta.md]]" in text
        assert "Alpha Project" in text
        assert "Beta Project" in text
        await store.close()


@pytest.mark.asyncio
async def test_day_index_includes_note_descriptions():
    """Each note line inlines the full frontmatter (single-line, key: value pairs)."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = LocalFileStore(name="t", embedding_store="")
        await store.start()
        cases = [
            ("alpha", "Alpha Project", "实现 JWT auth 中间件，迁移 session middleware"),
            ("beta", "beta", "调研增值税新政对 SaaS 的影响"),
            ("gamma", "Gamma", ""),
        ]
        for sid, name, description in cases:
            await _seed_note("2026-05-18", sid, name=name, description=description)

        await daily_reindex_step.DailyReindexStep(file_store=store)(date="2026-05-18")
        text = _day_index_text(tmp, "2026-05-18")
        # name + description inline on the same line as the wikilink
        assert "[[daily/2026-05-18/alpha.md]] name: Alpha Project description: 实现 JWT auth 中间件" in text
        assert "[[daily/2026-05-18/beta.md]] name: beta description: 调研增值税新政对 SaaS 的影响" in text
        # gamma has no description → only name is emitted, no trailing `description:` cruft
        assert "[[daily/2026-05-18/gamma.md]] name: Gamma\n" in text or text.rstrip().endswith(
            "[[daily/2026-05-18/gamma.md]] name: Gamma",
        )
        assert "description:" not in text.split("[[daily/2026-05-18/gamma.md]]")[1].split("\n")[0]
        await store.close()


@pytest.mark.asyncio
async def test_day_index_hides_conversation_metadata():
    """The day index omits conversation metadata while keeping it in the returned notes payload."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = LocalFileStore(name="t", embedding_store="")
        await store.start()
        await _seed_note(
            "2026-05-18",
            "alpha",
            name="Alpha Project",
            description="JWT auth migration",
            session_id="session-123",
            source_conversation='"[[session/dialog/session-123.jsonl]]"',
        )

        refreshed = await daily_reindex_step.refresh_day_index(store, "2026-05-18", "daily")
        assert refreshed["notes"][0]["session_id"] == "session-123"
        assert refreshed["notes"][0]["source_conversation"] == "[[session/dialog/session-123.jsonl]]"

        text = _day_index_text(tmp, "2026-05-18")
        line = text.split("[[daily/2026-05-18/alpha.md]]", 1)[1].split("\n", 1)[0]
        assert "name: Alpha Project" in line
        assert "description: JWT auth migration" in line
        assert "session_id" not in line
        assert "session-123" not in line
        assert "source_conversation" not in line
        assert "[[session/dialog/session-123.jsonl]]" not in line
        await store.close()


@pytest.mark.asyncio
async def test_day_index_description_is_note_count():
    """The typed ``description`` field carries a one-line note-count digest."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store_with_dailies(
            [
                ("2026-05-18", "a", "a body"),
                ("2026-05-18", "b", "b body"),
            ],
        )
        step = daily_reindex_step.DailyReindexStep(file_store=store)
        await step(date="2026-05-18")

        text = _day_index_text(tmp, "2026-05-18")
        assert "description:" in text
        assert "2 note(s) today." in text
        await store.close()


@pytest.mark.asyncio
async def test_day_index_description_updates_when_note_count_changes():
    """Reindexing an existing day index refreshes the note-count description."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = LocalFileStore(name="t", embedding_store="")
        await store.start()
        await _seed_note("2026-05-18", "alpha")
        reindex = daily_reindex_step.DailyReindexStep(file_store=store)
        await reindex(date="2026-05-18")

        await _seed_note("2026-05-18", "beta")
        await reindex(date="2026-05-18")

        text = _day_index_text(tmp, "2026-05-18")
        assert "2 note(s) today." in text
        assert "1 note(s) today." not in text
        await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_index", [b"---\ntags: [\n---\nbody\n", b"\xff\xfe\xfd\n"])
async def test_day_index_read_failure_preserves_derived_bytes(raw_index, tmp_path):
    """A damaged derived index must not be destroyed during rebuilding."""
    index = tmp_path / "daily" / "2026-05-18.md"
    index.parent.mkdir(parents=True)
    index.write_bytes(raw_index)
    before = index.read_bytes()

    result = await daily_reindex_step.refresh_day_index(
        SimpleNamespace(workspace_path=tmp_path),
        "2026-05-18",
        "daily",
    )
    assert result["error"].startswith("daily index is unreadable:")
    assert not result["changed"]
    assert not result["created"]
    assert index.read_bytes() == before


@pytest.mark.asyncio
async def test_day_index_rebuild_recovers_and_is_byte_idempotent(tmp_path):
    """Replacing a damaged index permits recovery, and a stable rebuild is byte-idempotent."""
    index = tmp_path / "daily" / "2026-05-18.md"
    index.parent.mkdir(parents=True)
    index.write_bytes(b"\xff\xfe\xfd\n")
    store = SimpleNamespace(workspace_path=tmp_path)

    failed = await daily_reindex_step.refresh_day_index(store, "2026-05-18", "daily")
    assert "error" in failed

    index.write_text("---\nname: 2026-05-18\n---\nuser body\n", encoding="utf-8")
    repaired = await daily_reindex_step.refresh_day_index(store, "2026-05-18", "daily")
    assert "error" not in repaired
    repaired_bytes = index.read_bytes()
    repeated = await daily_reindex_step.refresh_day_index(store, "2026-05-18", "daily")
    assert repeated["changed"] is False
    assert index.read_bytes() == repaired_bytes


@pytest.mark.asyncio
async def test_daily_reindex_surfaces_unreadable_index_as_failed_response(tmp_path):
    """The standalone reindex caller keeps the shared error envelope."""
    index = tmp_path / "daily" / "2026-05-18.md"
    index.parent.mkdir(parents=True)
    before = b"---\ntags: [\n---\nbody\n"
    index.write_bytes(before)

    app_context = ApplicationContext(workspace_dir=str(tmp_path))
    store = LocalFileStore(name="t", embedding_store="", app_context=app_context)
    step = daily_reindex_step.DailyReindexStep(file_store=store, app_context=app_context)
    await step(date="2026-05-18")

    response = step.context.response
    assert response.success is False
    assert response.answer.startswith("Error: daily index is unreadable:")
    assert response.metadata["path"] == "daily/2026-05-18.md"
    assert response.metadata["changed"] is False
    assert index.read_bytes() == before


@pytest.mark.asyncio
async def test_day_index_preserves_user_content_outside_marker():
    """Any user-authored content sitting outside the auto markers is
    preserved verbatim across refreshes."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = LocalFileStore(name="t", embedding_store="")
        await store.start()
        await _seed_note("2026-05-18", "alpha")
        reindex = daily_reindex_step.DailyReindexStep(file_store=store)
        await reindex(date="2026-05-18")

        index_path = Path(tmp) / "daily" / "2026-05-18.md"
        text = index_path.read_text(encoding="utf-8")
        # Append user content AFTER the auto block; it should survive refresh.
        user_block = "\n\n## 我的笔记\nMY HAND-WRITTEN NOTE\n这是我手写的备忘，不该被覆盖\n"
        index_path.write_text(text.rstrip() + user_block, encoding="utf-8")

        await _seed_note("2026-05-18", "beta")
        await reindex(date="2026-05-18")
        after = index_path.read_text(encoding="utf-8")
        assert "MY HAND-WRITTEN NOTE" in after
        assert "这是我手写的备忘" in after
        assert "## 我的笔记" in after
        assert "[[daily/2026-05-18/beta.md]]" in after
        await store.close()


# -- daily_reindex_step -----------------------------------------------------


@pytest.mark.asyncio
async def test_daily_reindex_returns_write_view():
    """daily_reindex returns {date, path, created, notes_count}."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store_with_dailies(
            [
                ("2026-05-18", "alpha", "a body"),
                ("2026-05-18", "beta", "b body"),
            ],
        )
        assert not (Path(tmp) / "daily" / "2026-05-18.md").exists()

        step = daily_reindex_step.DailyReindexStep(file_store=store)
        await step(date="2026-05-18")
        payload = _metadata(step)

        assert set(payload.keys()) == {"date", "path", "created", "notes_count"}
        assert payload["date"] == "2026-05-18"
        assert payload["path"] == "daily/2026-05-18.md"
        assert payload["created"] is True
        assert payload["notes_count"] == 2

        text = _day_index_text(tmp, "2026-05-18")
        assert "[[daily/2026-05-18/alpha.md]]" in text
        assert "[[daily/2026-05-18/beta.md]]" in text
        await store.close()


@pytest.mark.asyncio
async def test_daily_reindex_created_flag_flips_on_rerun():
    """First call creates the index (created=True); re-run reports created=False."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store_with_dailies(
            [("2026-05-18", "alpha", "a")],
        )
        step = daily_reindex_step.DailyReindexStep(file_store=store)

        await step(date="2026-05-18")
        payload_first = _metadata(step)
        assert payload_first["created"] is True

        await step(date="2026-05-18")
        payload_second = _metadata(step)
        assert payload_second["created"] is False
        assert payload_second["notes_count"] == 1
        await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("read_error", [PermissionError(13, "private path"), FileNotFoundError(2, "raced away")])
async def test_day_index_filesystem_read_failure_preserves_original_bytes(read_error, tmp_path):
    """Unreadable or concurrently removed index reads fail closed without rewriting the index."""
    index = tmp_path / "daily" / "2026-05-18.md"
    index.parent.mkdir(parents=True)
    before = b"---\nname: 2026-05-18\n---\nuser-authored details\n"
    index.write_bytes(before)

    with patch("reme.steps.file_io._daily_index.Path.read_text", side_effect=read_error):
        result = await daily_reindex_step.refresh_day_index(
            SimpleNamespace(workspace_path=tmp_path),
            "2026-05-18",
            "daily",
        )

    assert result["error"] == f"daily index is unreadable: {type(read_error).__name__}"
    assert result["created"] is False
    assert result["changed"] is False
    assert index.read_bytes() == before

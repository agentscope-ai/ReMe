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
        await _seed_note("2026-05-17", "outside", name="Outside")
        step = daily_list_step.DailyListStep(file_store=store)
        await step(date="2026-05-18")
        payload = _metadata(step)
        assert set(payload) == {"date", "count", "notes"}
        assert payload["date"] == "2026-05-18"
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
        assert "2 note(s) today." in frontmatter.loads(text)["description"]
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
async def test_day_index_preserves_prose_with_inline_auto_marker(tmp_path):
    """Mentioning the auto marker in prose must not erase the rest of the preface."""
    index = tmp_path / "daily" / "2026-05-18.md"
    index.parent.mkdir(parents=True)
    index.write_text(
        "The comment `<!-- notes:auto -->` starts the generated section.\n\n"
        "Keep this heading and the paragraph below it.\n\n"
        "<!-- notes:auto -->\nStale note\n<!-- /notes:auto -->\n\n"
        "Keep the footer.\n",
        encoding="utf-8",
    )

    result = await daily_reindex_step.refresh_day_index(SimpleNamespace(workspace_path=tmp_path), "2026-05-18", "daily")

    assert result["changed"] is True
    assert frontmatter.loads(index.read_text(encoding="utf-8")).content == (
        "The comment `<!-- notes:auto -->` starts the generated section.\n\n"
        "Keep this heading and the paragraph below it.\n\n"
        "<!-- notes:auto -->\n(none)\n<!-- /notes:auto -->\n\n"
        "Keep the footer."
    )


@pytest.mark.asyncio
async def test_day_index_inline_close_marker_in_note_description_is_idempotent(tmp_path):
    """Genuine note metadata can mention the closing marker without growing the index."""
    note = tmp_path / "daily" / "2026-05-18" / "alpha.md"
    note.parent.mkdir(parents=True)
    note.write_text("---\ndescription: 'Text about <!-- /notes:auto --> and its use'\n---\nNote\n", encoding="utf-8")
    store = SimpleNamespace(workspace_path=tmp_path)
    index = tmp_path / "daily" / "2026-05-18.md"
    assert (await daily_reindex_step.refresh_day_index(store, "2026-05-18", "daily"))["created"] is True
    before = index.read_bytes()

    assert (await daily_reindex_step.refresh_day_index(store, "2026-05-18", "daily"))["changed"] is False
    assert index.read_bytes() == before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "markers",
    [
        "<!-- notes:auto -->\n",  # missing close
        "<!-- /notes:auto -->\n<!-- notes:auto -->\n",  # reversed
        "<!-- notes:auto -->\n<!-- notes:auto -->\n<!-- /notes:auto -->\n",  # ambiguous
        "<!-- notes:auto -->\n<!-- /notes:auto -->\n<!-- /notes:auto -->\n",
    ],
)
async def test_day_index_ambiguous_auto_markers_preserve_index(tmp_path, markers):
    """Do not guess which text to replace if the generated delimiters are ambiguous."""
    index = tmp_path / "daily" / "2026-05-18.md"
    index.parent.mkdir(parents=True)
    index.write_text(f"User preface\n\n{markers}\nUser footer\n", encoding="utf-8")
    before = index.read_bytes()

    result = await daily_reindex_step.refresh_day_index(SimpleNamespace(workspace_path=tmp_path), "2026-05-18", "daily")

    assert not result["changed"]
    assert "notes block markers" in result["error"]
    assert index.read_bytes() == before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("opener", "misleading_closer", "closer"),
    [
        ("```markdown", "```still-in-code", "```"),
        ("~~~markdown", "```", "~~~~"),
        ("  ````markdown", "```", "  `````"),
    ],
)
@pytest.mark.parametrize("sample_has_end_marker", [False, True])
@pytest.mark.parametrize("has_real_section", [False, True])
async def test_day_index_ignores_markers_inside_fences(
    tmp_path,
    opener,
    misleading_closer,
    closer,
    sample_has_end_marker,
    has_real_section,
):
    index = tmp_path / "daily" / "2026-05-18.md"
    index.parent.mkdir(parents=True)
    sample = f"{opener}\n{misleading_closer}\n<!-- notes:auto -->\nKeep this code example."
    if sample_has_end_marker:
        sample += "\n<!-- /notes:auto -->"
    preface = f"Intro.\n\n{sample}\n{closer}\n\nKeep this handwritten paragraph."
    footer = "Keep the footer."
    stale = "<!-- notes:auto -->\nStale index\n<!-- /notes:auto -->"
    generated = "<!-- notes:auto -->\n(none)\n<!-- /notes:auto -->"
    if has_real_section:
        body = f"{preface}\n\n{stale}\n\n{footer}"
        expected = f"{preface}\n\n{generated}\n\n{footer}"
    else:
        body = f"{preface}\n\n{footer}"
        expected = f"{body}\n\n{generated}"
    index.write_text(body + "\n", encoding="utf-8")
    store = SimpleNamespace(workspace_path=tmp_path)

    first = await daily_reindex_step.refresh_day_index(store, "2026-05-18", "daily")
    assert first["changed"] is True
    assert frontmatter.loads(index.read_text(encoding="utf-8")).content == expected
    after = index.read_bytes()
    second = await daily_reindex_step.refresh_day_index(store, "2026-05-18", "daily")
    assert second["changed"] is False
    assert index.read_bytes() == after


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("lead", "indent"),
    [("- ", "  "), ("1. ", "   "), ("- 1. ", "     "), ("- Example:\n\n  ", "  ")],
)
@pytest.mark.parametrize("fence", ["```", "~~~"])
@pytest.mark.parametrize("closed", [True, False])
async def test_day_index_handles_fences_in_list_items(tmp_path, lead, indent, fence, closed):
    index = tmp_path / "daily" / "2026-05-18.md"
    index.parent.mkdir(parents=True)
    example = (
        f"{lead}{fence}markdown\n"
        f"{indent}<!-- notes:auto -->\n"
        f"{indent}Keep this example.\n"
        f"{indent}<!-- /notes:auto -->"
    )
    if closed:
        example += f"\n{indent}{fence}"
    preface = f"{example}\n\nKeep this handwritten paragraph."
    body = f"{preface}\n\n<!-- notes:auto -->\nStale index\n<!-- /notes:auto -->\n\nKeep the footer."
    index.write_text(body + "\n", encoding="utf-8")
    store = SimpleNamespace(workspace_path=tmp_path)

    result = await daily_reindex_step.refresh_day_index(store, "2026-05-18", "daily")

    assert "error" not in result
    assert result["changed"] is True
    assert frontmatter.loads(index.read_text(encoding="utf-8")).content == body.replace("Stale index", "(none)")
    after = index.read_bytes()
    result = await daily_reindex_step.refresh_day_index(store, "2026-05-18", "daily")
    assert result["changed"] is False
    assert index.read_bytes() == after


@pytest.mark.asyncio
async def test_day_index_appends_outside_a_list_fence_at_end_of_file(tmp_path):
    index = tmp_path / "daily" / "2026-05-18.md"
    index.parent.mkdir(parents=True)
    body = "- ~~~markdown\n  <!-- notes:auto -->\n  Keep this example."
    index.write_text(body + "\n", encoding="utf-8")
    store = SimpleNamespace(workspace_path=tmp_path)

    result = await daily_reindex_step.refresh_day_index(store, "2026-05-18", "daily")

    assert "error" not in result
    assert frontmatter.loads(index.read_text(encoding="utf-8")).content == (
        f"{body}\n\n<!-- notes:auto -->\n(none)\n<!-- /notes:auto -->"
    )
    after = index.read_bytes()
    result = await daily_reindex_step.refresh_day_index(store, "2026-05-18", "daily")
    assert result["changed"] is False
    assert index.read_bytes() == after


@pytest.mark.asyncio
async def test_day_index_does_not_append_inside_an_unclosed_code_fence(tmp_path):
    index = tmp_path / "daily" / "2026-05-18.md"
    index.parent.mkdir(parents=True)
    before = b"Handwritten intro.\n\n~~~markdown\n<!-- notes:auto -->\nKeep this example.\n<!-- /notes:auto -->\n"
    index.write_bytes(before)

    result = await daily_reindex_step.refresh_day_index(SimpleNamespace(workspace_path=tmp_path), "2026-05-18", "daily")

    assert result["changed"] is False
    assert "unclosed Markdown code fence" in result["error"]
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
        await step(date="2026-05-18")
        assert _metadata(step) == {**payload, "created": False}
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

"""Wikilink parsing, literal retargeting, and scoped inbound lookup."""

# pylint: disable=protected-access

from contextlib import chdir as temp_chdir
import tempfile
import warnings
from pathlib import Path

import pytest

from reme.components.file_store import LocalFileStore
from reme.schema import FileNode
from reme.utils.documents.wikilink_handler import WikilinkHandler

warnings.filterwarnings("ignore", category=DeprecationWarning, module="jieba")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="pkg_resources")


async def _store_with(files: dict[str, str]) -> LocalFileStore:
    """LocalFileStore seeded with (rel → content) files: written to disk
    AND registered in the file_graph with wikilinks parsed from the body.

    Without the parsed links the reverse-index lookup yields nothing and
    retarget becomes a no-op.
    """
    store = LocalFileStore(name="t", embedding_store="")
    await store.start()
    nodes: list[FileNode] = []
    root = Path.cwd()
    for rel, content in files.items():
        abs_path = root / rel
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        abs_path.write_text(content, encoding="utf-8")
        nodes.append(
            FileNode(
                path=rel,
                st_mtime=abs_path.stat().st_mtime,
                links=WikilinkHandler.extract_links(content, rel),
            ),
        )
    if nodes:
        await store.file_graph.upsert_nodes(nodes)
    return store


async def _empty_store() -> LocalFileStore:
    store = LocalFileStore(name="t", embedding_store="")
    await store.start()
    return store


def test_extract_links_preserves_supported_targets_and_anchors():
    text = (
        "[[bare]] [[anchored#section A]] [[aliased|display text]] [[both#sec|disp]]\n"
        "related:: [[a]]\n- related:: [[b]]\n[related:: [[c#section]]]\n"
        "[[x]] [[y#h]] [[daily/2026-06-20/session.md]] [[notes/example.md#L9]] "
        "[[notes/example.md#L9-L10]] [[notes/example.md#L9-L10,L15-L20]]"
    )
    links = WikilinkHandler.extract_links(text, "src.md")
    assert [(link.target_path, link.target_anchor) for link in links] == [
        ("bare", None),
        ("anchored", "section A"),
        ("aliased", None),
        ("both", "sec"),
        ("a", None),
        ("b", None),
        ("c", "section"),
        ("x", None),
        ("y", "h"),
        ("daily/2026-06-20/session.md", None),
        ("notes/example.md", "L9"),
        ("notes/example.md", "L9-L10"),
        ("notes/example.md", "L9-L10,L15-L20"),
    ]
    assert all(link.source_path == "src.md" for link in links)
    assert all(set(link.model_dump()) == {"source_path", "target_path", "target_anchor"} for link in links)


def test_extract_links_ignores_non_wikilink_text():
    assert WikilinkHandler.extract_links("no link here :: foo", "src.md") == []
    assert WikilinkHandler.extract_links("plain text without brackets", "src.md") == []
    assert WikilinkHandler.extract_links("", "src.md") == []


@pytest.mark.asyncio
async def test_retarget_preserves_link_suffixes_and_surrounding_text():
    """Rewrite exact targets while preserving aliases, anchors, embeds and literal text."""
    before = (
        "See [[topics/Alice.md]] and [[topics/Bob.md]].\n"
        "Keep [[Alice]] and [[topics/Alice]] literal.\n"
        "Anchor [[topics/Alice.md#intro]].\n"
        "Alias [[topics/Alice.md|Alice the Architect]].\n"
        "Both [[topics/Alice.md#bio|her bio]].\n"
        "Embed ![[topics/Alice.md]].\n"
        "colleague:: [[topics/Alice.md]]\n"
        "She is the [负责:: [[topics/Alice.md]]] for the migration.\n"
    )
    expected = (
        "See [[people/Alice.md]] and [[topics/Bob.md]].\n"
        "Keep [[Alice]] and [[topics/Alice]] literal.\n"
        "Anchor [[people/Alice.md#intro]].\n"
        "Alias [[people/Alice.md|Alice the Architect]].\n"
        "Both [[people/Alice.md#bio|her bio]].\n"
        "Embed ![[people/Alice.md]].\n"
        "colleague:: [[people/Alice.md]]\n"
        "She is the [负责:: [[people/Alice.md]]] for the migration.\n"
    )
    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _store_with({"note.md": before, "people/Alice.md": "# Alice"})
        payload = await WikilinkHandler.retarget_links(store, src="topics/Alice.md", dst="people/Alice.md")
        assert "error" not in payload
        assert payload["links_changed"] == 7
        assert payload["files_touched"] == 1
        assert (Path(tmp) / "note.md").read_text(encoding="utf-8") == expected
        await store.close()


def test_markdown_links_are_ignored():
    """Only double-bracket wikilinks create graph edges or get rewritten."""
    markdown_links = (
        "[label](../wiki/example.md) "
        "[label](../wiki/example.md#section) "
        "[label](../wiki/example.md#L9-L10,L15-L20)"
    )
    original = f"{markdown_links} [[wiki/example.md#L9]]"

    rewritten, count = WikilinkHandler.scan_and_rewrite(
        original,
        old="wiki/example.md",
        new="archive/example.md",
    )

    assert [(link.target_path, link.target_anchor) for link in WikilinkHandler.extract_links(original, "note.md")] == [
        ("wiki/example.md", "L9"),
    ]
    assert count == 1
    assert rewritten == f"{markdown_links} [[archive/example.md#L9]]"


@pytest.mark.asyncio
async def test_retarget_multiple_files_aggregate_counts():
    """links_changed sums across files; by_file lists per-file counts."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _store_with(
            {
                "a.md": "[[topics/Alice.md]] then [[topics/Alice.md]]",
                "sub/b.md": "[[topics/Alice.md]] and [[topics/Bob.md]]",
            },
        )
        payload = await WikilinkHandler.retarget_links(store, src="topics/Alice.md", dst="people/Alice.md")
        assert payload["links_changed"] == 3
        assert payload["files_touched"] == 2
        by_file = {row["path"]: row["count"] for row in payload["by_file"]}
        assert by_file == {"a.md": 2, "sub/b.md": 1}
        await store.close()


@pytest.mark.asyncio
async def test_retarget_dry_run_does_not_write():
    """dry_run=True reports counts but leaves files on disk unchanged."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        root = Path(tmp)
        original = "See [[topics/Alice.md]]."
        store = await _store_with({"note.md": original})
        payload = await WikilinkHandler.retarget_links(
            store,
            src="topics/Alice.md",
            dst="people/Alice.md",
            dry_run=True,
        )
        assert payload["dry_run"] is True
        assert payload["links_changed"] == 1
        assert payload["files_touched"] == 1
        assert (root / "note.md").read_text(encoding="utf-8") == original
        await store.close()


@pytest.mark.asyncio
async def test_retarget_write_guard_vetoes_files_absent_from_dry_run():
    """The write guard is enforced in the real pass, not just the dry run.

    A stale graph candidate whose content has no matching link at dry-run
    time is omitted from ``by_file`` and never permission-checked by a
    caller inspecting only that report. When the file gains a matching link
    before the real pass (concurrent save, lagging graph backend), the
    guard attached to ``retarget_links`` must still veto the rewrite before
    anything is written.
    """

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        root = Path(tmp)
        note_body = "target\n"
        # Register the edge (index knows about the reference), then edit the
        # file on disk so the link is gone — an index lagging a direct edit.
        outside_body = "See [[topics/Alice.md]]\n"
        store = await _store_with({"topics/Alice.md": note_body, "outside/note.md": outside_body})
        stale_body = "No current reference.\n"
        outside_abs = root / "outside/note.md"
        outside_abs.write_text(stale_body, encoding="utf-8")

        def guard_outside(rel: str) -> str | None:
            return None if rel == "topics/Alice.md" else f"no permission to retarget links in {rel}"

        dry = await WikilinkHandler.retarget_links(
            store,
            src="topics/Alice.md",
            dst="people/Alice.md",
            dry_run=True,
            write_guard=guard_outside,
        )
        assert "error" not in dry
        assert dry["files_touched"] == 0  # stale candidate: no matching link yet

        # An editor saves a matching link between the two passes.
        saved_body = "See [[topics/Alice.md]]\n"
        outside_abs.write_text(saved_body, encoding="utf-8")

        real = await WikilinkHandler.retarget_links(
            store,
            src="topics/Alice.md",
            dst="people/Alice.md",
            write_guard=guard_outside,
        )
        assert real["error"] == "no permission to retarget links in outside/note.md"
        assert real["retarget_blocked_path"] == "outside/note.md"
        assert outside_abs.read_text(encoding="utf-8") == saved_body  # untouched
        await store.close()


@pytest.mark.asyncio
async def test_retarget_scope_limits_sweep():
    """Files outside `scope` are not visited even if they contain matches."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        root = Path(tmp)
        store = await _store_with(
            {
                "in_scope/note.md": "See [[topics/Alice.md]].",
                "outside/note.md": "Also [[topics/Alice.md]].",
            },
        )
        payload = await WikilinkHandler.retarget_links(
            store,
            src="topics/Alice.md",
            dst="people/Alice.md",
            scope="in_scope",
        )
        assert payload["links_changed"] == 1
        assert payload["files_touched"] == 1
        in_body = (root / "in_scope/note.md").read_text(encoding="utf-8")
        out_body = (root / "outside/note.md").read_text(encoding="utf-8")
        assert "[[people/Alice.md]]" in in_body
        assert "[[topics/Alice.md]]" in out_body  # untouched
        await store.close()


@pytest.mark.asyncio
async def test_retarget_src_eq_dst_is_noop():
    """src == dst: no scan needed, returns zero counts."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _store_with({"note.md": "See [[topics/Alice.md]]."})
        payload = await WikilinkHandler.retarget_links(store, src="topics/Alice.md", dst="topics/Alice.md")
        assert payload["links_changed"] == 0
        assert payload["files_touched"] == 0
        await store.close()


@pytest.mark.asyncio
async def test_retarget_empty_src_or_dst_errors():
    """Empty src or dst produces an error payload."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _empty_store()
        for kwargs in ({"src": "", "dst": "people/Alice.md"}, {"src": "topics/Alice.md", "dst": ""}):
            payload = await WikilinkHandler.retarget_links(store, **kwargs)
            assert "error" in payload, f"expected error for {kwargs}"
        await store.close()


@pytest.mark.asyncio
async def test_retarget_dst_with_forbidden_chars_errors():
    """``dst`` containing ``[ ] # |`` or newline lands as an error payload."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _empty_store()
        for bad in ["people/Alice#anchor", "people/Alice|alias", "p/[A].md", "p/A]]"]:
            payload = await WikilinkHandler.retarget_links(store, src="topics/Alice.md", dst=bad)
            assert "error" in payload, f"expected error for dst={bad!r}, got {payload}"
        await store.close()


@pytest.mark.asyncio
async def test_retarget_absolute_path_rejected():
    """Absolute paths in src or dst are rejected (must be relative to the workspace)."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _empty_store()
        for kwargs in (
            {"src": "/abs/old.md", "dst": "people/Alice.md"},
            {"src": "topics/Alice.md", "dst": "/abs/new.md"},
        ):
            payload = await WikilinkHandler.retarget_links(store, **kwargs)
            assert "error" in payload, f"expected error for {kwargs}"
        await store.close()


@pytest.mark.asyncio
async def test_find_inbound_counts_references():
    """find_inbound reports per-file counts and excludes self-references."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _store_with(
            {
                "a.md": "[[topics/Alice.md]] and [[topics/Alice.md]] again",
                "b.md": "see [[topics/Alice.md]]",
                "topics/Alice.md": "self-ref [[topics/Alice.md]] should not count",
            },
        )
        payload = await WikilinkHandler.find_inbound(store, target="topics/Alice.md")
        assert payload["files_touched"] == 2
        assert payload["links_total"] == 3
        by_file = {row["path"]: row["count"] for row in payload["by_file"]}
        assert by_file == {"a.md": 2, "b.md": 1}
        await store.close()

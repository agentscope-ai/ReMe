"""Focused tests for the standalone automatic tagging Step."""

# pylint: disable=missing-function-docstring

from pathlib import Path
from unittest.mock import AsyncMock

import frontmatter
import pytest

from reme.components.agent_wrapper import BaseAgentWrapper
from reme.components.file_store import LocalFileStore
from reme.core.context import RuntimeContext
from reme.components.tag_index import LocalTagIndex
from reme.schema import FileNode, Response
from reme.steps.evolve.auto_tag import AutoTagStep
from reme.steps.file_io.frontmatter_read import FrontmatterReadStep
from reme.steps.index.list_tags import ListTagsStep


class _TaggingWrapper(BaseAgentWrapper):
    def __init__(
        self,
        workspace: Path,
        *,
        fail_name: str = "",
        tag_key: str = "memory_tags",
        tags: list[object] | None = None,
    ) -> None:
        super().__init__(name="tagger")
        self.workspace = workspace
        self.fail_name = fail_name
        self.tag_key = tag_key
        self.tags = ["宁德时代", "黄金"] if tags is None else tags
        self.calls: list[tuple[str, dict]] = []

    async def reply(self, inputs, **kwargs) -> dict:
        text = str(inputs)
        self.calls.append((text, kwargs))
        path = kwargs["injected_job_kwargs"]["_allowed_paths"][0]
        if Path(path).name == self.fail_name:
            raise RuntimeError("tagging failed")
        target = self.workspace / path
        post = frontmatter.loads(target.read_text(encoding="utf-8"))
        post.metadata[self.tag_key] = self.tags
        target.write_text(frontmatter.dumps(post), encoding="utf-8")
        return {"result": f"tagged {path}", "status": "completed"}


def _write_note(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("---\nname: note\ndescription: useful note\n---\nbody\n", encoding="utf-8")


def _file_store(*, name: str = "default", **tag_index_kwargs) -> LocalFileStore:
    store = LocalFileStore(name=name, embedding_store="", tag_index="")
    store.tag_index = LocalTagIndex(**tag_index_kwargs)
    return store


@pytest.mark.parametrize("language,scope", [("en", "only on the target file"), ("zh", "只能用于目标文件")])
@pytest.mark.asyncio
async def test_auto_tag_directs_workspace_tag_lookup_to_list_tags(tmp_path, monkeypatch, language, scope):
    monkeypatch.chdir(tmp_path)
    target_path = "daily/target.md"
    other_path = "digest/other.md"
    _write_note(tmp_path / target_path)
    other = tmp_path / other_path
    other.parent.mkdir()
    other.write_text("---\nmemory_tags: [ReMe]\n---\nOther note\n", encoding="utf-8")
    store = _file_store()
    await store.tag_index.rebuild(
        [FileNode(path=other_path, st_mtime=other.stat().st_mtime, front_matter={"memory_tags": ["ReMe"]})],
    )
    wrapper = _TaggingWrapper(tmp_path)
    step = AutoTagStep(language=language, agent_wrapper=wrapper, file_store=store)

    await step(RuntimeContext(changes=[{"change": "added", "path": target_path}]))

    _, call = wrapper.calls[0]
    assert scope in call["system_prompt"]
    assert "`list_tags`" in call["system_prompt"]
    assert "list_tags" in call["job_tools"]
    tool_context = {**call["injected_job_kwargs"], "file_store": store}
    tags = await ListTagsStep()(**tool_context)
    assert tags.answer["items"] == [("reme", 1)]
    read_context = RuntimeContext(path=other_path, **tool_context)
    await FrontmatterReadStep()(read_context)
    assert read_context.response.success is False
    assert read_context.response.metadata["error"] == "no permission to access this file"


@pytest.mark.asyncio
async def test_auto_tag_reports_missing_agent_write_without_inventing_empty_tags(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    note = tmp_path / "memory/note.md"
    _write_note(note)
    original = note.read_bytes()
    wrapper = _TaggingWrapper(tmp_path)
    monkeypatch.setattr(wrapper, "reply", AsyncMock(return_value={"result": "", "status": "completed"}))
    step = AutoTagStep(agent_wrapper=wrapper, file_store=_file_store())

    response = await step(RuntimeContext(changes=[{"change": "added", "path": "memory/note.md"}]))

    assert response.metadata["auto_tag"]["failed"] == 1
    assert response.metadata["auto_tag"]["succeeded"] == 0
    assert "did not write" in response.metadata["auto_tag"]["results"][0]["error"]
    assert note.read_bytes() == original


@pytest.mark.asyncio
async def test_auto_tag_accepts_explicitly_written_empty_tags(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    note = tmp_path / "memory/note.md"
    _write_note(note)
    wrapper = _TaggingWrapper(tmp_path, tags=[])
    step = AutoTagStep(agent_wrapper=wrapper, file_store=_file_store())

    response = await step(RuntimeContext(changes=[{"change": "added", "path": "memory/note.md"}]))

    assert response.metadata["auto_tag"]["succeeded"] == 1
    assert response.metadata["auto_tag"]["failed"] == 0
    assert frontmatter.loads(note.read_text(encoding="utf-8")).metadata["memory_tags"] == []


@pytest.mark.asyncio
async def test_auto_tag_handles_noop_invalid_changes_and_no_tag_index(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    wrapper = _TaggingWrapper(tmp_path)

    context = RuntimeContext(changes=[])
    context.response.answer = "Skipped: no messages"
    response = await AutoTagStep(agent_wrapper=wrapper)(context)
    assert response.success is True
    assert response.answer == "Skipped: no messages"
    assert response.metadata["auto_tag"]["processed"] == 0

    response = await AutoTagStep(agent_wrapper=wrapper)(
        RuntimeContext(changes="daily/note.md"),
    )
    assert response.success is False
    assert response.answer == "AutoTagStep requires changes: list[dict]"

    note = tmp_path / "daily/2026-09-09/note.md"
    _write_note(note)
    change = RuntimeContext(changes=[{"change": "added", "path": "daily/2026-09-09/note.md"}])
    response = await AutoTagStep(agent_wrapper=wrapper, file_store=LocalFileStore(embedding_store="", tag_index=""))(
        change,
    )

    assert response.success is True
    assert response.answer == "Tagged 0 file(s); 1 failed"
    assert not wrapper.calls
    assert "memory_tags" not in frontmatter.loads(note.read_text(encoding="utf-8")).metadata
    assert response.metadata["auto_tag"]["results"][0]["error"] == "tag index is not configured"


@pytest.mark.asyncio
async def test_auto_tag_filters_paths_and_continues_after_one_file_fails(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    first = tmp_path / "daily/2026-09-09/first.md"
    failed = tmp_path / "daily/2026-09-09/failed.md"
    _write_note(first)
    _write_note(failed)
    (tmp_path / "daily/2026-09-09/notes").mkdir()
    (tmp_path / "daily/2026-09-09/plain.txt").write_text("text", encoding="utf-8")

    wrapper = _TaggingWrapper(tmp_path, fail_name="failed.md")
    step = AutoTagStep(agent_wrapper=wrapper, file_store=_file_store())
    context = RuntimeContext(
        changes=[
            {"change": "modified", "path": "daily/2026-09-09/failed.md"},
            {"change": "added", "path": "daily/2026-09-09/notes"},
            {"change": "added", "path": "daily/2026-09-09/plain.txt"},
            {"change": "modified", "path": "daily/2026-09-09/first.md"},
            {"change": "added", "path": "daily/2026-09-09/first.md"},
            {"change": "deleted", "path": "daily/2026-09-09/deleted.md"},
        ],
    )
    context.response.answer = "Generated report"

    response = await step(context)

    assert response.success is True
    assert response.answer == "Generated report"
    assert [call[1]["injected_job_kwargs"] for call in wrapper.calls] == [
        {
            "file_store": "default",
            "_allowed_paths": ["daily/2026-09-09/failed.md"],
            "_allowed_frontmatter_keys": ["memory_tags"],
        },
        {
            "file_store": "default",
            "_allowed_paths": ["daily/2026-09-09/first.md"],
            "_allowed_frontmatter_keys": ["memory_tags"],
        },
    ]
    assert all(
        call[1]["job_tools"] == ["read", "list_tags", "frontmatter_read", "frontmatter_update"]
        for call in wrapper.calls
    )
    assert frontmatter.loads(first.read_text(encoding="utf-8")).metadata["memory_tags"] == ["宁德时代", "黄金"]
    assert "memory_tags" not in frontmatter.loads(failed.read_text(encoding="utf-8")).metadata
    assert response.metadata["auto_tag"]["processed"] == 2
    assert response.metadata["auto_tag"]["succeeded"] == 1
    assert response.metadata["auto_tag"]["failed"] == 1
    assert response.metadata["auto_tag"]["ignored"] == [
        {"path": "daily/2026-09-09/notes", "reason": "not a file"},
        {"path": "daily/2026-09-09/plain.txt", "reason": "not a Markdown file"},
        {"path": "daily/2026-09-09/deleted.md", "reason": "unsupported change: deleted"},
    ]
    assert response.metadata["auto_tag"]["results"] == [
        {
            "change": "modified",
            "path": "daily/2026-09-09/failed.md",
            "success": False,
            "error": "tagging failed",
        },
        {
            "change": "added",
            "path": "daily/2026-09-09/first.md",
            "success": True,
            "summary": "tagged daily/2026-09-09/first.md",
        },
    ]


@pytest.mark.asyncio
async def test_auto_tag_uses_configured_key_and_normalizes_agent_output(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    note = tmp_path / "memory/note.md"
    _write_note(note)
    wrapper = _TaggingWrapper(
        tmp_path,
        tag_key="keywords",
        tags=["OpenAI", "openai", "Sam   Altman", "++", 100, "宁德时代", "黄金"],
    )
    store = _file_store(name="archive", tag_key="keywords", max_tags_per_file=2, max_tag_length=8)
    step = AutoTagStep(agent_wrapper=wrapper, file_store=store)

    async def update_frontmatter(name, /, **kwargs):
        assert name == "frontmatter_update"
        assert kwargs["_allowed_frontmatter_keys"] == ["keywords"]
        assert kwargs["file_store"] == "archive"
        post = frontmatter.loads(note.read_text(encoding="utf-8"))
        post.metadata.update(kwargs["metadata"])
        note.write_text(frontmatter.dumps(post), encoding="utf-8")
        return Response(answer="updated")

    monkeypatch.setattr(step, "run_job", update_frontmatter)

    context = RuntimeContext(changes=[{"change": "modified", "path": "memory/note.md"}])
    context.response.answer = "Created memory/note.md"
    response = await step(context)

    assert response.success is True
    assert response.answer == "Created memory/note.md"
    assert frontmatter.loads(note.read_text(encoding="utf-8")).metadata["keywords"] == [
        "OpenAI",
        "宁德时代",
    ]
    assert wrapper.calls[0][1]["injected_job_kwargs"]["file_store"] == "archive"

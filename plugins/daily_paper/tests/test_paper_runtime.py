"""Exercise the installed paper profile with isolated feed and model boundaries."""

import asyncio
from contextlib import AsyncExitStack
from io import BytesIO
import re
from threading import Event
from unittest.mock import AsyncMock

import pytest
from pypdf import PdfWriter
from reme_daily_paper.feed import Paper, PaperFeedStep
from reme_daily_paper.reader import ReadPaperStep

from reme.components.proactive.runtime.proactive import ProactiveAgentRuntime
from reme.config import resolve_app_config
from reme.core.application import Application
from reme.schema import StreamChunk


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", ["daily-paper", "live"])
async def test_feed_to_daily_record_and_restart(tmp_path, monkeypatch, profile):
    """Run initial collection, a real scheduled turn, deduplication and a source update."""
    entry = {"paper": {"id": "2611.12345", "title": "Memory", "summary": "Initial evidence"}}
    fetched = Event()

    def fetch_papers(_step):
        fetched.set()
        return [Paper.from_feed(entry)]

    monkeypatch.setattr(PaperFeedStep, "fetch_papers", fetch_papers)
    workspace = tmp_path / "workspace"
    for attempt in range(3):
        fetched.clear()
        if attempt == 2:
            entry["paper"]["summary"] = "Corrected evidence"
        config = resolve_app_config(config=profile, workspace_dir=str(workspace), log_config=False)
        app = Application(**config)
        ctx = app.context
        wrapper = ctx.components["agent_wrapper"]["default"]
        monkeypatch.setattr(wrapper, "create_session", AsyncMock(return_value=f"test-{attempt}"))
        monkeypatch.setattr(wrapper, "release_session", AsyncMock())
        monkeypatch.setattr(wrapper, "get_tool_calls", AsyncMock(return_value=[]))

        async def generate(query, **options):
            assert "papers.jsonl" in query and "长期记忆" in query
            review, record = options["skills"]
            assert "read_paper" in review["content"] and review["name"] == "paper-review-paper"
            assert options["job_tools"] == ["read_paper"]
            (relative,) = set(re.findall(r"daily/[0-9-]+/paper_[0-9_]+\.md", record["content"]))
            target = workspace / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(
                "---\nreminder_priority: P2\nreminder_message: 推荐阅读\n---\n2611.12345\n",
                encoding="utf-8",
            )
            yield StreamChunk(
                chunk_type="reply_end",
                status="completed",
                chunk={
                    "session_id": options["resume"],
                    "result": "Recorded",
                    "structured_output": None,
                    "usage": None,
                    "status": "completed",
                    "error": None,
                    "raw": {},
                },
            )

        monkeypatch.setattr(wrapper, "reply_stream", generate)
        runtime = ctx.components["agent_runtime"]["paper"]
        manager = ctx.components["agent_manager"]["default"]
        async with AsyncExitStack() as stack:
            await stack.enter_async_context(ctx.components["agent_runtime"]["Remy"])
            await stack.enter_async_context(runtime)
            await stack.enter_async_context(manager)
            await stack.enter_async_context(ctx.jobs["run_proactive_agent"])
            await stack.enter_async_context(ctx.jobs["paper_feed"])
            assert await asyncio.to_thread(fetched.wait, 5)
            # The repeated poll waits for the initial collection to release the source lock.
            collector = PaperFeedStep(
                app_context=ctx,
                agent_manager=manager,
                connector_job="paper_feed",
                runtime_names=["paper"],
            )
            assert (await collector()).answer == {"skipped": "no_new_data"}
            assert (await runtime.inbox.snapshot())["pending_count"] == int(attempt != 1)
            if attempt != 1:
                await stack.enter_async_context(ctx.jobs["agent_manager_loop"])
                async with asyncio.timeout(8):
                    while not runtime.last_completed_at or runtime.worker is not None:
                        await asyncio.sleep(0.02)
                assert (await runtime.inbox.snapshot())["pending_count"] == 0
                assert len(await runtime.outbox.entries()) == (1 if attempt == 0 else 2)
            if profile == "live":
                await stack.enter_async_context(ctx.jobs["list_paper_records"])
                orphan = runtime.daily_directory / "2026-01-01" / "paper_000000.md"
                orphan.parent.mkdir(parents=True, exist_ok=True)
                orphan.write_text("uncommitted draft", encoding="utf-8")
                response = await app.run_job("list_paper_records", limit=1)
                assert response.success
                page = response.answer
                assert len(page["records"]) == 1 and page["records"][0]["markdown"] == "2611.12345"
                assert page["records"][0]["priority"] == "P2"
                assert bool(page["next_cursor"]) == (attempt == 2)
                if page["next_cursor"]:
                    older = await app.run_job("list_paper_records", before=page["next_cursor"])
                    assert older.answer["records"][0]["id"] < page["records"][0]["id"]
                    assert older.answer["next_cursor"] is None
                assert not (await app.run_job("list_paper_records", path="../other")).success
                orphan.unlink()
        assert len(list(workspace.glob("daily/*/paper_*.md"))) == (1 if attempt < 2 else 2)
    assert len(list(workspace.glob("resource/hf_papers/*/*/papers.jsonl"))) == 2


def test_reader_preserves_page_numbers_and_bounds():
    """Reading the final pages keeps their original numbering."""
    writer = PdfWriter()
    for _ in range(5):
        writer.add_blank_page(width=100, height=100)
    buffer = BytesIO()
    writer.write(buffer)
    result = ReadPaperStep.read_pages(buffer.getvalue(), 4)
    assert result["total_pages"] == 5
    assert [item["page"] for item in result["pages"]] == [4, 5]
    with pytest.raises(ValueError, match="page count"):
        ReadPaperStep.read_pages(buffer.getvalue(), 6)


def test_skill_templates_are_application_local(tmp_path):
    """Enabling a package contributes its YAML only to that application's runtimes."""
    config = resolve_app_config(config="daily-paper", workspace_dir=str(tmp_path), log_config=False)
    enabled = Application(**config)
    disabled = Application(**{**config, "plugins": []})
    assert disabled.context.components["agent_runtime"]["paper"].get_skills()[0] == {"name": "paper-review"}
    (skill_dir,) = enabled.context.plugin_skill_dirs
    enabled.context.plugin_skill_dirs = (skill_dir, skill_dir)
    with pytest.raises(ValueError, match="Ambiguous skill 'paper-review'"):
        ProactiveAgentRuntime(
            name="duplicate",
            agent_type="event",
            skills=["paper-review"],
            app_context=enabled.context,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("args", [{"arxiv_id": "../outside"}, {"arxiv_id": "2611.12345", "start_page": 0}])
async def test_reader_validates_before_downloading(args):
    """Inputs cannot redirect the tool to other resources."""
    with pytest.raises(ValueError):
        await ReadPaperStep()(**args)

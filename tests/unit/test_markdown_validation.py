"""Shared parser checks and the framework's validation-before-consumption guarantee."""

# pylint: disable=missing-function-docstring,protected-access,redefined-outer-name

import pytest

from reme.utils.files.workspace_files import WorkspaceFiles
from reme.utils.documents.markdown_validation import MarkdownRun, parse_markdown
from .proactive_helpers import running_system, runtime_config, queue_event
from .test_memory_dream import reply_end
from .test_proactive_agent import prepare_round, install_round, SKIP


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def topic(path, body="Current, useful memory.", description="Useful topic"):
    write(path, f'---\nname: "{path.stem}"\ndescription: "{description}"\n---\n{body}\n')


@pytest.mark.parametrize(
    "text",
    [
        "No header",
        "---\nname: other\ndescription: useful\n---\nBody",
        '---\nname: topic\ndescription: ""\n---\nBody',
        "---\nname: topic\ndescription: useful\n---\n",
        "---\nname: [broken\n---\nBody",
    ],
)
def test_invalid_topic_returns_actionable_errors(tmp_path, text):
    root = tmp_path / "digest/personal"
    run = MarkdownRun(WorkspaceFiles(tmp_path), root, profile="digest")
    write(root / "topic.md", text)
    report = run.check()
    assert not report["valid"] and report["errors"][0]["path"] == "digest/personal/topic.md"
    topic(root / "topic.md")
    assert run.check()["valid"]


def test_links_and_deletions_are_checked_without_changing_files(tmp_path):
    root = tmp_path / "digest/personal"
    old, kept = root / "old.md", root / "kept.md"
    topic(old)
    topic(kept, "[old](old.md)")
    run = MarkdownRun(WorkspaceFiles(tmp_path), root, profile="digest", link_root=root.parent)
    old.unlink()
    assert not run.check()["valid"]
    topic(kept, "New memory. ` [not a link](missing.md) `")
    report = run.check()
    assert report["valid"] and report["deleted_paths"] == ["digest/personal/old.md"]


@pytest.mark.parametrize("profile", ["digest", "record"])
def test_parent_relative_links_resolve_inside_the_workspace(tmp_path, profile):
    topic(tmp_path / "digest/wiki/related topic.md")
    write(tmp_path / "resource/source.md", "Original evidence")
    root = tmp_path / ("digest/personal" if profile == "digest" else "daily/2026-12-07")
    path = root / "topic.md"
    body = "[Related](../../digest/wiki/related%20topic.md#section)"
    if profile == "digest":
        body += "\n[Sibling category](../wiki/related%20topic.md)"
        topic(path, body)
    else:
        body += "\n[Source](../../resource/source.md)"
        write(path, '---\nreminder_priority: skip\nreminder_message: ""\n---\n' + body)
    run = MarkdownRun(WorkspaceFiles(tmp_path), root, profile=profile, record_path=path)
    assert run.check()["valid"]


@pytest.mark.parametrize("exists", [False, True])
@pytest.mark.parametrize("resource_dir", ["resource", "captures/raw"])
def test_long_term_memory_rejects_temporary_sources_even_before_expiry(tmp_path, exists, resource_dir):
    root = tmp_path / "digest/personal"
    source = tmp_path / resource_dir / "2026-12-01/batch/dialogue.md"
    if exists:
        write(source, "Temporary source")
    topic(root / "topic.md", f"[Evidence](../../{resource_dir}/2026-12-01/batch/dialogue.md)")
    run = MarkdownRun(WorkspaceFiles(tmp_path), root, profile="digest", resource_root=tmp_path / resource_dir)
    report = run.check()
    assert not report["valid"] and "temporary resources" in report["errors"][0]["message"]


@pytest.mark.parametrize("profile", ["digest", "record"])
def test_persistent_memory_and_record_links_survive_resource_cleanup(tmp_path, profile):
    from datetime import date
    from reme.schema.resource_cleanup import ResourceCleanupPolicy
    from reme.utils.files.resource_cleanup import ResourceCleanup

    root = tmp_path / ("digest/personal" if profile == "digest" else "daily/2026-12-07")
    source = tmp_path / "resource/codex_dialogue/2026-12-01/batch/dialogue.md"
    write(source, "Use isolated workspaces for tests.")
    path = root / "testing.md"
    if profile == "digest":
        topic(root / "related.md")
        topic(path, "Use isolated workspaces for tests. [Related](related.md)\nSource: Codex, 2026-12-01, session abc.")
    else:
        write(tmp_path / "daily/2026-12-01/previous.md", "Previously verified facts.")
        write(path, '---\nreminder_priority: skip\nreminder_message: ""\n---\n[History](../2026-12-01/previous.md)')
    files = WorkspaceFiles(tmp_path)
    run = MarkdownRun(files, root, profile=profile, record_path=path)
    assert run.check()["valid"]
    ResourceCleanup(
        files,
        files.path("resource"),
        files.path("reme_agents"),
        date(2026, 12, 7),
        ResourceCleanupPolicy(),
    ).run()
    assert not source.exists() and run.check()["valid"]


@pytest.mark.parametrize("target", ["../../../outside.md", "/outside.md", "%2Foutside.md", "%5Coutside.md"])
def test_relative_link_resolution_rejects_workspace_escapes(tmp_path, target):
    root = tmp_path / "digest/personal"
    topic(root / "topic.md", f"[Invalid]({target})")
    assert not MarkdownRun(WorkspaceFiles(tmp_path), root, profile="digest").check()["valid"]


def test_relative_links_reject_symlink_targets(tmp_path):
    root = tmp_path / "digest/personal"
    topic(tmp_path / "digest/wiki/related.md")
    (tmp_path / "digest/alias").symlink_to(tmp_path / "digest/wiki", target_is_directory=True)
    topic(root / "topic.md", "[Alias](../alias/related.md)")
    assert not MarkdownRun(WorkspaceFiles(tmp_path), root, profile="digest").check()["valid"]


def test_frontmatter_preserves_indented_separators_and_rejects_duplicate_keys():
    metadata, body = parse_markdown("---\nname: topic\ndescription: |\n  ---\n  Useful topic\n---\nBody")
    assert metadata["description"] == "---\nUseful topic" and body == "Body"
    with pytest.raises(ValueError, match="duplicate keys"):
        parse_markdown("---\nname: topic\nname: other\n---\nBody")


@pytest.mark.parametrize("prefix", [" \t\n", "\ufeff \r\n\t\r\n"])
@pytest.mark.asyncio
async def test_record_with_whitespace_blank_lines_passes_read_and_commit(tmp_path, monkeypatch, prefix):
    async with running_system(tmp_path, runtimes=[runtime_config("auto_memory")]) as (manager, context, wrapper):
        await queue_event(manager)
        runtime, record = await prepare_round(manager, context, monkeypatch)
        content = prefix + SKIP
        install_round(wrapper, runtime, record, monkeypatch, text=content)
        result = await context.jobs["run_proactive_agent"](agent_name="monitor")
        assert result.success, result.answer
        assert not await runtime.inbox.pending_ids()
        assert record.read_text() == content.replace("\r\n", "\n")
        assert (await runtime.inbox.receipts())[-1].metadata["markdown_check"]["valid"]


def test_other_categories_report_warnings_without_blocking_the_bound_category(tmp_path):
    root = tmp_path / "digest/personal"
    old = root / "old.md"
    topic(old)
    topic(root.parent / "wiki/related.md", "[Old](../personal/old.md)\n[Nonportable](/outside.md)")
    run = MarkdownRun(WorkspaceFiles(tmp_path), root, profile="digest", link_root=root.parent)
    old.unlink()
    report = run.check()
    assert report["valid"] and report["warnings"]
    assert all(warning["path"] == "digest/wiki/related.md" for warning in report["warnings"])


def test_record_profile_allows_empty_body_but_requires_valid_reminder(tmp_path):
    path = tmp_path / "daily/2026-12-07/record.md"
    run = MarkdownRun(WorkspaceFiles(tmp_path), path.parent, profile="record", record_path=path)
    assert not run.check()["valid"]
    write(path, '---\nreminder_priority: skip\nreminder_message: ""\n---\n')
    assert run.check()["valid"]
    write(path, '---\nreminder_priority: P1\nreminder_message: ""\n---\n')
    assert not run.check()["valid"]


@pytest.mark.parametrize("exists", [False, True])
@pytest.mark.parametrize(
    "body",
    [
        "[Source](../../resource/dialogue/source.md)",
        "![Evidence](../../resource/dialogue/source.md)",
        "[Source][original]\n\n[original]: ../../resource/dialogue/source.md",
        "[Source](../../%72esource/dialogue/source.md#evidence)",
        '<a href="../../resource/dialogue/source.md">Source</a>',
        '<img src="../../resource/dialogue/source.md">',
    ],
)
def test_digest_rejects_temporary_resource_links_even_when_they_exist(tmp_path, exists, body):
    root = tmp_path / "digest/wiki"
    source = tmp_path / "resource/dialogue/source.md"
    if exists:
        write(source, "Temporary evidence")
    topic(root / "topic.md", body)
    run = MarkdownRun(WorkspaceFiles(tmp_path), root, profile="digest")
    report = run.check()
    assert not report["valid"]
    assert any("temporary resource" in error["message"] for error in report["errors"])
    # A failed run cannot establish invalid references as an accepted baseline.
    assert not MarkdownRun(WorkspaceFiles(tmp_path), root, profile="digest").check()["valid"]


def test_digest_rejects_source_metadata_and_custom_temporary_directory(tmp_path):
    root = tmp_path / "knowledge/wiki"
    source = tmp_path / "incoming/temporary/source.md"
    write(source, "Temporary evidence")
    path = root / "topic.md"
    write(
        path,
        "---\nname: topic\ndescription: Useful\nsources:\n"
        "- ../../incoming/temporary/source.md\n---\nEvidence retained here.\n",
    )
    run = MarkdownRun(WorkspaceFiles(tmp_path), root, profile="digest", resource_root=tmp_path / "incoming/temporary")
    assert not run.check()["valid"]
    assert "temporary resource" in run.check()["errors"][0]["message"]


def test_digest_accepts_durable_sources_and_ignores_resource_examples_in_code(tmp_path):
    root = tmp_path / "digest/wiki"
    write(tmp_path / "daily/source.md", "Durable evidence")
    write(tmp_path / "resource-other/source.md", "A distinct durable directory")
    topic(
        root / "topic.md",
        "[Daily](../../daily/source.md)\n[Other](../../resource-other/source.md)\n"
        "[Original](https://example.com/resource/source.md)\n`[Example](../../resource/source.md)`\n"
        '`<img src="../../resource/source.png">`\n\n```html\n<a href="../../resource/source.md">Example</a>\n```',
    )
    assert MarkdownRun(WorkspaceFiles(tmp_path), root, profile="digest").check()["valid"]


@pytest.mark.parametrize("source", ["[Daily](../../daily/source.md)", "[Original](https://example.com/source)"])
def test_digest_accepts_markdown_links_in_source_metadata(tmp_path, source):
    root = tmp_path / "digest/wiki"
    write(tmp_path / "daily/source.md", "Durable evidence")
    write(root / "topic.md", f'---\nname: topic\ndescription: Useful\nsource: "{source}"\n---\nUseful memory.\n')
    report = MarkdownRun(WorkspaceFiles(tmp_path), root, profile="digest").check()
    assert report["valid"], report["errors"]


def test_digest_rejects_plain_source_paths_with_spaces(tmp_path):
    root = tmp_path / "digest/wiki"
    write(tmp_path / "resource/source file.md", "Temporary evidence")
    write(
        root / "topic.md",
        '---\nname: topic\ndescription: Useful\nsource: "../../resource/source file.md"\n---\nUseful memory.\n',
    )
    report = MarkdownRun(WorkspaceFiles(tmp_path), root, profile="digest").check()
    assert not report["valid"] and "temporary resource" in report["errors"][0]["message"]


@pytest.mark.asyncio
async def test_model_can_fix_errors_and_framework_rechecks_before_ack(tmp_path, monkeypatch):
    async with running_system(tmp_path, runtimes=[runtime_config("auto_dream_personal")]) as (
        manager,
        context,
        wrapper,
    ):
        await queue_event(manager)
        runtime = await manager.resolve("monitor")
        path = tmp_path / "digest/personal/topic.md"

        async def invalid(_query, **options):
            write(path, "Malformed output")
            result = await context.jobs["check_markdown"](**options["injected_job_kwargs"])
            assert result.success and not result.answer["valid"]
            yield reply_end(options["resume"])

        monkeypatch.setattr(wrapper, "reply_stream", invalid)
        assert not (await context.jobs["run_proactive_agent"](agent_name="monitor")).success
        assert await runtime.inbox.pending_ids() == {"event-1"}

        async def unchanged(_query, **options):
            yield reply_end(options["resume"])

        monkeypatch.setattr(wrapper, "reply_stream", unchanged)
        assert not (await context.jobs["run_proactive_agent"](agent_name="monitor")).success
        assert await runtime.inbox.pending_ids() == {"event-1"}

        async def repair(_query, **options):
            topic(path)
            result = await context.jobs["check_markdown"](**options["injected_job_kwargs"])
            assert result.success and result.answer["valid"]
            sent = await context.jobs["submit_summary"](
                messages="Please confirm this preference.",
                priority="P1",
                **options["injected_job_kwargs"],
            )
            assert sent.success
            yield reply_end(options["resume"])

        monkeypatch.setattr(wrapper, "reply_stream", repair)
        assert (await context.jobs["run_proactive_agent"](agent_name="monitor")).success
        assert not await runtime.inbox.pending_ids()
        notification = (await runtime.outbox.entries())[0].notification
        assert notification.priority == "P1" and notification.paths == ["digest/personal/topic.md"]


@pytest.mark.asyncio
async def test_framework_binds_the_configured_temporary_resource_directory(tmp_path, monkeypatch):
    async with running_system(tmp_path, runtimes=[runtime_config("auto_dream_personal")]) as (
        manager,
        context,
        wrapper,
    ):
        context.app_config.resource_dir = "captures"
        write(tmp_path / "captures/source.md", "Temporary evidence")
        await queue_event(manager)

        async def generate(_query, **options):
            topic(tmp_path / "digest/personal/topic.md", "[Source](../../captures/source.md)")
            yield reply_end(options["resume"])

        monkeypatch.setattr(wrapper, "reply_stream", generate)
        result = await context.jobs["run_proactive_agent"](agent_name="monitor")
        assert not result.success and "temporary resources" in result.answer
        assert await (await manager.resolve("monitor")).inbox.pending_ids() == {"event-1"}


@pytest.mark.parametrize("valid", [False, True])
@pytest.mark.parametrize("preset", ["auto_dream_personal", "auto_project_reme"])
@pytest.mark.asyncio
async def test_commit_checks_edits_made_after_the_model_finishes(tmp_path, monkeypatch, valid, preset):
    async with running_system(tmp_path, runtimes=[runtime_config(preset)]) as (
        manager,
        context,
        wrapper,
    ):
        runtime = await manager.resolve("monitor")
        await queue_event(manager)
        root = runtime.project_directory or tmp_path / "digest/personal"
        path = root / "topic.md"

        async def generate(_query, **options):
            topic(path)
            checked = await context.jobs["check_markdown"](**options["injected_job_kwargs"])
            assert checked.success and checked.answer["valid"]
            yield reply_end(options["resume"])

        async def read_statistics(*_args):
            if valid:
                topic(path, "Valid concurrent edit.")
                topic(path.with_name("added.md"), "New concurrent topic.")
            else:
                write(path, "Invalid concurrent edit.")
            return []

        monkeypatch.setattr(wrapper, "reply_stream", generate)
        monkeypatch.setattr(wrapper, "get_tool_calls", read_statistics)
        result = await context.jobs["run_proactive_agent"](agent_name="monitor")
        assert result.success is valid
        assert bool(await runtime.inbox.pending_ids()) is not valid
        receipts = await runtime.inbox.receipts()
        if valid:
            report = receipts[-1].metadata["markdown_check"]
            assert report["valid"] and set(report["changed_paths"]) == {
                path.relative_to(tmp_path).as_posix(),
                path.with_name("added.md").relative_to(tmp_path).as_posix(),
            }
        else:
            assert not receipts

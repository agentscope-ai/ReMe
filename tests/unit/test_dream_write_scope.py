"""Tests for write-scoped ``_allowed_write_paths`` and DreamIntegrateStep write boundaries.

Covers:
- Read-only steps (``ReadStep``, ``FrontmatterReadStep``) remain allowed on
  out-of-bucket digest files (e.g. ``digest/workflow/...``) when
  ``_allowed_write_paths`` scopes writes to supported dream buckets.
- All write-side file I/O steps (``WriteStep``, ``EditStep``, ``SaveStep``,
  ``FrontmatterUpdateStep``, ``FrontmatterDeleteStep``, ``DeleteStep``,
  ``MoveStep`` including inbound link retargeting) reject targets outside
  ``_allowed_write_paths`` with zero disk mutation.
- ``_allowed_write_paths`` composes with ``_allowed_paths`` via logical AND
  and fails closed on invalid or escaping entries.
- ``DreamIntegrateStep`` injects supported bucket write scopes derived from
  ``DreamBucketEnum``, preserves configured wrapper ``injected_job_kwargs``
  without mutating shared defaults, and never widens an existing write scope.
- Real ``AsAgentWrapper._make_tool`` execution with ``BaseJob`` blocks out-of-bucket
  edits, rejects model-supplied ``_allowed_write_paths`` spoofing, and lets the
  agent read reference notes and land its output inside a supported bucket.
"""

# pylint: disable=protected-access

from enum import Enum
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from reme.components.agent_wrapper import AsAgentWrapper, BaseAgentWrapper, CcAgentWrapper
from reme.components.file_store import LocalFileStore
from reme.components.job import BaseJob
from reme.core.context import ApplicationContext, RuntimeContext
from reme.enumeration import DreamBucketEnum
from reme.schema import DreamState, FileNode
from reme.steps.evolve.dream import integrate as integrate_module
from reme.steps.evolve.dream.integrate import DreamIntegrateStep
from reme.steps.file_io import check_write_permission, narrow_allowed_paths
from reme.steps.file_io.delete import DeleteStep
from reme.steps.file_io.edit import EditStep
from reme.steps.file_io.frontmatter_delete import FrontmatterDeleteStep
from reme.steps.file_io.frontmatter_read import FrontmatterReadStep
from reme.steps.file_io.frontmatter_update import FrontmatterUpdateStep
from reme.steps.file_io.move import MoveStep
from reme.steps.file_io.read import ReadStep
from reme.steps.file_io.save import SaveStep
from reme.steps.file_io.write import WriteStep
from reme.utils.documents.wikilink_handler import WikilinkHandler

from .test_auto_dream import _Catalog, _FileStore, _touch

_BUCKETS = [f"digest/{bucket.value}" for bucket in DreamBucketEnum]
_OWNER_NOTE = "digest/workflow/bugfix-workflow.md"
_PROC_NOTE = "digest/procedure/existing-runbook.md"
_PERSONAL_NOTE = "digest/personal/preference.md"


async def _make_store() -> LocalFileStore:
    store = LocalFileStore(name="t_write_scope", embedding_store="")
    await store.start()
    return store


async def _run_step(step_cls, store: LocalFileStore, **kwargs):
    step = step_cls(file_store=store)
    await step(**kwargs)
    return step.context.response


@pytest.mark.asyncio
async def test_write_scope_allows_reads_outside_buckets_while_blocking_writes(tmp_path, monkeypatch):
    """``_allowed_write_paths`` restricts mutations without breaking read-only reference access."""
    monkeypatch.chdir(tmp_path)
    orig_owner = "---\nname: bugfix\ndescription: owner\nstatus: active\n---\n\nkeep owner text\n"
    owner_abs = _touch(tmp_path / _OWNER_NOTE, orig_owner)
    proc_abs = _touch(tmp_path / _PROC_NOTE, "---\nname: runbook\ndescription: old\nstatus: draft\n---\n\nold step\n")
    store = await _make_store()
    scope = {"_allowed_write_paths": _BUCKETS}

    try:
        # Read-only steps still read owner-bucket files.
        resp = await _run_step(ReadStep, store, path=_OWNER_NOTE, **scope)
        assert resp.success is True
        assert "keep owner text" in str(resp.answer)

        resp = await _run_step(FrontmatterReadStep, store, path=_OWNER_NOTE, **scope)
        assert resp.success is True

        # Every write-side step denies touching the out-of-bucket owner note.
        for coro in (
            _run_step(WriteStep, store, path="digest/workflow/new.md", content="x", **scope),
            _run_step(WriteStep, store, path=_OWNER_NOTE, content="overwrite", **scope),
            _run_step(EditStep, store, path=_OWNER_NOTE, old="keep", new="mutated", **scope),
            _run_step(SaveStep, store, path=_OWNER_NOTE, content="mutated", **scope),
            _run_step(FrontmatterUpdateStep, store, path=_OWNER_NOTE, metadata={"description": "mutated"}, **scope),
            _run_step(FrontmatterDeleteStep, store, path=_OWNER_NOTE, keys=["status"], **scope),
            _run_step(DeleteStep, store, path=_OWNER_NOTE, **scope),
            _run_step(MoveStep, store, src_path=_OWNER_NOTE, dst_path="digest/procedure/moved.md", **scope),
            _run_step(MoveStep, store, src_path=_PROC_NOTE, dst_path="digest/workflow/escaped.md", **scope),
        ):
            resp = await coro
            assert resp.success is False
            assert "no permission" in str(resp.answer).lower()

        assert owner_abs.read_text(encoding="utf-8") == orig_owner
        assert not (tmp_path / "digest/workflow/new.md").exists()
        assert not (tmp_path / "digest/workflow/escaped.md").exists()

        # Writes inside the supported buckets succeed.
        resp = await _run_step(WriteStep, store, path="digest/procedure/new-note.md", name="n", content="body", **scope)
        assert resp.success is True
        assert (tmp_path / "digest/procedure/new-note.md").is_file()

        resp = await _run_step(EditStep, store, path=_PROC_NOTE, old="old step", new="new step", **scope)
        assert resp.success is True
        assert "new step" in proc_abs.read_text(encoding="utf-8")

        resp = await _run_step(
            FrontmatterUpdateStep,
            store,
            path=_PROC_NOTE,
            metadata={"description": "updated"},
            **scope,
        )
        assert resp.success is True

        resp = await _run_step(FrontmatterDeleteStep, store, path=_PROC_NOTE, keys=["status"], **scope)
        assert resp.success is True

        resp = await _run_step(SaveStep, store, path="digest/wiki/saved.md", content="saved\n", **scope)
        assert resp.success is True

        resp = await _run_step(DeleteStep, store, path="digest/wiki/saved.md", **scope)
        assert resp.success is True
        assert not (tmp_path / "digest/wiki/saved.md").exists()
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_move_with_write_scope_blocks_retargeting_out_of_bucket_links(tmp_path, monkeypatch):
    """Moving an in-bucket note must not rewrite inbound wikilinks inside an out-of-bucket file."""
    monkeypatch.chdir(tmp_path)
    proc_body = "runbook\n"
    owner_body = f"See [[{_PROC_NOTE}]]\n"
    proc_abs = _touch(tmp_path / _PROC_NOTE, proc_body)
    owner_abs = _touch(tmp_path / _OWNER_NOTE, owner_body)
    store = await _make_store()

    try:
        for rel, body in ((_PROC_NOTE, proc_body), (_OWNER_NOTE, owner_body)):
            abs_path = tmp_path / rel
            await store.file_graph.upsert_nodes(
                [
                    FileNode(
                        path=rel,
                        st_mtime=abs_path.stat().st_mtime,
                        links=WikilinkHandler.extract_links(body, rel),
                    ),
                ],
            )

        resp = await _run_step(
            MoveStep,
            store,
            src_path=_PROC_NOTE,
            dst_path="digest/procedure/renamed-runbook.md",
            _allowed_write_paths=_BUCKETS,
        )
        assert resp.success is False
        assert "no permission" in str(resp.answer).lower()
        assert proc_abs.read_text(encoding="utf-8") == proc_body
        assert owner_abs.read_text(encoding="utf-8") == owner_body
        assert not (tmp_path / "digest/procedure/renamed-runbook.md").exists()
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_write_scope_intersects_with_allowed_paths_and_fails_closed(tmp_path, monkeypatch):
    """``_allowed_write_paths`` cannot widen ``_allowed_paths``, and invalid values fail closed."""
    monkeypatch.chdir(tmp_path)
    proc_abs = _touch(tmp_path / _PROC_NOTE, "proc\n")
    _touch(tmp_path / _PERSONAL_NOTE, "pref\n")
    store = await _make_store()

    try:
        # Outer _allowed_paths restricts to personal only; wider _allowed_write_paths must not bypass it.
        resp = await _run_step(
            EditStep,
            store,
            path=_PROC_NOTE,
            old="proc",
            new="x",
            _allowed_paths=["digest/personal"],
            _allowed_write_paths=_BUCKETS,
        )
        assert resp.success is False
        assert "no permission" in str(resp.answer).lower()
        assert proc_abs.read_text(encoding="utf-8") == "proc\n"

        resp = await _run_step(
            EditStep,
            store,
            path=_PERSONAL_NOTE,
            old="pref",
            new="updated",
            _allowed_paths=["digest/personal"],
            _allowed_write_paths=_BUCKETS,
        )
        assert resp.success is True

        # Invalid _allowed_write_paths values fail closed.
        for bad_scope in ([], ["../escape.md"], ["/etc/passwd"], ["~/digest"], 42, {"path": _PROC_NOTE}):
            assert check_write_permission(tmp_path, proc_abs, None, bad_scope) is False
            resp = await _run_step(
                EditStep, store, path=_PROC_NOTE, old="proc", new="x", _allowed_write_paths=bad_scope
            )
            assert resp.success is False
            assert "no permission" in str(resp.answer).lower()
    finally:
        await store.close()


def test_narrow_allowed_paths_edge_cases(tmp_path):
    """Scope intersection preserves narrower bounds, rejects disjoint/invalid scopes, and handles workspace root."""
    for d in ("digest/procedure", "digest/personal", "digest/wiki", "digest/workflow"):
        (tmp_path / d).mkdir(parents=True)
    exact = _touch(tmp_path / _PROC_NOTE, "ok\n")

    assert narrow_allowed_paths(tmp_path, None, _BUCKETS) == _BUCKETS
    assert narrow_allowed_paths(tmp_path, ["digest"], _BUCKETS) == _BUCKETS
    assert narrow_allowed_paths(tmp_path, ["digest/procedure"], _BUCKETS) == ["digest/procedure"]
    assert narrow_allowed_paths(tmp_path, [_PROC_NOTE], _BUCKETS) == [_PROC_NOTE]
    assert narrow_allowed_paths(tmp_path, ["digest/workflow"], _BUCKETS) == []
    assert narrow_allowed_paths(tmp_path, [], _BUCKETS) == []
    assert narrow_allowed_paths(tmp_path, [None], _BUCKETS) == []
    assert narrow_allowed_paths(tmp_path, ["../escape"], _BUCKETS) == []
    assert narrow_allowed_paths(tmp_path, ["~/digest"], _BUCKETS) == []
    assert narrow_allowed_paths(tmp_path, [str(tmp_path)], _BUCKETS) == _BUCKETS
    assert narrow_allowed_paths(tmp_path, [str(tmp_path)], [str(tmp_path)]) == [str(tmp_path.resolve())]
    assert check_write_permission(
        tmp_path, exact, None, narrow_allowed_paths(tmp_path, [str(tmp_path)], [str(tmp_path)])
    )


class _CapturingWrapper(BaseAgentWrapper):
    """Wrapper stub capturing call-time kwargs passed by DreamIntegrateStep."""

    def __init__(self, *, on_reply=None, result=None, **kwargs):
        super().__init__(**kwargs)
        self.calls: list[dict] = []
        self._on_reply = on_reply
        self._result = result or {"result": "{}"}

    async def reply(self, _inputs, **kwargs):
        self.calls.append(kwargs)
        if self._on_reply is not None:
            reply_result = await self._on_reply(kwargs)
            if reply_result is not None:
                return reply_result
        return {**self._reply_result(session_id="s", result="", raw={}), **self._result}


@pytest.mark.asyncio
async def test_dream_integrate_preserves_wrapper_constraints_without_mutating_defaults(tmp_path):
    """Injecting ``_allowed_write_paths`` preserves existing wrapper constraints and never widens them."""
    _touch(tmp_path / "daily/a.md", "fact\n")
    _touch(tmp_path / _PROC_NOTE, "existing\n")
    configured = {"_allowed_paths": ["digest"], "_allowed_frontmatter_keys": ["description"]}
    wrapper = _CapturingWrapper(
        name="dream_stub",
        injected_job_kwargs=configured,
        result={"result": json.dumps({"action": "REFINE", "target_path": _PROC_NOTE, "note": "ok"})},
    )
    app_context = ApplicationContext(workspace_dir=str(tmp_path))
    state = DreamState(
        units=[{"name": "u1", "bucket": "procedure", "summary": "s", "paths": ["daily/a.md"]}],
        workspace=str(tmp_path),
    )
    context = RuntimeContext(dream=state.model_dump(), file_catalog=_Catalog(), file_store=_FileStore(tmp_path))

    with patch("reme.steps.evolve.dream.integrate.llm_available", return_value=True):
        await DreamIntegrateStep(app_context=app_context, agent_wrapper=wrapper)(context)

    assert len(wrapper.calls) == 1
    injected = wrapper.calls[0]["injected_job_kwargs"]
    assert injected["_allowed_paths"] == ["digest"]
    assert injected["_allowed_frontmatter_keys"] == ["description"]
    assert injected["_allowed_write_paths"] == _BUCKETS
    # Shared wrapper defaults must remain untouched.
    assert "_allowed_write_paths" not in configured

    # Pre-configured narrower write scope is preserved (never widened).
    narrow_wrapper = _CapturingWrapper(
        name="narrow_stub",
        injected_job_kwargs={"_allowed_write_paths": [_PROC_NOTE]},
    )
    step = DreamIntegrateStep(app_context=app_context, agent_wrapper=narrow_wrapper)
    assert step._build_injected_job_kwargs(tmp_path, "digest")["_allowed_write_paths"] == [_PROC_NOTE]

    # Pre-configured disjoint write scope fails closed to [].
    disjoint_wrapper = _CapturingWrapper(
        name="disjoint_stub",
        injected_job_kwargs={"_allowed_write_paths": ["digest/workflow"]},
    )
    step_disjoint = DreamIntegrateStep(app_context=app_context, agent_wrapper=disjoint_wrapper)
    assert step_disjoint._build_injected_job_kwargs(tmp_path, "digest")["_allowed_write_paths"] == []

    # Custom digest_dir derives its bucket paths dynamically.
    assert step._build_injected_job_kwargs(tmp_path, "notes/digest")["_allowed_write_paths"] == []
    plain_step = DreamIntegrateStep(app_context=app_context, agent_wrapper=_CapturingWrapper(name="plain"))
    assert plain_step._build_injected_job_kwargs(tmp_path, "notes/digest")["_allowed_write_paths"] == [
        "notes/digest/procedure",
        "notes/digest/personal",
        "notes/digest/wiki",
    ]


@pytest.mark.asyncio
async def test_dream_integrate_real_tool_adapter_blocks_owner_bucket_edit_and_allows_fallback(tmp_path, monkeypatch):
    """End-to-end through ``AsAgentWrapper._make_tool`` and real ``BaseJob`` steps.

    Reproduces the #759 workflow: the agent reads ``digest/workflow/bugfix-workflow.md``,
    attempts to edit and update frontmatter on it (both denied with zero disk mutation),
    attempts to spoof ``_allowed_write_paths`` (rejected by the wrapper), then creates a
    new node inside ``digest/procedure/`` and succeeds.
    """
    monkeypatch.chdir(tmp_path)
    _touch(tmp_path / "daily/a.md", "new debugging rule\n")
    orig_owner = "---\nname: bugfix\ndescription: owner workflow\n---\n\noriginal owner rule\n"
    owner_abs = _touch(tmp_path / _OWNER_NOTE, orig_owner)

    app_context = ApplicationContext(workspace_dir=str(tmp_path))
    store = await _make_store()

    jobs: dict[str, BaseJob] = {}
    for name, backend in (
        ("read", "read_step"),
        ("frontmatter_read", "frontmatter_read_step"),
        ("write", "write_step"),
        ("edit", "edit_step"),
        ("frontmatter_update", "frontmatter_update_step"),
    ):
        job = BaseJob(name=name, steps=[{"backend": backend, "file_store": store}], app_context=app_context)
        await job.start()
        jobs[name] = job
        app_context.jobs[name] = job

    observed: dict[str, object] = {}

    def _block_text(tool_res) -> str:
        block = tool_res.content[0]
        return block.text if hasattr(block, "text") else block["text"]

    async def fake_agent_run(call_kwargs: dict):
        injected = call_kwargs["injected_job_kwargs"]
        tools = {name: AsAgentWrapper._make_tool(jobs[name], None, injected) for name in jobs}

        # 1. Reading the owner-bucket workflow note succeeds.
        read_res = await tools["read"].call(path=_OWNER_NOTE)
        observed["read_text"] = _block_text(read_res)
        fm_res = await tools["frontmatter_read"].call(path=_OWNER_NOTE)
        observed["fm_read_text"] = _block_text(fm_res)

        # 2. Attempting to edit or update frontmatter on the owner-bucket note is denied.
        edit_res = await tools["edit"].call(path=_OWNER_NOTE, old="original owner rule", new="hijacked")
        observed["edit_text"] = _block_text(edit_res)
        fm_upd_res = await tools["frontmatter_update"].call(path=_OWNER_NOTE, metadata={"description": "hijacked"})
        observed["fm_upd_text"] = _block_text(fm_upd_res)

        # 3. Attempting to spoof _allowed_write_paths in model arguments raises ValueError (AS & CC wrappers).
        with pytest.raises(ValueError, match="cannot be provided by the model: _allowed_write_paths"):
            await tools["edit"].call(
                path=_OWNER_NOTE,
                old="original",
                new="hijacked",
                _allowed_write_paths=["digest/workflow"],
            )
        cc_edit = CcAgentWrapper._make_tool(jobs["edit"], None, injected)
        assert "_allowed_write_paths" not in (cc_edit.input_schema.get("properties") or {})
        with pytest.raises(ValueError, match="cannot be provided by the model: _allowed_write_paths"):
            await cc_edit.handler(
                {
                    "path": _OWNER_NOTE,
                    "old": "original",
                    "new": "hijacked",
                    "_allowed_write_paths": ["digest/workflow"],
                },
            )

        # 4. Falling back to creating a new note inside digest/procedure/ succeeds.
        target = "digest/procedure/bugfix-converge-rule.md"
        write_res = await tools["write"].call(
            path=target,
            name="bugfix-converge-rule",
            description="Converge on single root cause",
            content="See [[digest/workflow/bugfix-workflow.md]].\n\n## Sources\n- Observed in [[daily/a.md]].\n",
        )
        observed["write_text"] = _block_text(write_res)
        return {
            "result": json.dumps({"action": "CREATE", "target_path": target, "note": "created in procedure"}),
        }

    wrapper = _CapturingWrapper(name="real_tool_stub", on_reply=fake_agent_run)
    state = DreamState(
        units=[{"name": "bugfix-converge", "bucket": "procedure", "summary": "s", "paths": ["daily/a.md"]}],
        workspace=str(tmp_path),
    )
    context = RuntimeContext(dream=state.model_dump(), file_catalog=_Catalog(), file_store=store)

    try:
        with patch("reme.steps.evolve.dream.integrate.llm_available", return_value=True):
            await DreamIntegrateStep(app_context=app_context, agent_wrapper=wrapper)(context)

        assert context.response.success is True
        assert "original owner rule" in str(observed["read_text"])
        assert "owner workflow" in str(observed["fm_read_text"])
        assert "no permission" in str(observed["edit_text"]).lower()
        assert "no permission" in str(observed["fm_upd_text"]).lower()
        # Owner-bucket note stayed byte-for-byte untouched.
        assert owner_abs.read_text(encoding="utf-8") == orig_owner
        assert (tmp_path / "digest/procedure/bugfix-converge-rule.md").is_file()
        dream = context.response.metadata["dream"]
        assert dream["failed_units"] == []
        assert dream["failed_unit_changed_paths"] == []
        assert dream["nodes_created"] == ["digest/procedure/bugfix-converge-rule.md"]
    finally:
        for job in jobs.values():
            await job.close()
        await store.close()


def test_integrate_prompts_state_supported_buckets_and_readonly_other_dirs(tmp_path):
    """All EN/ZH dream integration prompts stay in sync with ``DreamBucketEnum`` and mark other dirs read-only."""
    for lang in ("en", "zh"):
        app_context = ApplicationContext(workspace_dir=str(tmp_path), language=lang)
        step = DreamIntegrateStep(app_context=app_context)
        for digest_dir in ("digest", "notes/digest"):
            supported_buckets = step._format_supported_buckets(digest_dir)
            for bucket in DreamBucketEnum:
                rendered = step.prompt_format(
                    f"integrate_system_prompt_{bucket.value}",
                    workspace_dir=str(tmp_path),
                    digest_dir=digest_dir,
                    bucket=bucket.value,
                    supported_buckets=supported_buckets,
                )
                for candidate in DreamBucketEnum:
                    assert f"`{digest_dir}/{candidate.value}/`" in rendered
                if lang == "zh":
                    assert "只读" in rendered
                else:
                    assert "read-only" in rendered


def test_write_guardrail_stays_in_sync_with_dream_bucket_enum_and_valid_target(tmp_path, monkeypatch):
    """Guardrail paths and prompts dynamically track ``DreamBucketEnum`` and match ``_valid_target`` 1:1."""
    app_context = ApplicationContext(workspace_dir=str(tmp_path))
    step = DreamIntegrateStep(app_context=app_context, agent_wrapper=_CapturingWrapper(name="sync_stub"))
    allowed = step._build_injected_job_kwargs(tmp_path, "digest")["_allowed_write_paths"]
    assert allowed == [f"digest/{bucket.value}" for bucket in DreamBucketEnum]

    # For existing digest files, check_write_permission must agree 1:1 with _valid_target (UPDATE/REFINE).
    probe_paths = [
        *(f"digest/{bucket.value}/sample.md" for bucket in DreamBucketEnum),
        _OWNER_NOTE,
        "digest/top-level.md",
    ]
    for rel in probe_paths:
        abs_path = _touch(tmp_path / rel, "content\n")
        expected = DreamIntegrateStep._valid_target(
            tmp_path,
            "digest",
            DreamBucketEnum.PROCEDURE.value,
            rel,
            action="REFINE",
            existed_before=True,
        )
        assert check_write_permission(tmp_path, abs_path, None, allowed) is expected

    # Adding a new native folder to DreamBucketEnum automatically expands guardrail and prompt bucket list.
    class _ExpandedBuckets(str, Enum):
        PROCEDURE = "procedure"
        PERSONAL = "personal"
        WIKI = "wiki"
        CONCEPT = "concept"

    monkeypatch.setattr(integrate_module, "DreamBucketEnum", _ExpandedBuckets)
    expanded_allowed = step._build_injected_job_kwargs(tmp_path, "digest")["_allowed_write_paths"]
    assert expanded_allowed == [f"digest/{bucket.value}" for bucket in _ExpandedBuckets]
    assert "`digest/concept/`" in step._format_supported_buckets("digest")
    assert check_write_permission(tmp_path, tmp_path / "digest/concept/new.md", None, expanded_allowed) is True
    assert check_write_permission(tmp_path, tmp_path / _OWNER_NOTE, None, expanded_allowed) is False

    # Removing a native folder from DreamBucketEnum automatically revokes write permission to that folder.
    class _ReducedBuckets(str, Enum):
        PROCEDURE = "procedure"
        PERSONAL = "personal"

    monkeypatch.setattr(integrate_module, "DreamBucketEnum", _ReducedBuckets)
    reduced_allowed = step._build_injected_job_kwargs(tmp_path, "digest")["_allowed_write_paths"]
    assert reduced_allowed == ["digest/procedure", "digest/personal"]
    assert "`digest/wiki/`" not in step._format_supported_buckets("digest")
    assert check_write_permission(tmp_path, tmp_path / "digest/wiki/sample.md", None, reduced_allowed) is False


@pytest.mark.asyncio
async def test_dream_integrate_mutating_tools_all_enforce_write_scope(tmp_path, monkeypatch):
    """Every mutating tool in ``DreamIntegrateStep._TOOLS`` must enforce ``_allowed_write_paths``."""
    monkeypatch.chdir(tmp_path)
    orig_owner = "---\nname: bugfix\ndescription: owner\n---\n\nkeep owner text\n"
    owner_abs = _touch(tmp_path / _OWNER_NOTE, orig_owner)

    read_only_tools = {"node_search", "read", "frontmatter_read"}
    mutating_tool_checks = {
        "write": ("write_step", WriteStep, {"path": _OWNER_NOTE, "content": "overwrite"}),
        "edit": ("edit_step", EditStep, {"path": _OWNER_NOTE, "old": "keep", "new": "mutated"}),
        "frontmatter_update": (
            "frontmatter_update_step",
            FrontmatterUpdateStep,
            {"path": _OWNER_NOTE, "metadata": {"description": "mutated"}},
        ),
    }

    default_yaml = Path(integrate_module.__file__).parents[3] / "config" / "default.yaml"
    jobs_cfg = yaml.safe_load(default_yaml.read_text(encoding="utf-8"))["jobs"]

    allowed_write_paths = DreamIntegrateStep._supported_bucket_paths("digest")
    store = await _make_store()
    try:
        for tool_name in integrate_module._TOOLS:
            if tool_name in read_only_tools:
                continue
            assert tool_name in mutating_tool_checks, (
                f"New tool {tool_name!r} added to DreamIntegrateStep._TOOLS: verify it honors "
                "_allowed_write_paths (or classify it as read-only) and update this guardrail test."
            )
            expected_backend, step_cls, kwargs = mutating_tool_checks[tool_name]
            backends = [step["backend"] for step in jobs_cfg[tool_name]["steps"]]
            assert backends == [expected_backend]
            resp = await _run_step(step_cls, store, _allowed_write_paths=allowed_write_paths, **kwargs)
            assert resp.success is False
            assert "no permission" in str(resp.answer).lower()
        assert owner_abs.read_text(encoding="utf-8") == orig_owner
    finally:
        await store.close()

"""Run the published bilingual demos against real Jobs in isolated workspaces."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SESSION = "remefs://session/demo/mail-42"
PROJECT = "remefs://project/mailer"
pytestmark = pytest.mark.asyncio


@pytest.fixture(params=["local", "sqlite"])
def demo(make_app, request):
    backend = request.param
    return make_app(
        components={
            "storage": {backend: {"backend": backend}},
            "file_system": {"default": {"storage": backend}},
        }
    )


def blocks(page, language):
    return re.findall(rf"^```{language}\n(.*?)\n```$", page, re.M | re.S)


def created(root):
    directories = ["remefs://session/demo", root] if root == SESSION else [root]
    return directories + [f"{root}/{day}.md" for day in ("mon", "tue")]


def scripts(root):
    def extract(zh):
        if root == SESSION:
            page = (ROOT / ("README_ZH.md" if zh else "README.md")).read_text()
        else:
            page = (ROOT / "docs" / ("zh" if zh else "en") / "quick_start.md").read_text()
        commands = [s for s in blocks(page, "bash") if s.startswith(("reme shell <<", "reme python <<"))]
        expected = json.loads(blocks(page, "json")[0])
        outputs = [blocks(item, "text")[0] for item in page.split("<!-- home-demo -->")[1:]]
        return commands, expected, outputs

    examples = extract(False)
    assert extract(True) == examples
    return examples


async def execute(app, script, *, writes=(), stdout="", fails=False):
    wrapper, *lines, end = script.splitlines()
    name, key, meta = {
        "reme shell <<'SH'": ("shell", "cmd", "reme_shell"),
        "reme python <<'PY'": ("python", "code", "reme_python"),
    }[wrapper]
    assert wrapper.endswith(f"'{end}'")
    result = await app.run_job(name, **{key: "\n".join(lines) + "\n"})
    data = result.metadata[meta]
    assert result.success is not fails, result.answer
    assert set(data["changed_paths"]) == set(writes)
    assert bool(data["exit_code"]) is fails
    assert bool(data["stderr"]) is fails
    assert data["stdout"] == stdout and not data["truncated"]


async def context_items(app, kind):
    refresh = await app.run_job("reconcile_indexes")
    assert refresh.success, refresh.answer
    filters = {} if kind == "session" else {"type": "project", "project_name": "mailer"}
    result = await app.run_job("list_context", **filters)
    assert result.success, result.answer
    return result.answer[kind]["items"]


@pytest.mark.parametrize("root", [SESSION, PROJECT])
async def test_demo_and_repeat(demo, root):
    (notes, *commands, summary), example, outputs = scripts(root)
    kind = "session" if root == SESSION else "project"
    expected = example if kind == "session" else [example]
    async with demo as app:
        await execute(app, notes, writes=created(root))
        assert not await context_items(app, kind)
        for command, output in zip(commands, outputs, strict=True):
            await execute(app, command, stdout=output + "\n")
        await execute(app, summary, writes=[f"{root}/SUMMARY.md"])
        assert await context_items(app, kind) == expected
        await execute(app, notes)
        await execute(app, summary)
        assert await context_items(app, kind) == expected


@pytest.mark.parametrize("root", [SESSION, PROJECT])
async def test_demo_preserves_existing_files(demo, root):
    (notes, *_, summary), _, _ = scripts(root)
    async with demo as app:
        for existing, missing in [("mon", "tue"), ("tue", "mon")]:
            setup = f"mkdir -p {root} && echo mine > {root}/{existing}.md && rm -f {root}/{missing}.md"
            assert (await app.run_job("shell", cmd=setup)).success
            await execute(app, notes, writes=[f"{root}/{missing}.md"])
            assert (await app.run_job("shell", cmd=f"cat {root}/{existing}.md")).answer == "mine\n"
        assert (await app.run_job("shell", cmd=f"echo mine > {root}/SUMMARY.md")).success
        await execute(app, summary)
        assert (await app.run_job("shell", cmd=f"cat {root}/SUMMARY.md")).answer == "mine\n"


async def test_incomplete_notes_never_publish_summary(demo):
    (notes, summary), _, _ = scripts(SESSION)
    async with demo as app:
        await execute(app, notes, writes=created(SESSION))
        assert (await app.run_job("shell", cmd=f"rm {SESSION}/tue.md")).success
        await execute(app, summary, fails=True)
        assert not (await app.run_job("shell", cmd=f"test -e {SESSION}/SUMMARY.md")).success


async def test_patch_does_not_clobber_existing_targets(demo):
    source = f"{PROJECT}/source.md"
    target = f"{PROJECT}/target.md"
    async with demo as app:
        setup = f"mkdir -p {PROJECT} && echo source > {source} && echo mine > {target}"
        assert (await app.run_job("shell", cmd=setup)).success
        for operation in (
            f"*** Add File: {target}\n+replacement",
            f"*** Update File: {source}\n*** Move to: {target}\n@@\n-source\n+replacement",
        ):
            patch = f"*** Begin Patch\n{operation}\n*** End Patch"
            response = await app.run_job("apply_patch", patch=patch)
            assert not response.success
            assert response.metadata["file_system"]["error"]["code"] == "already_exists"
            assert (await app.run_job("shell", cmd=f"cat {source} {target}")).answer == "source\nmine\n"

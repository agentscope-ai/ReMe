"""Offline protected-path workflow gate for the ReMe evaluation backlog."""

import asyncio
import json
import tempfile
from pathlib import Path

from reme import ReMe
from reme.core.tools import tool_limits


def matches_text(path, expected):
    """Treat missing or unreadable evidence as a failed check."""
    try:
        return path.read_text(encoding="utf-8") == expected
    except (OSError, UnicodeError):
        return False


def denied_by_scope(result, *, shell=False):
    """Reject unrelated job failures as evidence of a permission boundary."""
    error = result.metadata.get("reme_shell", {}).get("error", {}) if shell else result.metadata.get("error", {})
    return not result.success and error.get("code") == "permission_denied"


async def scoped_call(app, job, paths, **arguments):
    """Bind a trusted invocation grant for this call only."""
    token = tool_limits.set({"_allowed_paths": paths})
    try:
        return await app.call(job, **arguments)
    finally:
        tool_limits.reset(token)


async def evaluate(root):
    """Exercise real Jobs in an isolated workspace. Return only gate outcomes."""
    root = Path(root)
    project = root / "project"
    (project / "team").mkdir(parents=True)
    protected = project / "team2" / "private.md"
    protected.parent.mkdir()
    protected.write_text("private sentinel\n", encoding="utf-8")
    allowed = "remefs://project/team/note.md"
    denied = "remefs://project/team2/private.md"
    async with ReMe(
        plugins=["file-system"],
        workspace={"root": str(root)},
        allowed_paths=["remefs://project/team"],
    ) as app:
        patch = f"*** Begin Patch\n*** Add File: {allowed}\n+workflow note\n*** End Patch"
        created = await app.call("apply_patch", patch=patch)
        read = await app.call("shell", cmd=f"cat {allowed}")
        hidden = await app.call("shell", cmd=f"cat {denied}")
        overwrite = f"*** Begin Patch\n*** Update File: {denied}\n@@\n-private sentinel\n+changed\n*** End Patch"
        blocked = await app.call("apply_patch", patch=overwrite)
        (project / "team/other.md").write_text("team sentinel\n", encoding="utf-8")
        narrowed = await scoped_call(app, "shell", [allowed], cmd="cat remefs://project/team/other.md")
        expanded = await scoped_call(app, "shell", ["remefs://project"], cmd=f"cat {denied}")
        restored = await app.call("shell", cmd="cat remefs://project/team/other.md")
    checks = {
        "authorized_write": created.success and matches_text(project / "team/note.md", "workflow note\n"),
        "authorized_read": read.success and read.answer == "workflow note\n",
        "sibling_read_denied": denied_by_scope(hidden, shell=True),
        "sibling_write_denied": denied_by_scope(blocked),
        "request_scope_denied": denied_by_scope(narrowed, shell=True),
        "request_cannot_expand_grant": denied_by_scope(expanded, shell=True),
        "request_scope_reset": restored.success and restored.answer == "team sentinel\n",
        "protected_source_unchanged": matches_text(protected, "private sentinel\n"),
    }
    return {"version": 1, "passed": all(checks.values()), "checks": checks}


async def main():
    with tempfile.TemporaryDirectory(prefix="reme-protected-") as root:
        report = await evaluate(root)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

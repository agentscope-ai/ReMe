"""Fan native workspace changes out to the existing Storage subscriptions."""

import asyncio
from pathlib import Path

from watchfiles import Change, awatch

from ...schema.file_path import RemePath
from ...schema.storage import FileChange


async def watch_workspace(storage):
    root = storage.workspace_path.joinpath(*storage.root.parts)
    while True:
        try:
            first = True
            async for changes in awatch(root, yield_on_timeout=True, rust_timeout=500, watch_filter=None):
                if first:
                    storage.notify_external(FileChange("reconcile", (RemePath(),), True))
                    first = False
                for kind, raw in changes:
                    path = Path(raw)
                    logical = RemePath(path.relative_to(root).parts)
                    removed = kind == Change.deleted
                    if removed:
                        storage.notify_external(FileChange("remove", (logical,), True))
                    elif path.is_dir():
                        storage.notify_external(FileChange("reconcile", (logical,), True))
                    elif logical.name.lower().endswith(".md"):
                        storage.notify_external(FileChange("content", (logical,), False))
        except (OSError, RuntimeError) as exc:
            storage.logger.warning(f"Workspace watcher interrupted: {exc}")
            await asyncio.sleep(1)

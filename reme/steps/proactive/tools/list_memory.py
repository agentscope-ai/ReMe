"""Read one bound memory directory directly from source files."""

import asyncio
import json

import yaml

from ..base import BaseAgentStep
from ....core.registry import R
from ....schema.auto_project import MemoryTarget
from ....utils.files.workspace_files import WorkspaceFiles
from ....utils.documents.markdown_validation import topic_metadata


@R.register("list_memory_step")
class ListMemoryStep(BaseAgentStep):
    """The server injects the bucket; the model supplies no filesystem path."""

    def read_items(self):
        """Read every entry from the configured bucket, with per-file diagnostics."""
        target = MemoryTarget.model_validate(self.context.get("_memory_target"))
        files = WorkspaceFiles(self.workspace_path)
        root = files.path(target.directory(self.app_context.app_config))
        self.require_paths(root)
        items = []
        for path in sorted(root.rglob("*.md")):
            if not path.is_file():
                continue
            item = {"path": path.relative_to(files.workspace).as_posix(), "name": "", "description": ""}
            try:
                text = files.read(path)
                if target.scope == "project" and path == root / "PROJECT.md":
                    items.append({**item, "name": "PROJECT", "description": "", "plain_markdown": True})
                    continue
                metadata, _ = topic_metadata(text, path)
                for key in ("name", "description"):
                    value = metadata.get(key, "")
                    if not isinstance(value, str):
                        raise ValueError(f"{key} must be a string")
                    item[key] = value
            except (OSError, ValueError, yaml.YAMLError) as exc:
                item["error"] = str(exc)
            items.append(item)
        return {"directory": root.relative_to(files.workspace).as_posix(), "items": items, "total": len(items)}

    async def execute(self):
        if self.parameters():
            raise ValueError("list_memory takes no model-supplied arguments")
        result = await asyncio.to_thread(self.read_items)
        self.context.response.answer = json.dumps(result, ensure_ascii=False)
        return self.context.response

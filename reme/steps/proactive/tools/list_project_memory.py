"""List one bound project's memory directly from its workspace files."""

import asyncio

import yaml

from ..base import BaseAgentStep
from ....core.registry import R
from ....utils.documents.markdown_validation import topic_metadata
from ....utils.files.project_store import ProjectStore


@R.register("list_project_memory_step")
class ListProjectMemoryStep(BaseAgentStep):
    """The Runtime supplies project identity; the model supplies no path."""

    def read_items(self):
        """Return every topic with diagnostics, including an initially empty description."""
        store = ProjectStore(
            self.workspace_path,
            self.config_value("project_dir"),
            self.config_value("metadata_dir"),
            guard=self.require_paths,
        )
        root = store.directory(self.context.get("_project_name"))
        project = store.checked(root / "PROJECT.md")
        items = []
        for path in sorted(root.rglob("*.md")):
            if path == project:
                continue
            item = {"path": self.to_workspace_relative(path), "name": "", "description": ""}
            try:
                metadata, _ = topic_metadata(store.files.read(store.checked(path)), path)
                item.update({key: metadata[key] for key in ("name", "description")})
            except (OSError, ValueError, yaml.YAMLError) as exc:
                item["error"] = str(exc)
            items.append(item)
        return {
            "project_name": root.name,
            "directory": self.to_workspace_relative(root),
            "project_path": self.to_workspace_relative(project),
            "project_empty": not store.files.read(project).strip(),
            "records": {kind: self.to_workspace_relative(root / f"{kind}.jsonl") for kind in ("todo", "done", "idea")},
            "items": items,
            "total": len(items),
        }

    async def execute(self):
        if self.parameters():
            raise ValueError("list_project_memory takes no model-supplied arguments")
        self.context.response.answer = await asyncio.to_thread(self.read_items)
        return self.context.response

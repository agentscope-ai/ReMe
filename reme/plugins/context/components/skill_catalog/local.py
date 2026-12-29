"""Shared, localized Skill files for Context Agents on one file system."""

import asyncio

import yaml
from pydantic import Field

from reme_app import Settings, register
from reme_app.utils import PromptHandler
from reme.core.schema.file_path import PathGrant, RemePath, RemeUri
from reme.core.schema.file_system_error import FileSystemError
from reme.core.workspace import load_skill
from reme.plugins.file_system import CallScope
from reme.plugins.file_system.documents.markdown import editable_frontmatter
from reme.plugins.file_system.schema import FileBlob

from .base import BUILTIN, CUSTOM, BaseSkillCatalog, Skill, skill_paths


def skill_metadata(path: RemePath, data: bytes) -> dict:
    """Read the complete Skill header and verify its identity against the directory."""
    try:
        fields, _ = editable_frontmatter(data.decode())
    except (ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"Invalid Skill header in {path}") from exc
    name = path.parent.name
    description = fields.get("description")
    if fields.get("name") != name or not isinstance(description, str) or not description.strip():
        raise ValueError(f"Expected name '{name}' and a non-empty description in {path}")
    return fields


class SkillCatalogSettings(Settings):
    skill_roots: list[RemeUri] = Field(default_factory=list)


@register("local")
class LocalSkillCatalog(BaseSkillCatalog):
    settings_model = SkillCatalogSettings

    def _init(self):
        self.scope = CallScope(self.settings.skill_roots)
        self._entries: dict[RemePath, Skill] = {}
        self._refresh_lock = asyncio.Lock()

    async def _start(self):
        self.prompt = PromptHandler(self.app.config.language)
        # Read declarations without creating a dependency back to the agents.
        paths = {}
        for agent in self.app.config.components.get("context_agent", {}).values():
            if not agent.settings.get("skills"):
                continue
            if agent.refs.get("skill_catalog", "default") == self.name:
                paths.update(dict.fromkeys(skill_paths(agent.settings["skills"])))
        for path in paths:
            if not self.scope.allows(path):
                continue
            try:
                await self._load(path)
            except (FileSystemError, ValueError, FileNotFoundError) as exc:
                # A broken file must not disable unrelated agents. Retry it before use.
                self.logger.warning(f"Cannot load {path}: {exc}")

    async def _close(self):
        self._entries.clear()

    async def _load(self, path: RemePath) -> Skill:
        self.scope.require(path)
        previous = self._entries.get(path)
        if path.is_within(BUILTIN):
            blob = FileBlob.from_bytes(path, load_skill(path.parent.name, self.prompt.language))
        elif path.is_within(CUSTOM):
            scope = CallScope([PathGrant(path, recursive=False)])
            async with self.file_system.files(scope=scope) as files:
                token = previous.blob.stat.change_token if previous else None
                blob = await files.read_blob(path, if_changed_since=token)
                if blob is None or previous and blob == previous.blob:
                    return previous
        else:
            raise ValueError(f"Invalid Skill path: {path}")
        if len(blob.data) > self.file_system.limits.max_file_bytes:
            raise FileSystemError("limit_exceeded", f"Skill exceeds max_file_bytes: {path}")
        fields = skill_metadata(path, blob.data)
        skill = Skill(path, fields["name"], " ".join(fields["description"].split()), blob)
        self._entries[path] = skill
        return skill

    async def select(self, paths: tuple[RemePath, ...]) -> tuple[Skill, ...]:
        selected = []
        remaining = self.file_system.limits.max_total_read_bytes
        for path in paths:
            skill = self._entries.get(path)
            if not skill or path.is_within(CUSTOM):
                async with self._refresh_lock:
                    skill = await self._load(path)
            remaining -= len(skill.blob.data)
            if remaining < 0:
                raise FileSystemError("limit_exceeded", "Skills exceed max_total_read_bytes")
            selected.append(skill)
        return tuple(selected)

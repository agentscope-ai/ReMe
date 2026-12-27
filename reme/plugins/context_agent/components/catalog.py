"""Shared, localized Skill files for Context Agents on one file system."""

import asyncio
from dataclasses import dataclass

import yaml

from reme.app import Ref, register
from reme.core.component import BaseComponent
from reme.core.constants import SKILLS_DIR
from reme.core.prompt import PromptHandler
from reme.core.schema.file_path import (
    PathGrant,
    RemePath,
    portable_filename_key,
    validate_portable_filename,
)
from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.file_system import CallScope, FileSystem
from reme.plugins.file_system.documents.markdown import editable_frontmatter
from reme.plugins.file_system.schema.file_system import FileBlob

SKILL_ROOT = RemePath((SKILLS_DIR,))
BUILTIN = SKILL_ROOT.child("builtin")
CUSTOM = SKILL_ROOT.child("custom")


def skill_paths(refs) -> tuple[RemePath, ...]:
    """Resolve explicit references without searching the workspace or shadowing built-ins."""
    if not isinstance(refs, (list, tuple)) or not all(isinstance(ref, str) for ref in refs):
        raise TypeError("skills must be a list of skill names")
    paths = {}
    for ref in refs:
        root = CUSTOM if ref.startswith("custom/") else BUILTIN
        name = ref.removeprefix("custom/")
        validate_portable_filename(name)
        path = root.child(name).child("SKILL.md")
        previous = paths.setdefault(portable_filename_key(name), path)
        if previous != path:
            raise ValueError(f"Conflicting skills: {previous} and {path}")
    return tuple(paths.values())


@dataclass(frozen=True)
class Skill:
    path: RemePath
    name: str
    description: str
    blob: FileBlob


@register("local")
class SkillCatalog(BaseComponent):
    file_system = Ref(FileSystem)
    component_type = "skill_catalog"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._entries: dict[RemePath, Skill] = {}
        self._refresh_lock = asyncio.Lock()

    async def _start(self):
        self.prompt = PromptHandler(self.app.settings.language)
        # Read declarations without creating a dependency back to the agents.
        paths = {}
        for agent in self.app.config.components.get("context_agent", {}).values():
            owner = agent.backend.rpartition(".")[0]
            ref = agent.refs.get("skill_catalog", "default")
            if self.app.registry.component_name(self.component_type, ref, owner) == self.name:
                paths.update(dict.fromkeys(skill_paths(agent.settings.get("skills", ()))))
        for path in paths:
            try:
                await self._load(path)
            except (FileSystemError, ValueError, FileNotFoundError) as exc:
                # A broken file must not disable unrelated agents. Retry it before use.
                self.logger.warning(f"Cannot load {path}: {exc}")

    async def _close(self):
        self._entries.clear()

    async def _load(self, path: RemePath) -> Skill:
        previous = self._entries.get(path)
        name = path.parent.name
        if path.is_within(BUILTIN):
            blob = FileBlob.from_bytes(path, self.prompt.load_skill(name))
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
        try:
            fields, _ = editable_frontmatter(blob.data.decode())
        except (ValueError, yaml.YAMLError) as exc:
            raise ValueError(f"Invalid Skill header in {path}") from exc
        description = fields.get("description")
        if fields.get("name") != name or not isinstance(description, str) or not description.strip():
            raise ValueError(f"Expected name '{name}' and a non-empty description in {path}")
        skill = Skill(path, name, " ".join(description.split()), blob)
        self._entries[path] = skill
        return skill

    async def select(self, paths) -> tuple[Skill, ...]:
        """Pin immutable entries for the batch, including all its retries."""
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

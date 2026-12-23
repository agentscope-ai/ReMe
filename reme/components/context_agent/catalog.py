"""Shared, localized Skill files for Context Agents on one file system."""

import asyncio
from dataclasses import dataclass

import yaml

from ...constants import SKILLS_DIR
from ...core.component import BaseComponent
from ...core.registry import R
from ...enumeration import ComponentEnum
from ...schema.file_path import PathGrant, RemePath, portable_filename_key, validate_portable_filename
from ...schema.file_system import FileBlob, FileSystemError
from ...utils.prompt import PromptHandler
from ..file_system import CallScope, FileSystem
from ..index.markdown import editable_frontmatter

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
        name = ref.removeprefix(f"{root.name}/")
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


@R.register("local")
class SkillCatalog(BaseComponent):
    component_type = ComponentEnum.SKILL_CATALOG
    rebuild_on_dependency_change = True

    def __init__(self, *, file_system="default", **kwargs):
        super().__init__(**kwargs)
        self.file_system = self.bind(file_system, FileSystem, optional=False)
        self.prompt = PromptHandler(self.app_context.app_config.language)
        self._entries: dict[RemePath, Skill] = {}
        self._refresh_lock = asyncio.Lock()

    async def _start(self):
        # Declarations are available before the agents start. No reverse dependency.
        agents = self.app_context.components.get(ComponentEnum.CONTEXT_AGENT, {})
        paths = dict.fromkeys(path for a in agents.values() if a.skill_catalog.name == self.name for path in a.skills)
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
            blob = FileBlob(self.prompt.load_skill(name), None, None)
        elif path.is_within(CUSTOM):
            scope = CallScope([PathGrant(path, recursive=False)])
            async with self.file_system.files(scope=scope) as files:
                reliable = not files.capabilities(path).coarse_file_versions
                version = previous.blob.version if previous and reliable else None
                blob = await files.read_blob(path, if_changed_since=version)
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

"""Skill references and the selection contract shared by Context Agents."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from reme_app import Ref
from reme.core import BaseComponent
from reme.core.workspace.directories import SKILLS_DIR
from reme.core.schema.file_path import RemePath, portable_filename_key, validate_portable_filename
from reme.plugins.file_system import FileSystem
from reme.plugins.file_system.schema import FileBlob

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


class BaseSkillCatalog(BaseComponent, ABC):
    component_type = "skill_catalog"
    file_system = Ref(FileSystem)

    @abstractmethod
    async def select(self, paths: tuple[RemePath, ...]) -> tuple[Skill, ...]:
        """Pin immutable entries for one batch, including its retries."""

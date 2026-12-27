"""File-level tag indexes built from workspace frontmatter."""

from abc import abstractmethod
from typing import ClassVar, Literal, TypedDict

from pydantic import Field, field_validator

from reme.constants import DEFAULT_MEMORY_TAG_KEY
from reme.enumeration import ComponentEnum

from ... import CallScope
from ..base import IndexSettings, RecordIndex

TagOrderBy = Literal["tag", "file_count"]
TagOrder = Literal["asc", "desc"]
TagListItem = tuple[str, int]


class TagListResult(TypedDict):
    """One page of active tags and their indexed-file counts."""

    total_tags: int
    total_pages: int
    page: int
    range: tuple[int, int]
    items: list[TagListItem]


class TagSettings(IndexSettings):
    reserved_tag_keys: ClassVar[frozenset[str]] = frozenset()
    tag_key: str = DEFAULT_MEMORY_TAG_KEY
    max_tags_per_file: int = Field(default=20, gt=0, strict=True)
    max_tag_length: int = Field(default=64, gt=0, strict=True)

    @field_validator("tag_key")
    @classmethod
    def validate_tag_key(cls, value):
        tag_key = value.strip()
        if not tag_key:
            raise ValueError("tag_key must be a non-empty string")
        if tag_key in cls.reserved_tag_keys:
            raise ValueError(f"tag_key must not be a reserved frontmatter key: {tag_key!r}")
        return tag_key


class BaseTagIndex(RecordIndex):
    """A rebuildable index of normalized frontmatter tags."""

    component_type = ComponentEnum.TAG_INDEX
    snapshot_kind = "tag"
    settings_model = TagSettings

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._tag_key = self.settings.tag_key
        self.max_tags_per_file = self.settings.max_tags_per_file
        self.max_tag_length = self.settings.max_tag_length

    @staticmethod
    def _positive_int(name: str, value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
        return value

    @property
    def tag_key(self) -> str:
        """Frontmatter field from which this index derives tags."""
        return self._tag_key

    @property
    @abstractmethod
    def n_files(self) -> int:
        """Return the number of files that currently have indexed tags."""

    @abstractmethod
    def normalize_tags(self, value: object) -> list[str]:
        """Return canonical tags according to this index's configured limits."""

    @abstractmethod
    def normalize_query_tags(self, value: object) -> list[str]:
        """Return canonical lookup tags without per-file count limits."""

    @abstractmethod
    async def paths_for_tags(self, tags: object, *, match_all: bool = True) -> list[str]:
        """Return sorted paths matching all or any normalized tags."""

    @abstractmethod
    async def tags_for_path(self, path: str) -> list[str]:
        """Return normalized tags for one workspace-relative path."""

    @abstractmethod
    async def list_tags(
        self,
        *,
        scope: CallScope,
        page: int = 1,
        order_by: TagOrderBy = "tag",
        order: TagOrder | None = None,
        page_size: int = 100,
    ) -> TagListResult:
        """Count tags in current files readable within the supplied scope."""

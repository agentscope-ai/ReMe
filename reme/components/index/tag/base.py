"""File-level tag indexes built from workspace frontmatter."""

from abc import abstractmethod
from typing import ClassVar, Literal, TypedDict

from ..base import RecordIndex
from ...file_system import CallScope
from ....constants import DEFAULT_MEMORY_TAG_KEY
from ....enumeration import ComponentEnum
from ....schema.file_path import RemePath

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


class BaseTagIndex(RecordIndex):
    """A rebuildable index of normalized frontmatter tags."""

    component_type = ComponentEnum.TAG_INDEX
    snapshot_kind = "tag"
    reserved_tag_keys: ClassVar[frozenset[str]] = frozenset()

    def __init__(
        self,
        tag_key: object = DEFAULT_MEMORY_TAG_KEY,
        max_tags_per_file: int = 20,
        max_tag_length: int = 64,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._tag_key = self._validate_tag_key(tag_key)
        self.max_tags_per_file = self._positive_int("max_tags_per_file", max_tags_per_file)
        self.max_tag_length = self._positive_int("max_tag_length", max_tag_length)

    @staticmethod
    def _positive_int(name: str, value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
        return value

    @property
    def tag_key(self) -> str:
        """Frontmatter field from which this index derives tags."""
        return self._tag_key

    def _validate_tag_key(self, value: object) -> str:
        """Validate and normalize the configured frontmatter tag field."""
        if not isinstance(value, str) or not value.strip():
            raise ValueError("tag_key must be a non-empty string")
        tag_key = value.strip()
        if tag_key in self.reserved_tag_keys:
            raise ValueError(f"tag_key must not be a reserved frontmatter key: {tag_key!r}")
        return tag_key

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

    def scoped_sources(self, names, *, scope):
        """Resolve authorized tag matches to their indexed source versions."""
        for name in names:
            path = RemePath.from_relative(name)
            if scope.allows(path) and (source := self.sources.get(str(path))):
                yield path, source

    async def live_paths(self, names, *, scope):
        # Capture one generation before I/O and drop records replaced during the checks.
        selected = list(self.scoped_sources(names, scope=scope))
        visible = []
        async with self.file_system.files(scope=scope) as files:
            for path, source in selected:
                if await self.source_is_current(files, path, source):
                    visible.append((path, source))
        return [path for path, source in visible if self.sources.get(str(path)) is source]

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

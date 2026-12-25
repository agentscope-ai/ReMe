"""In-memory tag index derived from ``FileNode.front_matter``."""

from .base import BaseTagIndex, TagListItem, TagListResult, TagOrder, TagOrderBy
from ....core.registry import R
from ....schema import FileFrontMatter


@R.register("local")
class LocalTagIndex(BaseTagIndex):
    """Maintain bidirectional path/tag relationships without separate source I/O."""

    reserved_tag_keys = frozenset(FileFrontMatter.model_fields) | {
        "kind",
        "session_id",
        "working_directories",
        "project_names",
        "project_name",
        "topic_name",
        "harness",
        "resource_path",
        "source_ranges",
        "source_conversation",
        "source_resource",
        "status",
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.path_to_tags: dict[str, tuple[str, ...]] = {}
        self.tag_to_paths: dict[str, set[str]] = {}

    @property
    def n_files(self) -> int:
        return len(self.path_to_tags)

    def _normalize_tags(self, value: object, *, limit: int | None) -> list[str]:
        """Normalize a strict tag list, optionally limiting the result count."""
        if not isinstance(value, list):
            return []
        result: list[str] = []
        seen: set[str] = set()
        for item in value:
            if isinstance(item, bool) or not isinstance(item, (str, int)):
                continue
            raw = "_".join(str(item).split())
            if not raw or len(raw) > self.max_tag_length:
                continue
            if not any(char.isalnum() for char in raw):
                continue
            canonical = raw.casefold()
            if canonical in seen:
                continue
            seen.add(canonical)
            result.append(canonical)
            if limit is not None and len(result) >= limit:
                break
        return result

    def normalize_tags(self, value: object) -> list[str]:
        """Normalize frontmatter tags according to the per-file count limit."""
        return self._normalize_tags(value, limit=self.max_tags_per_file)

    def normalize_query_tags(self, value: object) -> list[str]:
        """Normalize lookup tags without truncating the query expression."""
        return self._normalize_tags(value, limit=None)

    @property
    def header(self):
        return {
            **super().header,
            "tag_key": self.tag_key,
            "max_tags_per_file": self.max_tags_per_file,
            "max_tag_length": self.max_tag_length,
        }

    def make_record(self, path, blob):
        fields = blob.fields
        return {
            "path": path.relative,
            "version": blob.version,
            "header_hash": blob.header_hash,
            "tags": self.normalize_tags((fields.model_extra or {}).get(self.tag_key)),
        }

    def update_record(self, path, blob, previous):
        if previous["header_hash"] == blob.header_hash:
            return {**previous, "version": blob.version}
        return self.make_record(path, blob)

    def prepare_record(self, row):
        return tuple(row["tags"]) if row else ()

    def project(self, updates, *, replace):
        if replace:
            self.path_to_tags.clear()
            self.tag_to_paths.clear()
        for path, tags in updates.items():
            if self.path_to_tags.get(path, ()) == tags:
                continue
            for tag in self.path_to_tags.pop(path, ()):
                paths = self.tag_to_paths[tag]
                paths.remove(path)
                if not paths:
                    del self.tag_to_paths[tag]
            if tags:
                self.path_to_tags[path] = tags
            for tag in tags:
                self.tag_to_paths.setdefault(tag, set()).add(path)

    async def paths_for_tags(self, tags: object, *, match_all: bool = True) -> list[str]:
        if match_all and isinstance(tags, list):
            # Check each required term through the overridable normalizer. A batch
            # result cannot distinguish a dropped term from a duplicate alias.
            normalized = set()
            for tag in tags:
                terms = self.normalize_query_tags([tag])
                if not terms:
                    return []
                normalized.update(terms)
        else:
            normalized = self.normalize_query_tags(tags)
        if not normalized:
            return []
        postings = [self.tag_to_paths.get(tag, set()) for tag in normalized]
        matches = set.intersection(*postings) if match_all else set.union(*postings)
        return sorted(matches)

    async def tags_for_path(self, path: str) -> list[str]:
        return list(self.path_to_tags.get(path, ()))

    async def list_tags(
        self,
        *,
        page: int = 1,
        order_by: TagOrderBy = "tag",
        order: TagOrder | None = None,
        page_size: int = 100,
        visible=None,
    ) -> TagListResult:
        """Return a deterministic page of active tags, counts, and its 1-based range."""
        page = self._positive_int("page", page)
        page_size = self._positive_int("page_size", page_size)
        if page_size > 1000:
            raise ValueError("page_size must be less than or equal to 1000")

        if not isinstance(order_by, str):
            raise ValueError("order_by must be one of ['file_count', 'tag']")
        order_by = order_by.lower()
        if order_by not in {"tag", "file_count"}:
            raise ValueError("order_by must be one of ['file_count', 'tag']")
        if order is None:
            order = "asc" if order_by == "tag" else "desc"
        if not isinstance(order, str):
            raise ValueError("order must be one of ['asc', 'desc']")
        order = order.lower()
        if order not in {"asc", "desc"}:
            raise ValueError("order must be one of ['asc', 'desc']")

        items: list[TagListItem] = [
            (tag, count)
            for tag, paths in self.tag_to_paths.items()
            if (count := len(paths if visible is None else paths & visible))
        ]

        if order_by == "tag":
            items.sort(key=lambda item: item[0], reverse=order == "desc")
        else:
            direction = 1 if order == "asc" else -1
            items.sort(key=lambda item: (direction * item[1], item[0]))

        total_tags = len(items)
        total_pages = (total_tags + page_size - 1) // page_size
        start = (page - 1) * page_size
        page_items = items[start : start + page_size]
        item_range = (start + 1, start + len(page_items)) if page_items else (0, 0)
        return {
            "total_tags": total_tags,
            "total_pages": total_pages,
            "page": page,
            "range": item_range,
            "items": page_items,
        }

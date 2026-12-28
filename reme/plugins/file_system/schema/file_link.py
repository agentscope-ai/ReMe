"""Links between workspace documents and the scopes used to query them."""

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class FileLink(BaseModel):
    """A workspace-relative graph edge resolved from a document link."""

    model_config = ConfigDict(extra="forbid")
    source_path: str = Field(default=..., description="source file path relative to workspace root")
    target_path: str = Field(default=..., description="target file path relative to workspace root")
    target_anchor: str | None = Field(default=None, description="Heading, block, or line anchor (text after '#')")


class LinkScopeEnum(str, Enum):
    """Which subset of edges a link query should return.

    A file-graph edge is **real** when both endpoints are indexed nodes,
    and **virtual** (dangling / pending) when one endpoint is a placeholder
    — a path referenced by a wikilink but never upserted, or upserted
    then deleted.
    """

    REAL = "real"

    VIRTUAL = "virtual"

    ALL = "all"

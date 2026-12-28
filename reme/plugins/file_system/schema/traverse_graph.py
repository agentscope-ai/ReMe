"""Public response schemas for wikilink graph traversal."""

from typing import Literal

from pydantic import BaseModel, Field

from reme.core.schema.file_path import RemeUri


class TraverseGraphNode(BaseModel):
    """One indexed file or unresolved wikilink target in a traversal result."""

    id: RemeUri = Field(description="Same URI as path")
    path: RemeUri
    name: str = Field(default="", description="Document name from frontmatter")
    description: str = Field(default="", description="Document description from frontmatter")
    depth: int = Field(ge=0, description="Shortest hop distance from any seed")
    indexed: bool = Field(description="Whether the target has an indexed FileNode")


class TraverseGraphEdge(BaseModel):
    """One directed wikilink, preserving its original source and target."""

    source: RemeUri
    target: RemeUri
    target_anchor: str | None = Field(default=None, description="Optional heading, block, or line anchor")
    depth: int = Field(ge=1, description="Traversal depth at which this edge was first reached")


class TraverseGraph(BaseModel):
    """A bounded wikilink graph rooted at one or more workspace paths."""

    version: Literal[2] = 2
    seeds: list[RemeUri]
    depth: int = Field(ge=0, description="Requested hop limit")
    direction: Literal["forward", "backward", "both"]
    nodes: list[TraverseGraphNode]
    edges: list[TraverseGraphEdge]

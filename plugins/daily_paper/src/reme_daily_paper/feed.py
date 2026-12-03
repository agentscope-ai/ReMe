"""Publish changed Hugging Face papers to the configured event inboxes."""

import json
from pathlib import Path

import httpx
from pydantic import BaseModel, Field, computed_field

from reme.schema import ResourceMetadata
from reme.schema.resource_metadata import RESOURCE_METADATA_FILENAME
from reme.steps.proactive.connector.base import BaseConnectorStep
from reme.utils.files.workspace_files import WorkspaceFiles

ARXIV_ID = r"^[0-9]{4}\.[0-9]{4,5}(v[1-9][0-9]*)?$"


class Paper(BaseModel):
    """The source facts used to identify material changes across polls."""

    arxiv_id: str = Field(pattern=ARXIV_ID)
    title: str = Field(min_length=1)
    summary: str
    authors: list[str]
    published_at: str | None
    github_repo: str | None
    project_page: str | None

    @computed_field
    @property
    def url(self) -> str:
        """Keep the primary paper link with every source record."""
        return f"https://arxiv.org/abs/{self.arxiv_id}"

    @classmethod
    def from_feed(cls, entry: dict):
        """Normalize the nested paper object in one Daily Papers entry."""
        paper = entry["paper"]
        return cls(
            arxiv_id=paper["id"],
            title=paper["title"],
            summary=paper.get("summary") or entry.get("summary") or "",
            authors=[author["name"] for author in (paper.get("authors") or []) if author.get("name")],
            published_at=paper.get("publishedAt"),
            github_repo=paper.get("githubRepo"),
            project_page=paper.get("projectPage"),
        )


class PaperFeedStep(BaseConnectorStep):
    """Poll the recent feed and rebuild comparison state from published resource packages."""

    source = "hf_papers"
    description = "New or updated Hugging Face papers. Read papers.jsonl for abstracts, identifiers and links."

    def fetch_papers(self) -> list[Paper]:
        """Read one bounded public feed response off the event loop."""
        with httpx.stream(
            "GET",
            "https://huggingface.co/api/daily_papers",
            params={"limit": 100},
            timeout=30,
            follow_redirects=True,
        ) as response:
            response.raise_for_status()
            payload = bytearray()
            for chunk in response.iter_bytes():
                payload.extend(chunk)
                if len(payload) > self.max_file_bytes():
                    raise ValueError("Daily Papers feed exceeds max_file_bytes")
        entries = json.loads(payload)
        if not isinstance(entries, list):
            raise ValueError("Expected a Daily Papers list")
        return [Paper.from_feed(entry) for entry in entries]

    def collect(self, directory: Path) -> list[dict]:
        papers = {paper.arxiv_id: paper for paper in self.fetch_papers()}
        if not papers:
            return []
        files = WorkspaceFiles(self.workspace_path)
        latest = {}
        for manifest in directory.parent.parent.glob(f"*/*/{RESOURCE_METADATA_FILENAME}"):
            source_file = manifest.with_name("papers.jsonl")
            self.require_paths(manifest, source_file)
            stamp = ResourceMetadata.model_validate_json(files.read(manifest)).created_at
            for row in files.iter_jsonl(source_file):
                identifier = row["arxiv_id"]
                if identifier in papers and (identifier not in latest or stamp > latest[identifier][0]):
                    latest[identifier] = stamp, Paper.model_validate(row)
        changed = [paper for key, paper in papers.items() if key not in latest or paper != latest[key][1]]
        if not changed:
            return []
        payload = "".join(paper.model_dump_json() + "\n" for paper in changed)
        if len(payload.encode()) > self.max_file_bytes():
            raise ValueError("Paper resource exceeds max_file_bytes")
        files.write(directory / "papers.jsonl", payload)
        return [{"path": "papers.jsonl"}]

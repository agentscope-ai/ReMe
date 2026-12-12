"""Public fields available through service_info."""

from typing import Literal
from pydantic import BaseModel, ConfigDict


class LocationCapability(BaseModel):
    version: Literal[1] = 1


class ClientInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    workspace_dir: str | None = None
    timezone: str | None = None
    daily_dir: str | None = None
    digest_dir: str | None = None
    resource_dir: str | None = None
    project_dir: str | None = None
    tag_key: str | None = None
    jobs: list[str] | None = None
    location: LocationCapability | None = None
    speech_revision: str | None = None
    launch_config: dict | None = None
    job_status: dict | None = None

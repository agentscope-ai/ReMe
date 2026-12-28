from dataclasses import dataclass, field

from .job import now, uid


@dataclass(frozen=True)
class RuntimeEvent:
    type: str
    app_name: str
    attributes: dict
    origin: dict = field(default_factory=dict)
    event_id: str = field(default_factory=uid)
    occurred_at: str = field(default_factory=now)
    schema_version: int = 1

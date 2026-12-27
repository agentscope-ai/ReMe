"""Control, delivery and error contracts for scoped inboxes."""

from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict


class AgentSettings(BaseModel):
    """User-editable fields in an agent's agent.json."""

    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    enabled: bool = True


@dataclass(frozen=True)
class Delivery:
    """One indivisible queue entry, or a sampled observation without a receipt."""

    ref: dict | None
    items: list[dict]
    end_batch: bool = False
    long_lines: dict[str, bytes] | None = None


class ExpiredSession(ValueError):
    """The stored evidence no longer matches its session record."""

"""Public reminder fields. Ownership and receipts belong to the Inbox."""

from typing import Literal

from pydantic import BaseModel, ConfigDict


class Notice(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True, str_min_length=1)
    priority: Literal["P0", "P1", "P2"]
    content: str

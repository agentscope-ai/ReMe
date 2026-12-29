"""Job input, final response and data/done events."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .common import FlowError


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class Response(BaseModel):
    success: bool = True
    answer: Any = None
    metadata: dict = Field(default_factory=dict)

    def fail(self, error: FlowError):
        self.success = False
        self.answer = None
        self.metadata["error"] = error.detail()
        return self


class JobChunk(BaseModel):
    event: Literal["data", "done"] = "data"
    data: Any = None

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


def uid():
    return uuid4().hex


def now():
    return datetime.now(UTC).isoformat()


class FlowError(Exception):
    def __init__(self, code: str, message: str = "", *, retryable=False):
        self.code = code
        self.retryable = retryable
        super().__init__(message or code)

    def detail(self):
        return {"code": self.code, "message": str(self), "retryable": self.retryable}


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


class StreamChunk(BaseModel):
    event: Literal["data", "done"] = "data"
    data: Any = None

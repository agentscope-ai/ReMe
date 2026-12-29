"""Strict value types shared by public requests and backend policies."""

from datetime import UTC, datetime
from typing import Annotated
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

PositiveInt = Annotated[int, Field(strict=True, gt=0)]
Timeout = Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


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

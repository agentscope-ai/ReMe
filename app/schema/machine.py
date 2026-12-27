from typing import Literal

from pydantic import Field, field_validator

from .job import Request

Section = Literal["system", "cpu", "memory", "swap", "gpu", "disk", "network"]


class MachineStatusRequest(Request):
    sections: list[Section] | None = Field(None, min_length=1)

    @field_validator("sections")
    @classmethod
    def unique(cls, v):
        if v and len(set(v)) != len(v):
            raise ValueError("duplicate section")
        return v

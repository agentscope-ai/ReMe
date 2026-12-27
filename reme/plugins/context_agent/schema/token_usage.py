"""Backend-neutral token accounting contracts."""

from typing import Any

from pydantic import BaseModel, Field, computed_field


class TokenUsage(BaseModel):
    """Portable token usage reported for one completed agent invocation.

    Only the provider's top-level input and output counters are retained.
    Provider-specific cache and reasoning breakdowns are intentionally
    excluded, so values may not share identical billing semantics across
    providers. ``total_tokens`` is always their derived sum.
    """

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)

    @computed_field
    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @classmethod
    def from_provider(cls, usage: Any) -> "TokenUsage":
        """Read the same counters from native SDK objects and JSON records."""
        return cls.model_validate(usage, from_attributes=True)

    @classmethod
    def combine(cls, usages: list["TokenUsage"]) -> "TokenUsage":
        """Combine completed model calls into one full-invocation usage."""
        return cls(
            input_tokens=sum(item.input_tokens for item in usages),
            output_tokens=sum(item.output_tokens for item in usages),
        )

"""Base component for Anthropic-compatible subprocess endpoints."""

from abc import abstractmethod

from reme.core.component import BaseComponent
from reme.enumeration import ComponentEnum


class BaseAnthropicRelay(BaseComponent):
    """Provide a local Anthropic API endpoint to agent wrappers."""

    component_type = ComponentEnum.ANTHROPIC_RELAY

    @property
    @abstractmethod
    def endpoint(self) -> str:
        """Return the base URL for the running relay."""

    @abstractmethod
    def bind_endpoint(self, host: str, port: int, *, tls: bool) -> str:
        """Record the listener address and return the private route prefix."""

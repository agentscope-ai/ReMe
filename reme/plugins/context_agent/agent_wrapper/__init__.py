"""The AgentScope wrapper is available only with its optional SDK."""

from importlib.util import find_spec
from typing import TYPE_CHECKING

from .base import BaseAgentWrapper
from .claude_code import CcAgentWrapper, CcFileSessionStore
from .codex import CodexAgentWrapper

__all__ = ["BaseAgentWrapper", "CcAgentWrapper", "CcFileSessionStore", "CodexAgentWrapper"]

if TYPE_CHECKING:
    from .agentscope import AsAgentWrapper as AsAgentWrapper
elif find_spec("agentscope") is not None:
    __all__ += ["AsAgentWrapper"]

    def __getattr__(name: str):
        if name == "AsAgentWrapper":
            from .agentscope import AsAgentWrapper

            return AsAgentWrapper
        raise AttributeError(name)


def __dir__() -> list[str]:
    return sorted(globals().keys() | set(__all__))

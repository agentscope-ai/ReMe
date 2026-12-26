"""Unified agent wrapper component with swappable backends."""

from importlib.util import find_spec

from .base import BaseAgentWrapper
from .claude_code import CcAgentWrapper, CcFileSessionStore
from .codex import CodexAgentWrapper

__all__ = [
    "BaseAgentWrapper",
    "CcAgentWrapper",
    "CcFileSessionStore",
    "CodexAgentWrapper",
]

if find_spec("agentscope") is not None:
    from .agentscope import AsAgentWrapper

    __all__ += ["AsAgentWrapper"]

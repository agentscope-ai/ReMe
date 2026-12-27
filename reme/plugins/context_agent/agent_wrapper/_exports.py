"""Expose the optional AgentScope wrapper only when its SDK is installed."""

from importlib.util import find_spec

OPTIONAL = ["AsAgentWrapper"] if find_spec("agentscope") is not None else []


def __getattr__(name: str):
    if name == "AsAgentWrapper" and name in OPTIONAL:
        from .agentscope import AsAgentWrapper

        return AsAgentWrapper
    raise AttributeError(name)

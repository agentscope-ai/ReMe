"""MoonshotAsLLM provider backend."""

from agentscope.credential import MoonshotCredential

from ....core.registry import R
from .base import BaseAsLLM


@R.register("moonshot")
class MoonshotAsLLM(BaseAsLLM):
    """Moonshot chat model wrapper."""

    credential_cls = MoonshotCredential

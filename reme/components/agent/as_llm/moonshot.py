"""MoonshotAsLLM provider backend."""

from agentscope.credential import MoonshotCredential

from ....core.registry import R
from .base import ClientAsLLM


@R.register("moonshot")
class MoonshotAsLLM(ClientAsLLM):
    """Moonshot chat model wrapper."""

    credential_cls = MoonshotCredential
    provider_name = "Moonshot"

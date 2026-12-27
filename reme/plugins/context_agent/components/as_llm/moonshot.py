"""MoonshotAsLLM provider backend."""

from agentscope.credential import MoonshotCredential

from reme.app import register

from .base import ClientAsLLM


@register("moonshot")
class MoonshotAsLLM(ClientAsLLM):
    """Moonshot chat model wrapper."""

    credential_cls = MoonshotCredential
    provider_name = "Moonshot"

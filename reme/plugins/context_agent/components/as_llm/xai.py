"""XAIAsLLM provider backend."""

from agentscope.credential import XAICredential

from reme.app import register

from .base import BaseAsLLM


@register("xai")
class XAIAsLLM(BaseAsLLM):
    """xAI chat model wrapper."""

    credential_cls = XAICredential

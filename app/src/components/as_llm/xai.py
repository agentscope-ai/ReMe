"""XAIAsLLM provider backend."""

from agentscope.credential import XAICredential

from ...core.registry import register
from .base import BaseAsLLM


@register("xai")
class XAIAsLLM(BaseAsLLM):
    """xAI chat model wrapper."""

    credential_cls = XAICredential

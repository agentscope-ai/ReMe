"""GeminiAsLLM provider backend."""

from agentscope.credential import GeminiCredential

from reme.app import register

from .base import BaseAsLLM


@register("gemini")
class GeminiAsLLM(BaseAsLLM):
    """Gemini chat model wrapper."""

    credential_cls = GeminiCredential

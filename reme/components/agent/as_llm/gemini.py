"""GeminiAsLLM provider backend."""

from agentscope.credential import GeminiCredential

from ....core.registry import R
from .base import BaseAsLLM


@R.register("gemini")
class GeminiAsLLM(BaseAsLLM):
    """Gemini chat model wrapper."""

    credential_cls = GeminiCredential

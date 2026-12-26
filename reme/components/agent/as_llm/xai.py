"""XAIAsLLM provider backend."""

from agentscope.credential import XAICredential

from ....core.registry import R
from .base import BaseAsLLM


@R.register("xai")
class XAIAsLLM(BaseAsLLM):
    """xAI chat model wrapper."""

    credential_cls = XAICredential

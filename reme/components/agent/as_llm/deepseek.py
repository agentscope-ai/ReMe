"""DeepSeekAsLLM provider backend."""

from agentscope.credential import DeepSeekCredential

from ....core.registry import R
from .base import BaseAsLLM


@R.register("deepseek")
class DeepSeekAsLLM(BaseAsLLM):
    """DeepSeek chat model wrapper."""

    credential_cls = DeepSeekCredential

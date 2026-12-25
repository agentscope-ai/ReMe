"""DeepSeekAsLLM provider backend."""

from agentscope.credential import DeepSeekCredential

from ....core.registry import R
from .base import ClientAsLLM


@R.register("deepseek")
class DeepSeekAsLLM(ClientAsLLM):
    """DeepSeek chat model wrapper."""

    credential_cls = DeepSeekCredential
    provider_name = "DeepSeek"

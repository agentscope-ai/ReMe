"""DeepSeekAsLLM provider backend."""

from agentscope.credential import DeepSeekCredential

from ...core.registry import register
from .base import ClientAsLLM


@register("deepseek")
class DeepSeekAsLLM(ClientAsLLM):
    """DeepSeek chat model wrapper."""

    credential_cls = DeepSeekCredential
    provider_name = "DeepSeek"

"""DashScopeAsLLM provider backend."""

from agentscope.credential import DashScopeCredential

from ...core.registry import register
from .base import ClientAsLLM


@register("dashscope")
class DashScopeAsLLM(ClientAsLLM):
    """DashScope chat model wrapper."""

    credential_cls = DashScopeCredential
    provider_name = "DashScope"

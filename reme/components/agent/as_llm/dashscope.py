"""DashScopeAsLLM provider backend."""

from agentscope.credential import DashScopeCredential

from ....core.registry import R
from .base import BaseAsLLM


@R.register("dashscope")
class DashScopeAsLLM(BaseAsLLM):
    """DashScope chat model wrapper."""

    credential_cls = DashScopeCredential

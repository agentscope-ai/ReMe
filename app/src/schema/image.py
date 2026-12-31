"""Image previews rendered by the host and agent adapters."""

from .common import PositiveInt, StrictModel


class ViewImageResult(StrictModel):
    image_url: str
    width: PositiveInt
    height: PositiveInt

"""Image previews rendered by the host and agent adapters."""

from .validation import PositiveInt, StrictModel


class ViewImageResult(StrictModel):
    image_url: str
    width: PositiveInt
    height: PositiveInt

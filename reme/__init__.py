"""Import the application only when requested."""

from typing import TYPE_CHECKING

from ._version import __version__

__all__ = ["ReMe", "__version__"]

if TYPE_CHECKING:
    from .core.application import ReMe
else:

    def __getattr__(name: str):
        if name == "ReMe":
            from .core.application import ReMe

            return ReMe
        raise AttributeError(name)


def __dir__() -> list[str]:
    return sorted(globals().keys() | set(__all__))

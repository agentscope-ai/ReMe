"""Load the application only when the caller requests ReMe."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .application import ReMe


def __getattr__(name: str) -> "type[ReMe]":
    if name == "ReMe":
        from .application import ReMe

        return ReMe
    raise AttributeError(name)

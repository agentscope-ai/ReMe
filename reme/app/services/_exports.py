"""Keep FastAPI and Starlette out of embedded jobs and local CLI imports."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .http import HttpService


def __dir__() -> list[str]:
    from .. import services

    return sorted(vars(services).keys() | set(services.__all__))


def __getattr__(name: str) -> "type[HttpService]":
    if name == "HttpService":
        from .http import HttpService

        return HttpService
    raise AttributeError(name)

"""Startup banner with ASCII logo and service metadata."""

import colorsys
import importlib.metadata
import random
from typing import TYPE_CHECKING

import httpx
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .._version import __version__
from ..constants import normalize_connect_host

if TYPE_CHECKING:
    from .base import BaseService


def _service_url(host: str, port: int, path: str = "") -> str:
    """Build the advertised service URL, bracketing IPv6 literals such as ``::1``."""
    return str(httpx.URL(scheme="http", host=normalize_connect_host(host), port=port, path=path))


def get_version(package_name: str) -> str:
    """Return installed package version, or empty string if not installed."""
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return ""


def _hsv_rgb(h: float, s: float = 0.85, v: float = 0.98) -> tuple[int, int, int]:
    """HSV → 0-255 RGB tuple. High saturation+value keeps colors vibrant."""
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, s, v)
    return int(r * 255), int(g * 255), int(b * 255)


def print_logo(app_name: str, service: "BaseService") -> None:
    """Print rainbow ASCII logo and runtime config (backend, URL, versions).

    Color: each startup picks a random hue rotation; both horizontal
    (across each line) and vertical (line-to-line) sweep ~half the
    hue wheel, so the banner shows a fresh multi-color rainbow gradient
    every run.
    """
    ascii_art = [
        r" ██████╗  ███████╗ ███╗   ███╗ ███████╗ ",
        r" ██╔══██╗ ██╔════╝ ████╗ ████║ ██╔════╝ ",
        r" ██████╔╝ █████╗   ██╔████╔██║ █████╗   ",
        r" ██╔══██╗ ██╔══╝   ██║╚██╔╝██║ ██╔══╝   ",
        r" ██║  ██║ ███████╗ ██║ ╚═╝ ██║ ███████╗ ",
        r" ╚═╝  ╚═╝ ╚══════╝ ╚═╝     ╚═╝ ╚══════╝ ",
    ]

    hue_base = random.random()  # random starting hue per startup
    horizontal_span = 0.5  # half the wheel left-to-right
    vertical_shift = 0.08  # small per-line nudge for 2D rainbow

    logo_text = Text()
    for line_idx, line in enumerate(ascii_art):
        line_len = max(1, len(line) - 1)
        line_hue_start = hue_base + line_idx * vertical_shift
        for i, char in enumerate(line):
            ratio = i / line_len
            r, g, b = _hsv_rgb(line_hue_start + horizontal_span * ratio)
            logo_text.append(char, style=f"bold rgb({r},{g},{b})")
        logo_text.append("\n")

    info_table = Table.grid(padding=(0, 1))
    info_table.add_column(style="bold", justify="center")
    info_table.add_column(style="bold cyan", justify="left")
    info_table.add_column(style="white", justify="left")

    info_table.add_row("📦", "Backend:", service.backend)
    if service.backend == "http":
        info_table.add_row("🔗", "URL:", Text(_service_url(service.host, service.port)))
        if service.mcp_enabled:
            info_table.add_row("🚌", "MCP:", Text(_service_url(service.host, service.port, service.mcp_path)))
        info_table.add_row("📚", "FastAPI:", Text(get_version("fastapi"), style="dim"))
        if service.mcp_enabled:
            info_table.add_row("📚", "FastMCP:", Text(get_version("fastmcp"), style="dim"))
    elif service.backend == "mcp":
        info_table.add_row("🚌", "Transport:", service.transport)
        info_table.add_row("🔗", "URL:", Text(_service_url(service.host, service.port, service.mcp_path)))
        info_table.add_row("📚", "FastMCP:", Text(get_version("fastmcp"), style="dim"))

    info_table.add_row("🚀", "ReMe:", Text(__version__, style="dim"))

    panel = Panel(
        Group(logo_text, info_table),
        title=app_name,
        title_align="left",
        border_style="dim",
        padding=(1, 4),
        expand=False,
    )

    Console().print(Group("\n", panel, "\n"))

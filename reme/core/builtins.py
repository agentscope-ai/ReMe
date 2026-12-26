"""Finish registering built-ins once, under Python's module import lock."""

from importlib import import_module

from .. import components

for package in components.__all__:
    import_module(f"reme.components.{package}")
for package in ("components.client.http", "components.client.mcp", "jobs", "steps", "services.http", "services.mcp"):
    import_module(f"reme.{package}")

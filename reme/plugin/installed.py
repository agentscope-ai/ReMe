"""Installed distributions, read-only manifest inspection and local pip operations."""

import subprocess
import sys
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

from ..core.entry_point import PLUGIN_ENTRY_POINT_GROUP
from .manifest import PLUGIN_MANIFEST, PluginManifest, load_package_manifest, parse_plugin_manifest


@dataclass(frozen=True)
class InstalledPlugin:
    """Package metadata for one installed ``reme.plugins`` entry point."""

    name: str
    target: str
    distribution: str
    version: str
    entry: metadata.EntryPoint

    @property
    def format(self) -> str:
        """Identify package manifests and unsupported object entry points without imports."""
        return "manifest" if ":" not in self.target else "unsupported"


def installed_plugins() -> list[InstalledPlugin]:
    """Discover installed plugins without importing their packages."""
    entries = metadata.entry_points().select(group=PLUGIN_ENTRY_POINT_GROUP)
    plugins: list[InstalledPlugin] = []
    for entry in entries:
        distribution = getattr(entry, "dist", None)
        dist_name = distribution.metadata.get("Name", "") if distribution is not None else ""
        version = distribution.version if distribution is not None else ""
        plugins.append(
            InstalledPlugin(
                name=entry.name,
                target=entry.value,
                distribution=dist_name or "unknown",
                version=version or "unknown",
                entry=entry,
            ),
        )
    return sorted(plugins, key=lambda item: (item.name, item.distribution, item.target))


def select_plugin(name: str) -> InstalledPlugin:
    matches = [plugin for plugin in installed_plugins() if plugin.name == name]
    if not matches:
        raise ValueError(f"Plugin '{name}' is not installed")
    if len(matches) > 1:
        providers = ", ".join(f"{plugin.distribution} ({plugin.target})" for plugin in matches)
        raise ValueError(f"Plugin '{name}' has multiple installed providers: {providers}")
    return matches[0]


def _installed_manifest(plugin: InstalledPlugin) -> PluginManifest:
    if plugin.format != "manifest":
        raise ValueError(f"Plugin '{plugin.name}' requires a package-only entry point and plugin.yaml")
    distribution = getattr(plugin.entry, "dist", None)
    if distribution is not None:
        relative = Path(*plugin.target.split(".")).joinpath(PLUGIN_MANIFEST)
        path = Path(distribution.locate_file(relative))
        if path.is_file():
            return parse_plugin_manifest(path.read_text(encoding="utf-8"), plugin_name=plugin.name)
    # Editable installs may not expose package data through ``locate_file``.
    # Importlib resources then has to import the package, whose ``__init__``
    # may contain registration side effects.
    from ..core.registry import R

    with R.preserve(allow_mutation=True):
        return load_package_manifest(plugin.target, plugin_name=plugin.name)


def plugin_details(plugin: InstalledPlugin) -> dict:
    details = {
        "name": plugin.name,
        "distribution": plugin.distribution,
        "version": plugin.version,
        "format": plugin.format,
        "target": plugin.target,
        "backends": [],
        "default_jobs": [],
    }
    manifest = _installed_manifest(plugin)
    details["backends"] = list(manifest.backends)
    jobs = manifest.application_defaults.get("jobs") or {}
    details["default_jobs"] = list(jobs) if isinstance(jobs, dict) else []
    return details


def _run_pip(arguments: list[str]) -> int:
    command = [sys.executable, "-m", "pip", *arguments]
    try:
        return subprocess.run(command, check=False).returncode
    except OSError as exc:
        raise RuntimeError(f"Unable to run pip with {sys.executable}: {exc}") from exc


def install(target: str, *, editable: bool, upgrade: bool) -> int:
    arguments = ["install"]
    if editable:
        arguments.append("--editable")
    if upgrade:
        arguments.append("--upgrade")
    return _run_pip([*arguments, target])


def providers_in_distribution(plugin: InstalledPlugin) -> list[str]:
    """Identify additional plugins affected by uninstalling this package."""
    if plugin.distribution == "unknown":
        raise ValueError(f"Cannot determine the distribution that provides plugin '{plugin.name}'")
    return [
        candidate.name
        for candidate in installed_plugins()
        if candidate.distribution == plugin.distribution and candidate.name != plugin.name
    ]


def uninstall(plugin: InstalledPlugin, *, yes: bool) -> int:
    arguments = ["uninstall"]
    if yes:
        arguments.append("--yes")
    return _run_pip([*arguments, plugin.distribution])

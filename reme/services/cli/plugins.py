"""Command syntax and output for local package management."""

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from ...config import resolve_app_config
from ...plugin import installed, validation
from ...plugin.manager import configured_plugin_names


def _print_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    widths = [max(len(header), *(len(row[index]) for row in rows)) for index, header in enumerate(headers)]
    print("  ".join(header.ljust(widths[index]) for index, header in enumerate(headers)))
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print("  ".join(value.ljust(widths[index]) for index, value in enumerate(row)))


def _enabled_plugins(config: str | None) -> set[str] | None:
    if config is None:
        return None
    return set(configured_plugin_names(resolve_app_config(config=config, log_config=False)))


def _list_plugins(args: argparse.Namespace) -> int:
    plugins = installed.installed_plugins()
    enabled = _enabled_plugins(args.config)
    records = [
        {
            "name": plugin.name,
            "distribution": plugin.distribution,
            "version": plugin.version,
            "format": plugin.format,
            "target": plugin.target,
            **({"enabled": plugin.name in enabled} if enabled is not None else {}),
        }
        for plugin in plugins
    ]
    if args.json:
        print(json.dumps(records, ensure_ascii=False, indent=2))
        return 0
    if not records:
        print("No ReMe plugins installed.")
        return 0
    headers = ["PLUGIN", "DISTRIBUTION", "VERSION", "FORMAT"]
    if enabled is not None:
        headers.append("ENABLED")
    rows = [
        [
            record["name"],
            record["distribution"],
            record["version"],
            record["format"],
            *(["yes" if record["enabled"] else "no"] if enabled is not None else []),
        ]
        for record in records
    ]
    _print_table(headers, rows)
    return 0


def _show_plugin(args: argparse.Namespace) -> int:
    details = installed.plugin_details(installed.select_plugin(args.plugin))
    if args.json:
        print(json.dumps(details, ensure_ascii=False, indent=2))
        return 0
    for label, key in (
        ("Plugin", "name"),
        ("Distribution", "distribution"),
        ("Version", "version"),
        ("Format", "format"),
        ("Entry point", "target"),
    ):
        print(f"{label}: {details[key]}")
    for label, key in (("Backends", "backends"), ("Default jobs", "default_jobs")):
        values = details[key]
        print(f"{label}:" if values else f"{label}: none")
        for value in values:
            print(f"  {value}")
    return 0


def _install_plugin(args: argparse.Namespace) -> int:
    result = installed.install(args.target, editable=args.editable, upgrade=args.upgrade)
    if result == 0:
        print("Package installed. Run 'reme plugins list' to verify it, then enable its plugin name in app config.")
    return result


def _uninstall_plugin(args: argparse.Namespace) -> int:
    plugin = installed.select_plugin(args.plugin)
    siblings = installed.providers_in_distribution(plugin)
    if siblings:
        print(f"Distribution '{plugin.distribution}' also provides: {', '.join(siblings)}")
    result = installed.uninstall(plugin, yes=args.yes)
    if result == 0:
        print(f"Plugin package '{plugin.distribution}' uninstalled. Remove '{plugin.name}' from application configs.")
    return result


def _validate_plugin(args: argparse.Namespace) -> int:
    path = Path(args.target).expanduser()
    names = validation.validate_local(path.resolve()) if path.exists() else validation.validate_installed(args.target)
    print(f"Valid ReMe plugin: {', '.join(names)}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="reme plugins", description="Manage ReMe plugin packages.")
    commands = parser.add_subparsers(dest="command", required=True)

    list_parser = commands.add_parser("list", help="List installed ReMe plugins.")
    list_parser.add_argument("--config", help="Show whether plugins are enabled by this config.")
    list_parser.add_argument("--json", action="store_true", help="Print JSON output.")
    list_parser.set_defaults(handler=_list_plugins)

    show_parser = commands.add_parser("show", help="Show one installed plugin.")
    show_parser.add_argument("plugin")
    show_parser.add_argument("--json", action="store_true", help="Print JSON output.")
    show_parser.set_defaults(handler=_show_plugin)

    install_parser = commands.add_parser("install", help="Install a plugin package with this Python interpreter.")
    install_parser.add_argument("target", help="Distribution specifier, wheel, VCS URL, or local path.")
    install_parser.add_argument("--editable", action="store_true", help="Install a local project in editable mode.")
    install_parser.add_argument("--upgrade", action="store_true", help="Upgrade an existing installation.")
    install_parser.set_defaults(handler=_install_plugin)

    uninstall_parser = commands.add_parser("uninstall", help="Uninstall the distribution providing a plugin.")
    uninstall_parser.add_argument("plugin", help="Plugin entry-point name, such as finance-watch.")
    uninstall_parser.add_argument("--yes", action="store_true", help="Do not ask pip for confirmation.")
    uninstall_parser.set_defaults(handler=_uninstall_plugin)

    validate_parser = commands.add_parser("validate", help="Validate an installed plugin or local plugin project.")
    validate_parser.add_argument("target", help="Installed plugin name, project directory, or pyproject.toml.")
    validate_parser.set_defaults(handler=_validate_plugin)
    return parser


def plugin_cli(argv: Sequence[str]) -> int:
    """Run the local-only plugin command group and return a process status."""
    args = _parser().parse_args(list(argv))
    try:
        return args.handler(args)
    except (FileNotFoundError, KeyError, ModuleNotFoundError, RuntimeError, TypeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

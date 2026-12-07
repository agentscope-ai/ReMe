"""Command-line options shared by the hosted release publishers."""

import argparse
from getpass import getpass
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import urlsplit

import httpx

SPACE_ID = re.compile(r"[\w-][\w.-]*/[\w-][\w.-]*", re.ASCII)


def parse_space_url(url, repository_hosts, prefix):
    """Read a repository ID or a runtime hostname from a platform HTTPS URL."""
    parsed = urlsplit(url)
    host = parsed.hostname
    if parsed.scheme != "https" or not host or parsed.netloc.lower() != host or parsed.query or parsed.fragment:
        raise ValueError("Use a platform HTTPS URL without credentials, a port, a query, or a fragment")
    if host in repository_hosts:
        name = parsed.path.removeprefix(prefix).removesuffix("/")
        if not parsed.path.startswith(prefix) or not SPACE_ID.fullmatch(name):
            raise ValueError(f"Expected a repository URL with {prefix}owner/name")
        return host, name
    if parsed.path not in {"", "/"}:
        raise ValueError("Use the root URL of the hosted app")
    return host, None


def resolve_slug(slug, lookup):
    """Try possible owner boundaries and rely on the provider to verify the host."""
    if re.fullmatch(r"[a-z0-9-]{1,63}", slug):
        for separator in re.finditer("-", slug):
            index = separator.start()
            candidate = f"{slug[:index]}/{slug[index + 1:]}"
            if SPACE_ID.fullmatch(candidate) and (name := lookup(candidate)):
                return name
    raise ValueError("Could not resolve the app URL. Use --space with the exact owner/name")


def _target_arguments(parser, *, required=False):
    target = parser.add_mutually_exclusive_group(required=required)
    target.add_argument("--space", help="Space ID (owner/name) or platform HTTPS URL")
    target.add_argument("--url", help="Hosted app or repository HTTPS URL")


def _set_secret(parser, provider, args, target, token):
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", args.name):
        parser.error("Expected a valid environment variable name for the secret")
    value = os.getenv(args.name, "")
    if not value.strip() and sys.stdin.isatty():
        try:
            value = getpass(f"{args.name}: ")
        except (EOFError, KeyboardInterrupt):
            parser.exit(1, "Secret entry cancelled.\n")
    if not value.strip():
        parser.error(f"Set {args.name} in the environment or run this command in a terminal")
    try:
        provider.set_secret(target, token, args.name, value)
    except httpx.HTTPStatusError as error:
        parser.error(f"Could not set {args.name} on {target} (HTTP {error.response.status_code})")
    except (httpx.HTTPError, RuntimeError):
        parser.error(f"Could not set {args.name} on {target}; check platform access and retry")
    except ValueError as error:
        parser.error(str(error))
    print(f"Set {args.name} on {target}")


def main(provider, build, publish, *, description):
    """Dispatch build, publish, and private Space secret commands."""
    parser = argparse.ArgumentParser(description=description)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("build")
    pack.add_argument("--version", required=True)
    pack.add_argument("--revision", required=True)
    pack.add_argument("--wheels", type=Path, required=True, help="Directory containing both release wheels")
    pack.add_argument("--output", type=Path, required=True)
    push = commands.add_parser("publish")
    _target_arguments(push)
    visibility = push.add_mutually_exclusive_group()
    visibility.add_argument(
        "--public",
        action="store_const",
        const="public",
        dest="visibility",
        help="Publish a public template",
    )
    visibility.add_argument("--visibility", choices=("private", "public"), help="Expected visibility of the target")
    push.add_argument("--bundle", type=Path, required=True)
    secret = commands.add_parser("set-secret", help="Add or update a private Space secret")
    _target_arguments(secret, required=True)
    secret.add_argument(
        "--name",
        default="LLM_API_KEY",
        help="Secret and source environment variable (default: LLM_API_KEY)",
    )
    args = parser.parse_args()
    if args.command == "build":
        build(args.version, args.revision, args.output, args.wheels)
        return

    target = args.url if args.url is not None else args.space
    if not target and (args.command == "set-secret" or args.url is not None or args.visibility == "private"):
        parser.error("Specify a target with --space or --url")
    token = os.getenv(provider.TOKEN)
    if not token:
        parser.error(f"Set {provider.TOKEN} on the publishing machine")
    try:
        if target and (args.url is not None or not SPACE_ID.fullmatch(target)):
            target = provider.resolve_url(target, token)
        if target and not SPACE_ID.fullmatch(target):
            raise ValueError("Expected a space ID in owner/name form")
    except ValueError as error:
        parser.error(str(error))
    except (httpx.HTTPError, RuntimeError):
        parser.error("Could not resolve the target URL; check platform access")
    if args.command == "set-secret":
        _set_secret(parser, provider, args, target, token)
        return
    try:
        publish(target or provider.OFFICIAL, token, args.bundle, public=args.visibility == "public" or not target)
    except subprocess.CalledProcessError as error:
        parser.exit(1, f"Git operation failed (exit {error.returncode}); check access and concurrent updates.\n")

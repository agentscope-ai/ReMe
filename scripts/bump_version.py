"""Check or update the release version in reme/_version.py."""

import argparse
import os
import re
import tempfile
from pathlib import Path

VERSION_FILE = Path(__file__).resolve().parents[1] / "reme" / "_version.py"
DECLARATION = re.compile(r'(?m)^__version__ = "(?P<version>[^"]+)"$')


def release_version(value: str) -> str:
    if not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", value):
        raise ValueError(f"Expected a release version in X.Y.Z format, got {value!r}")
    return value


def read_version(path: Path) -> tuple[str, re.Match]:
    text = path.read_text(encoding="utf-8")
    matches = list(DECLARATION.finditer(text))
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one version declaration in {path}, found {len(matches)}")
    return text, matches[0]


def check_version(path: Path, expected: str = "") -> str:
    _, match = read_version(path)
    version = release_version(match["version"])
    if expected and version != release_version(expected.removeprefix("v")):
        raise ValueError(f"{path} declares {version!r}, release expects {expected!r}")
    return version


def bump_version(path: Path, version: str) -> str:
    text, match = read_version(path)
    start, end = match.span("version")
    updated = text[:start] + release_version(version) + text[end:]
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / path.name
        pending.write_text(updated, encoding="utf-8")
        pending.chmod(path.stat().st_mode)
        os.replace(pending, path)
    return match["version"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("version", nargs="?", metavar="X.Y.Z", help="New release version")
    action.add_argument("--check", action="store_true", help="Validate without writing")
    parser.add_argument("--expected-version", default="", help="Expected version or tag with optional leading v")
    args = parser.parse_args()
    if args.check:
        print(check_version(VERSION_FILE, args.expected_version))
    elif args.expected_version:
        parser.error("--expected-version requires --check")
    else:
        previous = bump_version(VERSION_FILE, args.version)
        print(f"Updated ReMe from {previous} to {args.version}")


if __name__ == "__main__":
    main()

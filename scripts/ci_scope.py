"""Select CI suites from changed paths; missing baselines request the full checks."""

import argparse
from fnmatch import fnmatchcase
import os
from pathlib import Path
import re
import subprocess

CI_PATHS = (
    ".github/workflows/_ci-scope.yml",
    ".github/workflows/ci-python-tests.yml",
    "scripts/ci_scope.py",
    "tests/unit/test_ci_scope.py",
)
SHARED_PATHS = (*CI_PATHS, "reme/**", "pyproject.toml", "tests/fixtures/**")
PACKAGE_PATHS = (
    ".github/workflows/ci-packages.yml",
    ".github/workflows/_build-python-packages.yml",
    ".github/workflows/release-python.yml",
    "scripts/ci_scope.py",
    ".github/workflows/_ci-scope.yml",
    "pyproject.toml",
    "LICENSE",
)
SCOPES = {
    "python": (
        *SHARED_PATHS,
        "tests/**",
        "plugins/**",
        "benchmark/**",
        "scripts/**",
        "deploy/**",
        "integrations/**/*.py",
        "integrations/**/*.json",
        "integrations/**/*.html",
        "integrations/**/*.sh",
        "reme_studio/web/python/**",
        "reme_studio/client/scripts/client-contract.py",
        "reme_studio/client/src/wire.ts",
        "reme_studio/client/tests/contract-fixture.ts",
    ),
    "spaces": (
        *SHARED_PATHS,
        "deploy/**",
        "tests/unit/test_hosted_app.py",
        "tests/unit/test_publish_spaces.py",
        "reme_studio/web/python/**",
        "scripts/bump_version.py",
        "scripts/package_studio.py",
        ".github/workflows/publish-spaces.yml",
        ".github/workflows/release-python.yml",
    ),
    "home": (*SHARED_PATHS, "plugins/home/**"),
    "plugins": (*SHARED_PATHS, "plugins/auto-fin/**", "plugins/daily_paper/**", "plugins/lme/**", "plugins/beam/**"),
    "home_docker": (
        *CI_PATHS,
        "pyproject.toml",
        ".dockerignore",
        "plugins/home/pyproject.toml",
        "plugins/home/src/reme_home/__init__.py",
        "plugins/home/src/reme_home/plugin.yaml",
        "plugins/home/src/reme_home/evaluation/docker/**",
        "plugins/home/tests/benchmark_docker/**",
        "reme/core/**",
        "reme/schema/**",
        "reme/components/agent_wrapper/**",
        "reme/components/job/**",
        "reme/utils/file_sandbox/**",
        "reme/utils/local_backend.py",
    ),
    "package_home": (*PACKAGE_PATHS, "reme/**", "plugins/home/**"),
    "package_benchmarks": (*PACKAGE_PATHS, "reme/**", "plugins/memlens/**", "plugins/mobilemem/**"),
    "package_studio": (*PACKAGE_PATHS, "reme/_version.py", "reme_studio/**", "scripts/package_studio.py"),
    "packages": (*PACKAGE_PATHS, "reme/**", "README.md", "tests/unit/test_packag*.py"),
}


def select_scopes(paths: list[str] | None) -> dict[str, bool]:
    """Keep shared runtime changes conservative and documentation-only changes cheap."""
    runtime_paths = (
        None
        if paths is None
        else [
            path
            for path in paths
            if not path.endswith((".md", ".png", ".jpg", ".jpeg", ".svg", ".gif", ".webp"))
            or path.startswith(("reme/", "tests/"))
            or "/tests/" in path
        ]
    )
    scopes = {
        name: paths is None
        or any(
            fnmatchcase(path, rule)
            for path in (runtime_paths if name in {"python", "home", "plugins", "home_docker"} else paths)
            for rule in rules
        )
        for name, rules in SCOPES.items()
    }
    scopes["packages"] |= any(scopes[name] for name in ("package_home", "package_benchmarks", "package_studio"))
    return {"full": paths is None, **scopes}


def changed_paths(base: str) -> list[str] | None:
    """Include both sides of renames and all commits in a push, without fetching history."""
    if not base or set(base) == {"0"}:
        return None
    if not re.fullmatch(r"[0-9a-f]{40}", base):
        raise ValueError("CI base must be a complete Git commit SHA")
    if subprocess.run(["git", "cat-file", "-e", f"{base}^{{commit}}"], capture_output=True, check=False).returncode:
        subprocess.run(["git", "fetch", "--no-tags", "--depth=1", "origin", base], check=True)
    result = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", "-z", base, "HEAD"],
        capture_output=True,
        check=True,
    )
    return [os.fsdecode(path) for path in result.stdout.split(b"\0") if path]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="")
    args = parser.parse_args()
    selected = select_scopes(changed_paths(args.base))
    output = "".join(f"{key}={str(value).lower()}\n" for key, value in selected.items())
    if destination := os.environ.get("GITHUB_OUTPUT"):
        with Path(destination).open("a", encoding="utf-8") as stream:
            stream.write(output)
    print(output, end="")

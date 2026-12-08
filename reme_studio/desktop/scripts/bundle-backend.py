"""Bundle the local ReMe service, dialogue collector, and their Python runtime."""

import json
import os
from pathlib import Path
from shlex import quote
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


def bundle_for_conda(executable: str, target: Path, wheel: Path):
    """Resolve against Conda and store the current ReMe wheel and missing packages in the app."""
    build = wheel.parent
    report = build / "pip-report.json"
    pip = [executable, "-sP", "-m", "pip", "--disable-pip-version-check", "--no-input", "install"]
    wheelhouse = Path.home() / "Downloads" / "ReMe-Studio-wheels"
    links = ["--find-links", str(wheelhouse)] if wheelhouse.is_dir() else []
    subprocess.run(
        [*pip, *links, "--dry-run", "--report", str(report), f"{wheel}[proactive]"],
        cwd=build,
        check=True,
    )
    packages = json.loads(report.read_text(encoding="utf-8"))["install"]
    missing = [item["download_info"]["url"] for item in packages if item["metadata"]["name"].lower() != "reme-ai"]
    subprocess.run(
        [*pip, "--no-deps", "--target", str(target / "packages"), str(wheel), *missing],
        cwd=build,
        check=True,
    )

    launcher = target / "python/bin/python3"
    launcher.parent.mkdir(parents=True)
    launcher.write_text(
        "#!/bin/bash\n"
        f'export PATH={quote(str(Path(executable).parent))}:"$PATH"\n'
        f'exec {quote(executable)} "$@"\n',
        encoding="utf-8",
    )
    launcher.chmod(0o755)


def main():
    """Install the same ReMe wheel used by both local processes."""
    desktop = Path(__file__).resolve().parents[1]
    target = desktop / "backend.noindex"
    conda_python = os.environ.get("REME_STUDIO_CONDA_PYTHON")
    if not conda_python:
        subprocess.run(["uv", "python", "install", "3.11"], check=True)
        executable = subprocess.check_output(["uv", "python", "find", "--managed-python", "3.11"], text=True).strip()
        prefix = subprocess.check_output([executable, "-c", "import sys; print(sys.base_prefix)"], text=True).strip()
    if target.exists():
        shutil.rmtree(target)
    target.mkdir()
    if not conda_python:
        shutil.copytree(prefix, target / "python", symlinks=sys.platform != "win32")
    shutil.copyfile(desktop / "scripts/run-collector.py", target / "run-collector.py")
    shutil.copytree(desktop.parent / "web/dist-static", target / "web")
    with TemporaryDirectory() as build:
        # Build the wheel from its sdist so stale build/lib modules never enter the installer.
        subprocess.run(["uv", "build", "--out-dir", build, str(desktop.parents[1])], check=True)
        wheel = next(Path(build).glob("reme_ai-*.whl"))
        if conda_python:
            bundle_for_conda(conda_python, target, wheel)
        else:
            subprocess.run(
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    executable,
                    "--target",
                    str(target / "packages"),
                    f"{wheel}[proactive]",
                ],
                check=True,
            )
        python = target / "python" / ("python.exe" if sys.platform == "win32" else "bin/python3")
        subprocess.run(
            [python, "-sP", "-c", "from reme.core.application import Application"],
            cwd=build,
            env={**os.environ, "PYTHONPATH": str(target / "packages"), "PYTHONDONTWRITEBYTECODE": "1"},
            check=True,
        )


if __name__ == "__main__":
    main()

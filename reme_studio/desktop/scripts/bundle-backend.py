"""Bundle the local ReMe service, dialogue collector, and a relocatable CPython."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


def main():
    """Install the same ReMe wheel used by both local processes."""
    desktop = Path(__file__).resolve().parents[1]
    target = desktop / "backend.noindex"
    subprocess.run(["uv", "python", "install", "3.11"], check=True)
    executable = subprocess.check_output(["uv", "python", "find", "--managed-python", "3.11"], text=True).strip()
    prefix = subprocess.check_output([executable, "-c", "import sys; print(sys.base_prefix)"], text=True).strip()
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(prefix, target / "python", symlinks=sys.platform != "win32")
    shutil.copyfile(desktop / "scripts/run-collector.py", target / "run-collector.py")
    shutil.copytree(desktop.parent / "web/dist-static", target / "web")
    with TemporaryDirectory() as build:
        # Build the wheel from its sdist so stale build/lib modules never enter the installer.
        subprocess.run(["uv", "build", "--out-dir", build, str(desktop.parents[1])], check=True)
        wheel = next(Path(build).glob("reme_ai-*.whl"))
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

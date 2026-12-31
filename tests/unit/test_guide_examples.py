"""Verify imports and local CLI examples without running the Jobs."""

from pathlib import Path
from runpy import run_path

import pytest

from reme import ReMe
from reme_app import FlowError

SCRIPT = Path(__file__).resolve().parents[2] / "github-pages" / "scripts" / "check_guides.py"


def test_guide_imports_check_the_framework():
    check_imports = run_path(str(SCRIPT))["check_imports"]
    check_imports("demo.md", "```python\nfrom reme_app import Application\n```")
    with pytest.raises(AssertionError, match="cannot import ReMe from reme_app"):
        check_imports("demo.md", "```python\nfrom reme_app import ReMe\n```")


def test_local_guide_job_visibility_and_arguments(tmp_path):
    check_calls = run_path(str(SCRIPT))["check_calls"]
    app = ReMe(config="default", launch=tmp_path)

    def validate(command):
        check_calls(f"```bash\nreme run {command}\n```", app)

    files = "'plugins=[\"file-system\"]'"
    validate(f"{files} shell cmd=pwd")
    for settings in (
        "plugins=[]",
        f"{files} jobs.shell.enabled=false",
        f"{files} jobs.shell.expose=false",
    ):
        with pytest.raises(AssertionError, match="Unavailable Job: shell"):
            validate(f"{settings} shell cmd=pwd")

    with pytest.raises(FlowError, match="invalid"):
        validate(f"{files} version invalid=1")

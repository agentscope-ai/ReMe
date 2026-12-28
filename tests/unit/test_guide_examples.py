"""Verify local CLI examples against their own configuration, without running the Jobs."""

from pathlib import Path
from runpy import run_path

import pytest

from reme import ReMe
from reme.app import FlowError


def test_local_guide_job_visibility_and_arguments(tmp_path):
    script = Path(__file__).resolve().parents[2] / "github-pages" / "scripts" / "check_guides.py"
    check_calls = run_path(str(script))["check_calls"]
    app = ReMe(config="default", launch=tmp_path)

    def validate(command):
        check_calls(f"```bash\nreme run {command}\n```", app)

    validate("config=file_system file-system.shell cmd=pwd")
    for settings in (
        "plugins=[]",
        "config=file_system jobs.file-system.shell.enabled=false",
        "config=file_system jobs.file-system.shell.expose=false",
    ):
        with pytest.raises(AssertionError, match="Unavailable Job: shell"):
            validate(f"{settings} shell cmd=pwd")

    with pytest.raises(FlowError, match="invalid"):
        validate("config=file_system version invalid=1")

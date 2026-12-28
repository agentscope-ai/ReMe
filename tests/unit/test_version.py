"""Runtime version reporting and release checks."""

import os
import stat

import pytest

from reme import ReMe, __version__
from scripts.bump_version import bump_version, check_version


def test_app_displays_its_own_version():
    assert ReMe.version == __version__
    assert ReMe.logo.strip()


def test_update_and_check_release_tag(tmp_path):
    path = tmp_path / "_version.py"
    path.write_text('# untouched\n__version__ = "1.2.3"\n')
    mode = stat.S_IMODE(path.stat().st_mode)
    assert bump_version(path, "1.2.4") == "1.2.3"
    assert check_version(path, "v1.2.4") == "1.2.4"
    assert stat.S_IMODE(path.stat().st_mode) == mode
    with pytest.raises(ValueError, match="release expects"):
        check_version(path, "1.2.3")
    assert path.read_text() == '# untouched\n__version__ = "1.2.4"\n'


def test_bad_versions_and_failed_replace_leave_source_intact(tmp_path, monkeypatch):
    path = tmp_path / "_version.py"
    source = '__version__ = "1.2.3"\n'
    path.write_text(source * 2)
    with pytest.raises(ValueError, match="exactly one"):
        bump_version(path, "1.2.4")
    assert path.read_text() == source * 2
    path.write_text(source)
    for version in ("1.2", "01.1.0", "v1.2.3", "1.2.3rc1"):
        with pytest.raises(ValueError, match="X.Y.Z"):
            bump_version(path, version)

    def fail(*args):
        raise OSError("cannot replace")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="cannot replace"):
        bump_version(path, "1.2.4")
    assert path.read_text() == source
    assert list(tmp_path.iterdir()) == [path]

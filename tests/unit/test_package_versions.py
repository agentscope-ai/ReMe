"""Validate independently published package metadata and release helpers."""

import importlib.util
import json
import re
import runpy
import sys
from pathlib import Path
import tomllib
from types import ModuleType

import pytest

REPOSITORY = Path(__file__).resolve().parents[2]


def _load_script(name: str) -> ModuleType:
    script = REPOSITORY / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, script)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {script}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bump_version = _load_script("bump_version")
package_studio = _load_script("package_studio")


def test_engine_dependency_reads_the_cargo_version(monkeypatch, tmp_path: Path) -> None:
    """Changing Cargo alone changes the engine pin in Python build metadata."""
    (tmp_path / "setup.py").write_bytes((REPOSITORY / "setup.py").read_bytes())
    (tmp_path / "pyproject.toml").write_text('[tool.reme]\ndependencies = ["example>=1"]\n', encoding="utf-8")
    (tmp_path / "rust").mkdir()
    package_metadata = {}
    setuptools = ModuleType("setuptools")
    setuptools.setup = package_metadata.update
    monkeypatch.setitem(sys.modules, "setuptools", setuptools)
    for version in ("1.2.3", "1.2.4"):
        (tmp_path / "rust/Cargo.toml").write_text(f'[package]\nversion = "{version}"\n', encoding="utf-8")
        runpy.run_path(str(tmp_path / "setup.py"))
        assert package_metadata["install_requires"] == [f"reme-engine=={version}", "example>=1"]


def test_studio_packages_match_reme_release() -> None:
    """Check the published packages and lockfile against ReMe's version."""
    studio_config = tomllib.loads(
        (REPOSITORY / "reme_studio" / "web" / "python" / "pyproject.toml").read_text(encoding="utf-8"),
    )
    npm_config = json.loads((REPOSITORY / "reme_studio" / "web" / "package.json").read_text(encoding="utf-8"))

    assert studio_config["project"]["name"] == "reme_studio"
    assert npm_config["name"] == "@agentscope-ai/reme_studio"
    assert studio_config["project"]["version"] == npm_config["version"] == bump_version.check_versions(REPOSITORY)


def _write_version_fixture(repository: Path) -> None:
    (repository / "reme").mkdir()
    (repository / "reme" / "_version.py").write_text('__version__ = "1.2.3"\n', encoding="utf-8")
    studio = repository / "reme_studio"
    for relative in ("desktop", "web/python"):
        (studio / relative).mkdir(parents=True)
    for relative in ("desktop/package.json", "web/package.json"):
        (studio / relative).write_text(json.dumps({"version": "1.2.3"}, indent=2) + "\n", encoding="utf-8")
    (studio / "web/python/pyproject.toml").write_text('[project]\nversion = "1.2.3"\n', encoding="utf-8")
    lock = {"packages": {name: {"version": "1.2.3"} for name in ("desktop", "web")}}
    (studio / "package-lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    (repository / "pyproject.toml").write_text(
        '[project.optional-dependencies]\nweb = ["reme_studio==1.2.3"]\ncore = ["reme-ai[web]"]\n',
        encoding="utf-8",
    )


def test_bump_version_synchronizes_release_metadata(tmp_path: Path) -> None:
    """Apply the shared number to every artifact and the matching dependencies."""
    _write_version_fixture(tmp_path)
    assert bump_version.bump_version("1.2.4", tmp_path) == "1.2.3"
    assert bump_version.check_versions(tmp_path, "v1.2.4") == "1.2.4"
    lock = json.loads((tmp_path / "reme_studio" / "package-lock.json").read_text(encoding="utf-8"))
    assert all(entry["version"] == "1.2.4" for entry in lock["packages"].values())


@pytest.mark.parametrize("version", ["release", "1..2", "1.2.3_"])
def test_bump_version_rejects_invalid_pep440_versions(tmp_path: Path, version: str) -> None:
    """Reject invalid release versions before changing the source file."""
    _write_version_fixture(tmp_path)
    version_file = tmp_path / "reme" / "_version.py"
    original_version_text = version_file.read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid PEP 440 version"):
        bump_version.bump_version(version, tmp_path)

    assert version_file.read_text(encoding="utf-8") == original_version_text


def test_check_versions_reports_release_tag_mismatch(tmp_path: Path) -> None:
    """Explain which source must change when a release tag does not match."""
    _write_version_fixture(tmp_path)

    with pytest.raises(ValueError, match=r"package version is '1.2.3'; release expects '1.2.4'"):
        bump_version.check_versions(tmp_path, "v1.2.4")


def test_read_version_identifies_invalid_source_file(tmp_path: Path) -> None:
    """Point maintainers to the invalid Python version declaration."""
    _write_version_fixture(tmp_path)
    version_file = tmp_path / "reme" / "_version.py"
    version_file.write_text('__version__ = "1..2"\n', encoding="utf-8")

    with pytest.raises(ValueError, match=rf"{re.escape(str(version_file))}.*Fix the __version__ declaration"):
        bump_version.check_versions(tmp_path)


def test_bump_version_rolls_back_when_validation_fails(monkeypatch, tmp_path: Path) -> None:
    """Restore the previous version if post-write validation fails."""
    _write_version_fixture(tmp_path)
    version_file = tmp_path / "reme" / "_version.py"
    original = version_file.read_text(encoding="utf-8")

    def fail_validation(*_args, **_kwargs) -> None:
        raise ValueError

    monkeypatch.setattr(bump_version, "check_versions", fail_validation)

    with pytest.raises(RuntimeError, match="previous version was restored"):
        bump_version.bump_version("1.2.4", tmp_path)

    assert version_file.read_text(encoding="utf-8") == original


def _studio_package_fixture(monkeypatch, tmp_path: Path) -> tuple[Path, Path]:
    studio_dir = tmp_path / "reme_studio"
    source_dir = studio_dir / "dist-static"
    source_dir.mkdir(parents=True)
    (source_dir / "index.html").write_text("<html></html>", encoding="utf-8")
    static_dir = studio_dir / "src" / "reme_studio" / "static"
    license_file = tmp_path / "LICENSE"
    license_file.write_text("test license\n", encoding="utf-8")
    monkeypatch.setattr(package_studio, "STUDIO_DIR", studio_dir)
    monkeypatch.setattr(package_studio, "STATIC_DIR", static_dir)
    monkeypatch.setattr(package_studio, "PYTHON_DIR", studio_dir)
    monkeypatch.setattr(package_studio, "LICENSE_FILE", license_file)
    return studio_dir, static_dir


def test_studio_package_preparation_copies_license(monkeypatch, tmp_path: Path) -> None:
    """Include the repository license in the independently distributed Studio package."""
    studio_dir, _ = _studio_package_fixture(monkeypatch, tmp_path)

    package_studio.prepare_package()

    assert (studio_dir / "LICENSE").read_text(encoding="utf-8") == "test license\n"


def test_auto_fin_license_matches_repository() -> None:
    """Keep the independently distributed Auto Fin license complete and current."""
    assert (REPOSITORY / "plugins" / "auto-fin" / "LICENSE").read_text(encoding="utf-8") == (
        REPOSITORY / "LICENSE"
    ).read_text(encoding="utf-8")


def test_daily_paper_license_matches_repository() -> None:
    """Keep the independently distributed Daily Paper license complete and current."""
    assert (REPOSITORY / "plugins" / "daily_paper" / "LICENSE").read_text(encoding="utf-8") == (
        REPOSITORY / "LICENSE"
    ).read_text(encoding="utf-8")


def test_dingtalk_license_matches_repository() -> None:
    """Keep the independently distributed DingTalk license complete and current."""
    plugin_dir = REPOSITORY / "plugins" / "dingtalk"
    assert (plugin_dir / "LICENSE").read_text(encoding="utf-8") == (REPOSITORY / "LICENSE").read_text(
        encoding="utf-8",
    )


def test_studio_package_preparation_preserves_static_gitignore(monkeypatch, tmp_path: Path) -> None:
    """Keep generated static assets ignored after staging the Studio build."""
    _, static_dir = _studio_package_fixture(monkeypatch, tmp_path)

    package_studio.prepare_package()

    assert (static_dir / "index.html").is_file()
    assert (static_dir / ".gitignore").read_text(encoding="utf-8") == package_studio.STATIC_GITIGNORE

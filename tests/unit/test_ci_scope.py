"""CI selection must not lose coverage for shared changes, renames or failed diffs."""

import subprocess
from unittest.mock import Mock

import pytest

from scripts.ci_scope import changed_paths, select_scopes


@pytest.mark.parametrize(
    "paths",
    [
        ["docs/guide.md"],
        ["README_ZH.md"],
        ["plugins/home/README.md"],
        ["reme_studio/workbench/src/main.tsx"],
        [],
    ],
)
def test_unrelated_changes_skip_python(paths):
    """Docs and frontend-only edits do not install the Python test environment."""
    scope = select_scopes(paths)
    assert not any(scope[name] for name in ("full", "python", "spaces", "home", "plugins", "home_docker"))


def test_runtime_and_test_markdown_fixtures_still_trigger_checks():
    """Documentation suffixes must not hide durable runtime data or test fixtures."""
    assert select_scopes(["reme/components/tokenizer/README.md"])["python"]
    assert select_scopes(["tests/fixtures/note.md"])["python"]
    assert select_scopes(["plugins/home/tests/fixtures/note.md"])["home"]


@pytest.mark.parametrize("path", ["reme/core/context.py", "pyproject.toml", ".github/workflows/ci-python-tests.yml"])
def test_shared_changes_keep_core_and_plugin_regressions(path):
    """Shared contracts and the workflow itself must exercise every Python suite."""
    scope = select_scopes([path])
    assert all(scope[name] for name in ("python", "spaces", "home", "plugins", "home_docker"))


@pytest.mark.parametrize("path", ["deploy/hosted.py", "deploy/huggingface/requirements.txt"])
def test_hosted_changes_run_real_dependencies_and_offline_contracts(path):
    """Keep the hosted SDK environment and base-package coverage when templates change."""
    scope = select_scopes([path])
    assert scope["spaces"] and scope["python"]
    assert not scope["home"] and not scope["plugins"]


@pytest.mark.parametrize("path", ["deploy/huggingface/README.md", ".github/workflows/publish-spaces.yml"])
def test_hosted_sdk_metadata_and_publishing_trigger_hosted_checks(path):
    """The SDK pin lives in README frontmatter and must not be treated as ordinary prose."""
    assert select_scopes([path])["spaces"]


def test_hosted_contract_tests_trigger_the_hosted_environment():
    """Gradio tests otherwise skip optional integration coverage in the core suite."""
    assert select_scopes(["tests/unit/test_hosted_app.py"])["spaces"]
    assert select_scopes(["tests/unit/test_publish_spaces.py"])["spaces"]


def test_plugin_change_runs_its_suite_and_core_consumer_contracts():
    """Plugins retain the contracts in tests/unit without running unrelated plugin bodies."""
    scope = select_scopes(["plugins/daily_paper/src/reme_daily_paper/base.py"])
    assert scope["python"] and scope["plugins"]
    assert not scope["home"] and not scope["home_docker"]


def test_home_workflow_change_keeps_docker_separate():
    """Ordinary HoMe edits do not rebuild Docker; Docker sources do."""
    scope = select_scopes(["plugins/home/src/reme_home/workflows.py"])
    assert scope["python"] and scope["home"] and scope["package_home"]
    assert not scope["plugins"] and not scope["home_docker"]
    assert select_scopes(["plugins/home/src/reme_home/evaluation/docker/worker.py"])["home_docker"]


@pytest.mark.parametrize(
    "path",
    [".dockerignore", "plugins/home/pyproject.toml", "plugins/home/src/reme_home/plugin.yaml"],
)
def test_docker_build_and_installation_inputs_trigger_smoke(path):
    """Packaging inputs can break the image even without editing the Docker implementation."""
    assert select_scopes([path])["home_docker"]


def test_studio_artifact_is_checked_without_running_benchmark_installations():
    """A frontend release cannot omit its Python/static package verification."""
    scope = select_scopes(["reme_studio/web/src/main.tsx"])
    assert scope["packages"] and scope["package_studio"]
    assert not scope["package_home"] and not scope["package_benchmarks"]


def test_release_version_change_verifies_every_artifact():
    """The shared version participates in every independently shipped package."""
    scope = select_scopes(["reme/_version.py"])
    assert all(scope[name] for name in ("packages", "package_home", "package_benchmarks", "package_studio"))


@pytest.mark.parametrize("base", ["", "0" * 40])
def test_missing_baseline_requests_full_validation(base):
    """Schedules, manual/release calls and initial pushes cannot silently skip checks."""
    assert all(select_scopes(changed_paths(base)).values())


def test_diff_includes_deleted_paths_and_both_sides_of_renames(monkeypatch):
    """A rename out of a package still validates the package that lost the file."""
    run = Mock(
        side_effect=[
            subprocess.CompletedProcess([], 0),
            subprocess.CompletedProcess([], 0, stdout=b"plugins/home/old.py\0docs/new.py\0tests/fixture\nname.json\0"),
        ]
    )
    monkeypatch.setattr("scripts.ci_scope.subprocess.run", run)
    paths = changed_paths("a" * 40)
    assert paths == ["plugins/home/old.py", "docs/new.py", "tests/fixture\nname.json"]
    assert select_scopes(paths)["home"]
    assert "--no-renames" in run.call_args.args[0]


def test_shallow_checkout_fetches_only_missing_base(monkeypatch):
    """A multi-commit push compares against its original base, rather than HEAD's parent."""
    run = Mock(
        side_effect=[
            subprocess.CompletedProcess([], 1),
            subprocess.CompletedProcess([], 0),
            subprocess.CompletedProcess([], 0, stdout=b"reme/core/context.py\0"),
        ]
    )
    monkeypatch.setattr("scripts.ci_scope.subprocess.run", run)
    base = "b" * 40
    assert changed_paths(base) == ["reme/core/context.py"]
    assert run.call_args_list[1].args[0] == ["git", "fetch", "--no-tags", "--depth=1", "origin", base]
    assert run.call_args.args[0][-2:] == [base, "HEAD"]


def test_failed_diff_fails_selection_instead_of_reporting_no_changes(monkeypatch):
    """Fetch/diff failures must fail the required CI summary."""
    monkeypatch.setattr(
        "scripts.ci_scope.subprocess.run",
        Mock(
            side_effect=[
                subprocess.CompletedProcess([], 0),
                subprocess.CalledProcessError(128, ["git", "diff"]),
            ]
        ),
    )
    with pytest.raises(subprocess.CalledProcessError):
        changed_paths("c" * 40)


def test_invalid_base_is_rejected_before_spawning_git(monkeypatch):
    """Only an event's full commit ID may become a fetch argument."""
    run = Mock()
    monkeypatch.setattr("scripts.ci_scope.subprocess.run", run)
    with pytest.raises(ValueError, match="complete Git commit SHA"):
        changed_paths("--upload-pack=unexpected")
    run.assert_not_called()

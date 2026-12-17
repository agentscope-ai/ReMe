"""Application configuration contracts."""

# pylint: disable=protected-access

from unittest.mock import Mock
from zoneinfo import ZoneInfoNotFoundError

import pytest
from pydantic import ValidationError

from reme import Application
from reme.schema import ApplicationConfig
from reme.utils import timezone as timezone_utils


@pytest.mark.parametrize(
    "system_timezone,expected",
    [
        ("America/New_York", "America/New_York"),
        ("local", "Asia/Shanghai"),
        ("invalid/zone", "Asia/Shanghai"),
    ],
)
def test_application_timezone_defaults_to_system_timezone(monkeypatch, system_timezone, expected):
    """Use the detected IANA zone or fall back to Shanghai."""
    monkeypatch.delenv("TZ", raising=False)
    monkeypatch.setattr(timezone_utils, "get_localzone_name", Mock(return_value=system_timezone))

    assert ApplicationConfig().timezone == expected


def test_application_timezone_falls_back_when_system_detection_fails(monkeypatch):
    """Unavailable system timezone settings still yield a usable default."""
    monkeypatch.delenv("TZ", raising=False)
    monkeypatch.setattr(timezone_utils, "get_localzone_name", Mock(side_effect=ZoneInfoNotFoundError))

    assert ApplicationConfig().timezone == "Asia/Shanghai"


def test_application_default_ignores_library_utc_fallback(monkeypatch):
    """A library-supplied UTC fallback is distinct from a detected host name."""
    from zoneinfo import ZoneInfo

    monkeypatch.delenv("TZ", raising=False)
    monkeypatch.setattr(timezone_utils, "get_localzone_name", Mock(return_value=None))
    fallback = Mock(return_value=ZoneInfo("Etc/UTC"))
    monkeypatch.setattr(timezone_utils, "get_localzone", fallback)

    assert ApplicationConfig().timezone == "Asia/Shanghai"
    fallback.assert_not_called()


def test_application_timezone_reads_current_tz_environment(monkeypatch):
    """Valid names bypass library detection, even when TZ changes within the process."""
    detect = Mock(return_value="Asia/Shanghai")
    monkeypatch.setattr(timezone_utils, "get_localzone_name", detect)

    monkeypatch.setenv("TZ", "GMT")
    assert ApplicationConfig().timezone == "GMT"
    monkeypatch.setenv("TZ", "Europe/London")
    assert ApplicationConfig().timezone == "Europe/London"
    monkeypatch.delenv("TZ")
    assert ApplicationConfig().timezone == "Asia/Shanghai"
    detect.assert_called_once_with()


@pytest.mark.parametrize(
    "name",
    [
        "",
        "invalid/zone",
        ":Europe/London",
        "/usr/share/zoneinfo/America/New_York",
        "EST5EDT,M3.2.0,M11.1.0",
    ],
)
def test_application_timezone_rejects_unsupported_tz_without_caching(monkeypatch, name):
    """Invalid overrides fail explicitly and cannot affect the next application."""
    detect = Mock(return_value="Asia/Shanghai")
    monkeypatch.setattr(timezone_utils, "get_localzone_name", detect)
    monkeypatch.setenv("TZ", name)
    with pytest.raises(ValueError, match="TZ must be an IANA timezone name"):
        ApplicationConfig()
    with pytest.raises(ValueError, match="TZ must be an IANA timezone name"):
        ApplicationConfig(timezone=None)
    assert ApplicationConfig(timezone="Asia/Shanghai").timezone == "Asia/Shanghai"
    detect.assert_not_called()
    monkeypatch.delenv("TZ")
    assert ApplicationConfig().timezone == "Asia/Shanghai"
    detect.assert_called_once_with()


def test_workspace_dir_expands_user_home(monkeypatch, tmp_path):
    """Home-relative workspace config is normalized before components consume it."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))

    config = ApplicationConfig(workspace_dir="~/.copaw/workspaces/default")

    assert config.workspace_dir == str(tmp_path / ".copaw/workspaces/default")


def test_application_config_accepts_plugin_names_only():
    """Plugin configuration remains a simple list of installed entry-point names."""
    config = ApplicationConfig(plugins=["example"])

    assert config.plugins == ["example"]
    with pytest.raises(ValidationError):
        ApplicationConfig(plugins=[{"name": "example"}])


def test_application_config_accepts_plugin_defined_component_type():
    """Plugin component type names remain typed configuration buckets."""
    config = ApplicationConfig(
        components={
            "example.reranker": {
                "default": {"backend": "cross_encoder"},
            },
        },
    )

    assert config.components["example.reranker"]["default"].backend == "cross_encoder"


def test_application_config_rejects_unsafe_component_type():
    """Component type names cannot escape their workspace metadata directory."""
    with pytest.raises(ValidationError, match="Invalid component type"):
        ApplicationConfig(components={"../outside": {"default": {"backend": "unsafe"}}})


def test_dialog_dir_is_not_an_application_config_field():
    """The removed option is absent from schemas and ignored when supplied."""
    custom = ApplicationConfig(session_dir="sessions/", dialog_dir="somewhere/else")

    assert not hasattr(custom, "dialog_dir")
    assert "dialog_dir" not in custom.model_dump()
    assert "dialog_dir" not in ApplicationConfig.model_json_schema()["properties"]


@pytest.mark.parametrize("session_dir", ["/tmp/sessions", "C:\\sessions", "\\\\server\\share\\sessions"])
def test_application_rejects_absolute_session_dir_before_workspace_setup(tmp_path, session_dir):
    """Application initialization rejects session directories outside the workspace."""
    workspace = tmp_path / "workspace"

    with pytest.raises(ValidationError, match="agent_dir"):
        Application(workspace_dir=str(workspace), agent_dir=session_dir)

    assert not workspace.exists()


@pytest.mark.parametrize(
    "project_dir",
    ["", ".", "../outside", "notes/../outside", "~/notebook", "/tmp/notes", "C:\\notes"],
)
def test_project_dir_requires_a_workspace_subdirectory(project_dir):
    """Notebook configuration rejects paths that bypass the workspace subdirectory contract."""
    with pytest.raises(ValidationError, match="project_dir"):
        ApplicationConfig(project_dir=project_dir)


def test_project_root_is_a_first_class_workspace_directory(tmp_path):
    """Projects use the normal startup directory contract, without the removed option."""
    config = ApplicationConfig(workspace_dir=str(tmp_path), project_dir="planning/projects")
    assert config.project_dir == "planning/projects" and config.workspace_directories == (tmp_path,)
    assert "notebook_dir" not in ApplicationConfig.model_fields


@pytest.mark.parametrize(
    "aliases",
    [
        {"start": "search"},
        {"plugins": "search"},
        {"find_reme": "search"},
        {"list": "search"},
        {"upload": "search"},
        {"download": "search"},
        {"push": "upload"},
        {"ls": "list"},
        {"": "search"},
        {"bad name": "search"},
        {"shortcut": "../search"},
        {"a": "b", "b": "search"},
        {"a": "b", "b": "a"},
        {"a": "a"},
    ],
)
def test_invalid_cli_aliases(aliases):
    """Fail before dispatch for ambiguous names and aliases to non-Job actions."""
    with pytest.raises(ValidationError, match="cli_aliases"):
        ApplicationConfig(service={"cli_aliases": aliases})


def test_cli_alias_cannot_shadow_configured_job():
    """An alias cannot silently redirect a Job even when that Job is disabled."""
    with pytest.raises(ValidationError, match="shadow configured Jobs: read"):
        ApplicationConfig(
            service={"cli_aliases": {"read": "reme_read"}},
            jobs={"read": {"enabled": False}, "reme_read": {}},
        )


def test_tool_names_have_one_namespace_and_cannot_collide():
    from reme.core.job_scope import tool_name

    assert tool_name("read") == tool_name("reme_read") == "reme_read"
    ApplicationConfig(jobs={"read": {"enable_tool": False}, "reme_read": {}})
    with pytest.raises(ValidationError, match="Conflicting tool name"):
        ApplicationConfig(jobs={"read": {}, "reme_read": {"backend": "cron", "enable_serve": True}})
    for backend in ("cron", "background"):
        ApplicationConfig(jobs={"read": {}, "reme_read": {"backend": backend}})
    with pytest.raises(ValidationError, match="Conflicting tool name"):
        ApplicationConfig(jobs={"read": {}, "reme_read": {}})


@pytest.mark.parametrize("service", [{"backend": "cli"}, {"job": "version"}, {"job_args": {}}])
def test_single_invocation_is_a_cli_action(service):
    with pytest.raises(ValidationError, match="reme start job="):
        ApplicationConfig(service=service)


@pytest.mark.parametrize("group", ["job", "service", "step"])
def test_execution_types_cannot_be_managed_as_resources(group):
    with pytest.raises(ValidationError, match="Invalid types under components"):
        ApplicationConfig(components={group: {"default": {"backend": "example"}}})


def test_tool_names_are_unique_among_published_tools():
    ApplicationConfig(jobs={"chat": {"backend": "stream"}, "reme_chat": {}})
    ApplicationConfig(service={"jobs": ["read"]}, jobs={"read": {}, "reme_read": {}})
    ApplicationConfig(service={"jobs": []}, jobs={"read": {}, "reme_read": {}})


def test_file_step_grants_belong_to_each_application():
    from reme.core.context import ApplicationContext
    from reme.core.registry import resolve_step
    from reme.schema import JobConfig

    job = JobConfig(steps=[{"backend": "fs_shell_step", "read_paths": ["daily_dir", "remefs://fixed"]}])
    plugin = JobConfig(steps=[{"backend": "external", "read_paths": ["plugin-relative"]}])
    for root in ("diary", "notes/today"):
        context = ApplicationContext(jobs={"shell": job, "other": plugin}, daily_dir=root)
        cls, options = resolve_step(job.steps[0], context)
        assert list(map(str, cls(**options).kwargs["read_paths"])) == [f"remefs://{root}", "remefs://fixed"]
    assert job.steps[0].read_paths == ["daily_dir", "remefs://fixed"]
    assert plugin.steps[0].read_paths == ["plugin-relative"]


@pytest.mark.parametrize("root", ["resource", "Agents/private", "handoffs", "handoffs/subdir", "indexes"])
def test_note_grants_cannot_include_private_directories(root):
    with pytest.raises(ValidationError, match="overlaps"):
        ApplicationConfig(
            components={"file_system": {"default": {"backend": "base"}}},
            auto_memory_dir="handoffs/subdir",
            daily_dir=root,
        )

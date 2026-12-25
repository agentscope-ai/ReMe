"""Argument errors should explain the public Job contract without quoting input values."""

import pytest

from reme.jobs import SequentialJob, StreamJob
from reme.schema.response import JOB_ERROR_METADATA_KEY

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize(
    ("job", "arguments", "hint"),
    [
        ("list_context", {"project_name": "x"}, "'project_name' requires type='project'"),
        ("list_context", {"type": "global", "agent_name": "x"}, "'agent_name' requires type='plugin'"),
        ("list_context", {"agent_name": "x"}, "'agent_name' requires type='plugin'"),
        (
            "list_context",
            {"type": "project", "session_id": "x"},
            "With 'session_id', omit 'type' or use type='session'",
        ),
        (
            "list_context",
            {"type": "plugin", "group_by": "harness"},
            "With 'group_by', omit 'type' or use type='session'",
        ),
        (
            "list_context",
            {"project_name": "x", "agent_name": "y"},
            "Cannot combine 'project_name' and 'agent_name'",
        ),
        (
            "list_context",
            {"type": "plugin", "agent_name": "x", "harness": "y"},
            "Cannot combine 'harness' and 'agent_name'",
        ),
        ("list_context", {"limit": 21}, "'limit' must be <= 20"),
        ("list_context", {"page": 0}, "'page' must be >= 1"),
        ("list_context", {"limit": "private"}, "'limit' must be an integer"),
        ("list_context", {"type": "private"}, "'type' must be one of [global, session, project, plugin]"),
        ("list_context", {"group_by": "private"}, "'group_by' must be 'harness'"),
        ("list_context", {"limti": "private"}, "Unknown argument 'limti'"),
        ("shell", {}, "Missing required argument 'cmd'"),
        ("python", {"code": ""}, "'code' must not be empty"),
        ("search", {"tags": ["valid", ""]}, "'tags[1]' must not be empty"),
    ],
)
async def test_job_argument_hints(make_app, job, arguments, hint):
    async with make_app() as app:
        result = await app.run_job(job, **arguments)
        assert not result.success
        assert result.answer == f"ValueError: Invalid {job} arguments: {hint}"
        assert result.metadata[JOB_ERROR_METADATA_KEY] == {"type": "ValueError", "module": "builtins", "causes": []}


async def test_dependency_uses_merged_arguments_and_original_schema(make_app):
    jobs = {"list_context": {"defaults": {"type": "global"}}}
    async with make_app(jobs=jobs) as app:
        result = await app.run_job("list_context", harness="codex")
        assert not result.success
        assert result.answer.endswith("'harness' requires type='session'")
        assert (await app.run_job("list_context", harness="codex", type="session")).success


async def test_dependency_can_omit_a_matching_default(make_app):
    jobs = {"list_context": {"defaults": {"type": "session"}}}
    async with make_app(jobs=jobs) as app:
        result = await app.run_job("list_context", harness="codex", type="project")
        assert result.answer.endswith("With 'harness', omit 'type' or use type='session'")
        assert (await app.run_job("list_context", harness="codex")).success


async def test_complex_rules_never_echo_input(make_app):
    async with make_app() as app:
        result = await app.run_job("shell", cmd="echo private", execution_timeout="private")
        assert result.answer == "ValueError: Invalid shell arguments at $.execution_timeout (anyOf)"
        for arguments in ({"private\nkey": 1}, {"code": {"private": "value"}}, {"code": "private", "extra": "private"}):
            result = await app.run_job("python", **arguments)
            assert not result.success
            assert "private" not in result.model_dump_json()


@pytest.mark.parametrize(
    "mapping", [{"patternProperties": {".*": {"type": "string"}}}, {"additionalProperties": {"type": "string"}}]
)
async def test_dynamic_keys_are_never_rendered(mapping):
    job = SequentialJob(name="import_data", parameters={"additionalProperties": False, "properties": {"data": mapping}})
    result = await job(data={"private_key": {"private_value": True}})
    assert not result.success
    assert "private" not in result.model_dump_json()


async def test_stream_job_uses_its_own_schema():
    parameters = {
        "additionalProperties": False,
        "properties": {"file": {}, "mode": {}},
        "if": {"required": ["file"]},
        "then": {"required": ["mode"], "properties": {"mode": {"const": "local"}}},
    }
    job = StreamJob(name="import_data", parameters=parameters)
    async with job.stream(file="private") as stream:
        events = [event async for event in stream]
    assert [event.chunk_type for event in events] == ["error", "done"]
    assert events[0].chunk == "Invalid import_data arguments: 'file' requires mode='local'"


async def test_schema_values_and_complex_conditions():
    parameters = {
        "additionalProperties": False,
        "properties": {"mode": {"enum": ["read-only", "write"]}, "file": {"type": ["string", "null"]}},
        "if": {"required": ["mode"], "properties": {"mode": {"const": "write"}}},
        "then": {"required": ["file"]},
    }
    job = SequentialJob(name="import_data", parameters=parameters)
    assert (await job(mode="private")).answer.endswith("'mode' must be one of ['read-only', 'write']")
    assert (await job(file=123)).answer.endswith("'file' must have one of the types [string, null]")
    assert (await job(mode="write")).answer.endswith("Missing required argument 'file'")
    assert (await job(mode="read-only")).success

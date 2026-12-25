"""Per-invocation visibility and trusted Job arguments."""

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy

from ..schema.request import private_argument

# A batch supplies its private Inbox Job and SDK descriptions. Transport visibility is independent.
agent_tools = ContextVar("reme_agent_tools", default=None)
tool_scope = ContextVar("reme_tool_scope", default=None)


def tool_name(job_name: str) -> str:
    """Expose a namespaced tool while keeping the Job name for authorization."""
    if job_name.startswith("reme_"):
        raise ValueError(f"Use a Job name without the reserved reme_ prefix: {job_name!r}")
    return f"reme_{job_name}"


def private_job():
    scope = agent_tools.get()
    return scope.private_job if scope else None


def is_tool_job(job):
    """Jobs callable with JSON arguments through both MCP and embedded agents."""
    return private_job() is job or (
        job.exposure == "tool" and getattr(job, "backend", None) not in {"stream", "background"}
    )


def public_jobs(jobs, allowlist, *, tools_only=False, scope=None):
    """Apply the same publication rules to declared and live Jobs."""
    for name, job in jobs.items():
        if not job.enabled or job.exposure == "internal" or job.backend == "background":
            continue
        if (allowlist is not None and name not in allowlist) or (scope is not None and name not in scope):
            continue
        if not tools_only or is_tool_job(job):
            yield name, job


def published_jobs(jobs, allowlist):
    """Reject incomplete service registrations before starting or replacing a worker."""
    public = dict(public_jobs(jobs, allowlist, scope=tool_scope.get()))
    if allowlist is not None:
        selected = set(allowlist)
        if missing := selected.difference(jobs):
            raise KeyError(f"Service jobs not found: {', '.join(sorted(missing))}")
        if unavailable := selected.difference(public):
            raise ValueError(f"Service jobs are not enabled for serving: {', '.join(sorted(unavailable))}")
    return public


def visible_jobs(context, *, tools_only=False):
    """Narrow the public catalog to the current invocation and transport."""
    jobs = public_jobs(context.jobs, context.app_config.service.jobs, tools_only=tools_only, scope=tool_scope.get())
    for name, _ in jobs:
        yield name


@contextmanager
def service_tool_scope(registered_names):
    """Grant nested calls only tools actually registered on this transport."""
    if registered_names is None:
        yield
        return
    parent = tool_scope.get()
    names = frozenset(registered_names) if parent is None else parent.intersection(registered_names)
    token = tool_scope.set(names)
    try:
        yield
    finally:
        tool_scope.reset(token)


def configured_job_arguments(options: dict | None) -> dict:
    """Only path limits can be configured in advance among private runtime arguments."""
    if options is None:
        return {}
    if not isinstance(options, dict):
        raise ValueError("injected_job_kwargs must be a mapping")
    for name in options:
        if not isinstance(name, str) or (private_argument(name) and name != "_allowed_paths"):
            raise ValueError(f"Invalid injected Job argument: {name!r}")
    return options.copy()


def tool_arguments(arguments: dict, injected: dict, *, owner: str = "the agent") -> dict:
    """Keep transport-owned values private and reject attempts to override them."""
    if any(map(private_argument, arguments)):
        raise ValueError("Private tool arguments cannot be supplied by the caller")
    if conflicts := sorted(injected.keys() & arguments.keys()):
        names = ", ".join(conflicts)
        raise ValueError(f"{names} injected by {owner} and cannot be provided by the caller")
    return {**arguments, **injected}


async def invoke_tool(job, arguments, injected, names, *, owner="the agent"):
    """All SDKs dispatch with raw Job names and the same trusted argument boundary."""
    kwargs = tool_arguments(arguments, injected, owner=owner)
    with service_tool_scope(names):
        return await job(**kwargs)


def project_arguments(schema, values, validator, *, fixed=False):
    """Account for supplied values in the Job's existing same-object conditions."""

    def project(branch):
        if not isinstance(branch, dict):
            return
        required = [key for key in branch.get("required", ()) if key not in values]
        fields = branch.get("properties", {})
        for key in list(fields):
            if key not in values:
                continue
            if validator and not validator.evolve(schema=fields[key]).is_valid(values[key]):
                if fixed:
                    # An incompatible default can be overridden. A fixed value cannot.
                    branch.clear()
                    branch["not"] = {}
                    return
                required.append(key)
            if fixed:
                del fields[key]
        if required or "required" in branch:
            branch["required"] = required
        for keyword in ("allOf", "anyOf", "oneOf"):
            for child in branch.get(keyword, ()):
                project(child)
        for keyword in ("if", "then", "else", "not"):
            project(branch.get(keyword))

    project(schema)


def tool_parameters(job, injected: dict, *, scope=None) -> dict:
    """Return a public input schema without mutating the Job declaration."""
    schema = deepcopy(job.parameters or {})
    if job.single_step:
        schema = job.single_step.implementation.get_parameters(schema, scope)
    fixed = {key: value for key, value in injected.items() if not private_argument(key)}
    if fixed:
        from jsonschema import Draft202012Validator

        fields = schema.get("properties", {})
        validator = Draft202012Validator(schema)
        for key, value in fixed.items():
            rule = fields.get(key, schema.get("additionalProperties", True))
            if not validator.evolve(schema=rule).is_valid(value):
                raise ValueError(f"Invalid injected argument {key!r} for Job {job.name!r}")
        project_arguments(schema, fixed, validator, fixed=True)
        if schema.get("additionalProperties") is not False:
            schema.setdefault("allOf", []).extend({"not": {"required": [key]}} for key in fixed)
    return schema


def agent_tool_definition(job, injected: dict) -> tuple[str, dict]:
    """Render SDK metadata for this invocation without changing the public Job."""
    scope = agent_tools.get()
    parameters = tool_parameters(job, injected, scope=scope)
    if scope is None or not job.single_step:
        return job.description, parameters
    # Batch-specific constraints take precedence over a general service description.
    step = job.single_step.build(job.app_context)
    return step.get_description(scope) or job.description, parameters

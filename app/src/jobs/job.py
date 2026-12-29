"""One input model and one execution path for each job."""

import asyncio
from copy import deepcopy
from dataclasses import replace

from pydantic import TypeAdapter, ValidationError

from ..core.dependencies import links, validate_binding
from ..schema import Actions, FlowError, Request
from ..schema.config import Binding
from .stream import stream_response


def localized(schema, language):
    """Translate schema annotations, preserving keys, examples and literal data."""
    if isinstance(schema, bool):
        return schema
    language = language.strip().lower().replace("_", "-").partition("-")[0]
    result = {key: value for key, value in schema.items() if not key.startswith("description_")}
    translation = schema.get(f"description_{language}")
    if isinstance(translation, str) and translation.strip():
        result["description"] = translation.strip()
    for key in ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas"):
        if key in schema:
            result[key] = {k: localized(v, language) for k, v in schema[key].items()}
    for key in ("allOf", "anyOf", "oneOf", "prefixItems"):
        if key in schema:
            result[key] = [localized(v, language) for v in schema[key]]
    for key in (
        "items",
        "contains",
        "additionalProperties",
        "if",
        "then",
        "else",
        "not",
        "propertyNames",
        "unevaluatedItems",
        "unevaluatedProperties",
        "contentSchema",
    ):
        if isinstance(schema.get(key), dict):
            result[key] = localized(schema[key], language)
    return result


def compile_steps(steps, app, job, path):
    result = []
    for i, data in enumerate(steps):
        key = f"{path}[{i}]"
        if "parallel" in data:
            if len(data) != 1 or not data["parallel"] or any("backend" not in s for s in data["parallel"]):
                raise ValueError(f"{key}.parallel requires ordinary steps")
            result.append(("parallel", compile_steps(data["parallel"], app, job, key + ".parallel")))
        elif "switch" in data:
            if (
                set(data) - {"switch", "cases", "default"}
                or not isinstance(data["switch"], str)
                or not data["switch"].strip()
                or not isinstance(data.get("cases"), dict)
                or not data["cases"]
            ):
                raise ValueError(f"{key}: expected switch, cases and optional default")
            branches = [
                (case, compile_steps(items, app, job, f"{key}.cases.{case}")) for case, items in data["cases"].items()
            ]
            result.append(
                (
                    "switch",
                    (key, data["switch"], branches, compile_steps(data.get("default", []), app, job, key + ".default")),
                )
            )
        else:
            binding = Binding.model_validate(data)
            cls = app.registry.get("step", binding.backend)
            if cls.required_job:
                required = f"{app.registry.source('step', binding.backend)}.{cls.required_job}"
                if required != job.full_name:
                    raise ValueError(f"{key}: {binding.backend} requires job {required}")
            if cls.input_model is not None:
                if job.model is not None and cls.input_model != job.model:
                    raise ValueError(f"{key}: conflicting input models {job.model} and {cls.input_model}")
                job.model = cls.input_model
            job.requires_daemon |= cls.requires_daemon
            result.append(
                (
                    "step",
                    (key, cls, validate_binding(cls, binding, key), dict(links(cls, binding, app.config.components))),
                )
            )
    return result


class _Branch(dict):
    """Isolate parallel writes, including assignments equal to a previous value."""

    def __init__(self, source):
        super().__init__(deepcopy(source))
        self.written = set()

    def __setitem__(self, key, value):
        self.written.add(key)
        super().__setitem__(key, value)

    def update(self, *args, **kwargs):
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def __ior__(self, other):
        self.update(other)
        return self

    def changes(self, base):
        for key in self.keys() | base.keys():
            if key in self.written or key not in self or key not in base or self[key] != base[key]:
                yield key


class Job:
    def __init__(self, app, name, config):
        self.app, self.name, self.config = app, name, config
        self.full_name = app.registry.full_name("jobs", name)
        self.model = None
        self.requires_daemon = False
        self.steps = compile_steps(config.steps, app, self, f"jobs.{name}.steps")
        self.model = self.model or Request
        self.adapter = self.model.adapter if isinstance(self.model, Actions) else TypeAdapter(self.model)
        if config.defaults:
            try:
                self.adapter.validate_python(config.defaults)
            except ValidationError as exc:
                branches = {}
                for error in exc.errors():
                    loc = error["loc"]
                    branch = loc[0] if len(loc) > 1 and hasattr(self.model, "__args__") else None
                    branches.setdefault(branch, set()).add(error["type"])
                if not any(errors == {"missing"} for errors in branches.values()):
                    raise ValueError(f"jobs.{name}.defaults: invalid defaults") from None

    @property
    def description(self):
        return (
            (self.config.description_zh if self.app.config.language == "zh" else "")
            or self.config.description
            or self.name
        )

    def schema(self, caller=None):
        data = self.model.schema() if isinstance(self.model, Actions) else self.adapter.json_schema()
        data.setdefault("type", "object")
        branches = [data]
        for key in ("anyOf", "oneOf"):
            for candidate in data.get(key, []):
                ref = candidate.get("$ref", "").removeprefix("#/$defs/")
                branches.append(data.get("$defs", {}).get(ref, candidate))
        for branch in branches:
            for k, v in self.config.defaults.items():
                if k in branch.get("properties", {}):
                    prop = branch["properties"][k]
                    if prop.get("const", v) != v or v not in prop.get("enum", [v]):
                        continue
                    branch["properties"][k]["default"] = v
                    if k in branch.get("required", []):
                        branch["required"].remove(k)
        result = localized(data, self.app.config.language)
        assert isinstance(result, dict)
        return result

    def parse(self, params):
        try:
            return self.adapter.validate_python({**deepcopy(self.config.defaults), **params})
        except ValidationError as exc:
            bad = exc.errors()[0]
            raise FlowError("invalid_request", ".".join(map(str, bad["loc"])) + " " + bad["type"]) from None

    def prepare_call(self, params, caller):
        req = self.parse(params)
        return req, getattr(req, "action", None)

    def stream(self, params, caller, *, prepared=None):
        return stream_response(self, params, caller, prepared=prepared)

    async def run(self, ctx):
        return await self._execute(self.steps, ctx)

    async def _execute(self, steps, ctx):
        answer = None
        for op, spec in steps:
            if op == "parallel":
                await self._parallel(spec, ctx)
                answer = None
            elif op == "switch":
                path, field, branches, default = spec
                if field not in ctx.values:
                    raise FlowError("missing_value", f"{path}: missing {field}")
                value = ctx.values[field]
                selected = next((branch for k, branch in branches if type(k) is type(value) and k == value), default)
                answer = await self._execute(selected, ctx)
            else:
                key, cls, settings, refs = spec
                ctx.execution["step"] = key
                obj = cls()
                obj.settings = settings.model_copy(deep=True)
                for attr, (kind, names, many) in refs.items():
                    targets = [await self.app.graph.get(kind, name) for name in names]
                    setattr(obj, attr, targets if many else next(iter(targets), None))
                answer = await obj.execute(ctx)
        return answer

    async def _parallel(self, branches, ctx):
        children = [
            replace(ctx, values=_Branch(ctx.values), metadata=_Branch(ctx.metadata), execution=dict(ctx.execution))
            for _ in branches
        ]
        tasks = [
            asyncio.create_task(self._execute([branch], child))
            for branch, child in zip(branches, children, strict=True)
        ]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for task, child in zip(tasks, children, strict=True):
                if task.done() and not task.cancelled() and task.exception():
                    ctx.execution["step"] = child.execution["step"]
                    break
            raise
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        # Check both maps for conflicts before publishing any branch writes.
        changes = []
        for attr in ("values", "metadata"):
            base = getattr(ctx, attr)
            updates = {}
            for (_, spec), child in zip(branches, children, strict=True):
                branch = getattr(child, attr)
                for k in branch.changes(base):
                    if k in updates:
                        raise FlowError("conflicting_writes", f"{attr}.{k}: {updates[k][0]} and {spec[0]}")
                    updates[k] = (spec[0], branch)
            changes.append((base, updates))
        for base, updates in changes:
            for key, (_, branch) in updates.items():
                if key in branch:
                    base[key] = branch[key]
                else:
                    base.pop(key, None)

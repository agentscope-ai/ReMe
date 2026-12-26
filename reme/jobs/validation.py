"""Explain Job argument constraints without exposing request values."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from jsonschema import Draft202012Validator, ValidationError


_BOUNDS = {"minimum": ">=", "maximum": "<=", "exclusiveMinimum": ">", "exclusiveMaximum": "<"}
_DYNAMIC_KEYS = {"additionalProperties", "patternProperties", "propertyNames", "unevaluatedProperties"}


def _literal(value) -> str:
    return repr(value) if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _missing(error: ValidationError) -> str:
    return next(key for key in error.validator_value if key not in error.instance)


def _dependency(error: ValidationError, schema: dict, arguments: dict) -> tuple[str, str, object] | None:
    """Only explain simple presence checks. Other conditions may depend on the field's value."""
    path = list(error.absolute_schema_path)
    rule = schema
    match path:
        case ["allOf", int(index), *tail] if index < len(schema.get("allOf", ())):
            rule, path = schema["allOf"][index], tail
    match path:
        case ["then", "required"]:
            key = _missing(error)
        case ["then", "properties", field, "const"]:
            key = field
        case _:
            return None

    match rule:
        case {"if": dict(condition), "then": {"properties": properties}}:
            constraint = properties.get(key)
        case _:
            return None
    if not isinstance(constraint, dict) or "const" not in constraint or not key.isidentifier():
        return None

    branches = condition["anyOf"] if condition.keys() == {"anyOf"} else [condition]
    for branch in branches:
        match branch:
            case {"required": [source]} if len(branch) == 1 and source in arguments:
                return source, key, constraint["const"]
    return None


def _dependency_hint(error: ValidationError, validator: Draft202012Validator, arguments: dict, defaults: dict):
    dependency = _dependency(error, validator.schema, arguments)
    if dependency is None:
        return None
    source, key, expected = dependency
    assignment = f"{key}={_literal(expected)}"
    # Test the suggested correction against the full schema, including other active conditions.
    omitted = arguments.copy()
    omitted.pop(key, None)
    if key in defaults:
        omitted[key] = defaults[key]
    can_omit = validator.is_valid(omitted)
    corrected = {**arguments, key: expected}
    conflict = next(validator.iter_errors(corrected), None)
    if conflict is not None:
        other = _dependency(conflict, validator.schema, corrected)
        if not can_omit and other and other[1] == key and other[0] != source:
            return f"Cannot combine {source!r} and {other[0]!r}"
        return None
    if can_omit:
        return f"With {source!r}, omit {key!r} or use {assignment}"
    return f"{source!r} requires {assignment}"


def _hint(error: ValidationError, path: str) -> str | None:
    field = path.removeprefix("$.")
    value = error.validator_value
    match error.validator:
        case "required":
            missing = _missing(error)
            name = missing if path == "$" else f"{field}.{missing}"
            return f"Missing required argument {name!r}"
        case "additionalProperties" if not error.path and not error.schema.get("patternProperties"):
            known = error.schema.get("properties", {})
            extra = next(k for k in error.instance if k not in known)
            if len(extra) <= 64 and extra.isidentifier():
                return f"Unknown argument {extra!r}"
        case "type" if isinstance(value, list):
            return f"{field!r} must have one of the types [{', '.join(value)}]"
        case "type":
            article = "an" if value in ("array", "integer", "object") else "a"
            return f"{field!r} must be null" if value == "null" else f"{field!r} must be {article} {value}"
        case op if op in _BOUNDS:
            return f"{field!r} must be {_BOUNDS[op]} {value}"
        case "minLength":
            if value == 1:
                return f"{field!r} must not be empty"
            return f"{field!r} must contain at least {value} characters"
        case "enum":
            plain = all(isinstance(item, str) and item.isidentifier() for item in value)
            choices = ", ".join(value if plain else map(_literal, value))
            return f"{field!r} must be one of [{choices}]"
        case "const":
            return f"{field!r} must be {_literal(value)}"
    return None


def validate_arguments(name: str, validator: Draft202012Validator, arguments: dict, defaults: dict) -> None:
    """Report the first violation. ValidationError.message and its exception chain include caller data."""
    error = next(validator.iter_errors(arguments), None)
    if error is None:
        return
    # Dynamic object keys are caller data, even if they look like ordinary identifiers.
    if _DYNAMIC_KEYS.intersection(list(error.absolute_schema_path)[:-1]):
        raise ValueError(f"Invalid {name} arguments at $ ({error.validator})")
    path = error.json_path
    hint = _dependency_hint(error, validator, arguments, defaults) or _hint(error, path)
    if hint:
        raise ValueError(f"Invalid {name} arguments: {hint}")
    raise ValueError(f"Invalid {name} arguments at {path} ({error.validator})")

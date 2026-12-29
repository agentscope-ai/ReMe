"""One schema per action. The same adapter drives validation, help and tool discovery."""

from functools import reduce
from operator import or_
from typing import Annotated, Any, Literal

from pydantic import Field, TypeAdapter, create_model

from .job import Request


class Actions:
    def __init__(self, title, **branches):
        self.models = {}
        for op, fields in branches.items():
            if isinstance(fields, type) and issubclass(fields, Request):
                action = fields.model_fields.get("action")
                if not action or action.annotation != Literal[op]:
                    raise ValueError(f"Expected {fields.__name__}.action to be Literal[{op!r}]")
                self.models[op] = fields
                continue
            schema: dict[str, Any] = {"action": (Literal[op], ...)}
            schema.update({k: (v if isinstance(v, tuple) else (v, ...)) for k, v in fields.items()})
            self.models[op] = create_model(title + op.title(), __base__=Request, **schema)
        # The discriminated union depends on the action names supplied at runtime.
        union = reduce(or_, self.models.values())
        tagged: Any = Annotated[union, Field(discriminator="action")]
        self.adapter = TypeAdapter(tagged)

    def validate(self, params):
        return self.adapter.validate_python(params)

    def schema(self):
        data = self.adapter.json_schema()
        definitions = data.get("$defs", {})
        branches = [definitions.pop(b["$ref"].split("/")[-1]) for b in data["oneOf"]]
        props = {}
        for branch in branches:
            for name, field in branch["properties"].items():
                if name not in props:
                    props[name] = field
                elif props[name] != field:
                    # Distinct constraints (e.g. optional vs required names) belong to each branch.
                    props[name] = {}
        props["action"] = {"type": "string", "enum": [b["properties"]["action"]["const"] for b in branches]}
        return {
            "type": "object",
            "properties": props,
            "required": ["action"],
            "oneOf": branches,
            "$defs": definitions,
            "additionalProperties": False,
        }

"""One schema per action. The same adapter drives validation, help and tool discovery."""

from functools import reduce
from operator import or_
from typing import Annotated, Any, Literal, TypeAlias

from pydantic import AfterValidator, Field, StrictInt, TypeAdapter, create_model

from .job import Request

Name: TypeAlias = Annotated[str, Field(min_length=1, max_length=512)]
Limit: TypeAlias = Annotated[int, Field(gt=0, le=1000)]
OptionalName: TypeAlias = Name | None
Cursor: TypeAlias = Annotated[Name | StrictInt, AfterValidator(str)]
OptionalCursor: TypeAlias = Cursor | None
PAGE = {"cursor": (OptionalCursor, None), "limit": (Limit, 50)}
NAME = {"name": Name}
FILTER = {"name": (OptionalName, None)}
EXPECTED = {"expected_worker_id": Name}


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


ManageJobsRequest = Actions(
    "Job",
    list={**PAGE, "state": (Name | None, None)},
    get=NAME,
    running={**FILTER, **PAGE},
    history={**NAME, **PAGE, "state": (Name | None, None), "execution_id": (Name | None, None)},
    stats=FILTER,
    pause={**NAME, **EXPECTED},
    resume={**NAME, **EXPECTED},
    cancel={**NAME, **EXPECTED, "execution_id": Name},
    restart={**NAME, **EXPECTED},
)
TARGET = {"kind": Name, "name": Name}
ManageComponentsRequest = Actions(
    "Component", list={"kind": (Name | None, None)}, get=TARGET, health=TARGET, stats=TARGET
)
ManagePluginsRequest = Actions("Plugin", list={}, get=NAME)

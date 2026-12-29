"""Management requests and cursor pagination."""

from typing import Annotated, Literal, TypeAlias

from pydantic import AfterValidator, Field, StrictInt

from .actions import Actions
from .common import FlowError

Name: TypeAlias = Annotated[str, Field(min_length=1, max_length=512)]
Limit: TypeAlias = Annotated[int, Field(gt=0, le=1000)]
OptionalName: TypeAlias = Name | None
Cursor: TypeAlias = Annotated[Name | StrictInt, AfterValidator(str)]
OptionalCursor: TypeAlias = Cursor | None
PAGE = {"cursor": (OptionalCursor, None), "limit": (Limit, 50)}
NAME = {"name": Name}
FILTER = {"name": (OptionalName, None)}
EXPECTED = {"expected_worker_id": Name}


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


ManageServiceRequest = Actions(
    "Service",
    status={"restart_id": (Name | None, None)},
    get_launch={},
    restart={
        "expected_worker_id": (Name | None, None),
        "env": (
            dict[str, str | dict] | None,
            Field(None, description="Replace all editable variables. Omit to reuse them. Send {} to clear them."),
        ),
        "cli_args": (
            dict | None,
            Field(
                None, description="Replace all CLI arguments, including config. Omit to reuse them. Send {} to reset."
            ),
        ),
    },
    diagnose={},
    logs={**PAGE, "source": (Literal["daemon", "worker"], "worker")},
    history=PAGE,
    drain=EXPECTED,
    resume=EXPECTED,
)


ID = {"task_id": Name}
ManageTaskRequest = Actions(
    "Task",
    types=FILTER,
    list={**FILTER, **PAGE, "state": (Name | None, None)},
    get=ID,
    logs={**ID, **PAGE},
    stop={**ID, "grace_seconds": (Annotated[int, Field(ge=0, le=60)], 10)},
    delete=ID,
    cleanup={
        **FILTER,
        "retention_days": Annotated[int, Field(gt=0)],
        "limit": (Limit, 100),
        "dry_run": (bool, True),
    },
    stats=FILTER,
)


def page(rows, req):
    if req.cursor and not req.cursor.isdecimal():
        raise FlowError("invalid_request", "cursor")
    offset = int(req.cursor or 0)
    end = offset + req.limit
    return {"items": rows[offset:end], "next_cursor": str(end) if end < len(rows) else None}

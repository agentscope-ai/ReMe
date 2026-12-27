from typing import Annotated

from pydantic import Field

from .management import FILTER, PAGE, Actions, Limit, Name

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

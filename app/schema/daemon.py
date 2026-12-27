from typing import Literal

from .management import EXPECTED, PAGE, Actions, Name

ManageServiceRequest = Actions(
    "Service",
    status={"restart_id": (Name | None, None)},
    get_launch={},
    restart={"expected_worker_id": (Name | None, None), "env": (dict[str, str | dict], {}), "cli_args": (dict, {})},
    diagnose={},
    logs={**PAGE, "source": (Literal["daemon", "worker"], "worker")},
    history=PAGE,
    drain=EXPECTED,
    resume=EXPECTED,
)

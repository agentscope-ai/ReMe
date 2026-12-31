"""CLI input, local file transfers and command output for ReMe Jobs."""

import sys

from ..schema.file_transfer import FILE_TRANSFER_JOBS
from .output import execution_data

_STDIN = {
    "file-system.shell": "cmd",
    "file-system.python": "code",
    "file-system.apply_patch": "patch",
    "app.manage_agent": "task",
    "app.manage_project": "task",
}


def stdin_field(job, params):
    if "." in job:
        field = _STDIN.get(job)
    else:
        field = next((v for k, v in _STDIN.items() if k.endswith("." + job)), None)
    if field == "task" and params.get("action") != "update_task":
        return None
    return field if field not in params else None


async def transfer(job, params, *, client=None, app=None):
    action = FILE_TRANSFER_JOBS.get(job)
    if action is None:
        return None

    from reme.plugins.file_system.transfer.client import transfer as transfer_file

    from ..schema import TransferRequest

    async def run(**args):
        return await app.call(action, **args)

    args = TransferRequest.model_validate(params)
    answer = await transfer_file(action, client=client, job=run if app else None, **args.model_dump())
    return {"success": True, "answer": answer, "metadata": {}}


def render(result, options):
    if options.json or options.output:
        return False

    data = execution_data(result.get("metadata", {}))
    if not data:
        return False
    sys.stdout.write(data.get("stdout", ""))
    sys.stderr.write(data.get("stderr", ""))
    if data["exit_code"]:
        raise SystemExit(data["exit_code"])
    return True

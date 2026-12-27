"""CLI input, local file transfers and command output for ReMe Jobs."""

import sys

from ...constants import FILE_TRANSFER_JOBS

_STDIN = {
    "file-system.shell": "cmd",
    "file-system.python": "code",
    "file-system.apply_patch": "patch",
    "context-agent.manage_agent": "task",
    "auto-project.manage_project": "task",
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
    if job not in FILE_TRANSFER_JOBS:
        return None

    from reme.plugins.file_system.client.transfer import transfer as transfer_file

    from ...schema.file_transfer import TransferRequest

    async def run(**args):
        return await app.call(job, **args)

    args = TransferRequest.model_validate(params)
    answer = await transfer_file(FILE_TRANSFER_JOBS[job], client=client, job=run if app else None, **args.model_dump())
    return {"success": True, "answer": answer, "metadata": {}}


def render(result, options):
    if options.json or options.output:
        return False

    from ...utils.execution import execution_data

    data = execution_data(result.get("metadata", {}))
    if not data:
        return False
    sys.stdout.write(data.get("stdout", ""))
    sys.stderr.write(data.get("stderr", ""))
    if data["exit_code"]:
        raise SystemExit(data["exit_code"])
    return True

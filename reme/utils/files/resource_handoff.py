"""Durable upload-to-event handoffs, serialized with resource retention scans."""

from pathlib import Path

from ...schema.resource_delivery import ResourceUploadHandoff
from ..async_utils import complete_in_thread
from .path_lock import get_path_lock
from .workspace_files import WorkspaceFiles

UPLOAD_HANDOFF_FILENAME = ".upload.json"


def register_upload_handoff(files: WorkspaceFiles, package: Path, handoff: ResourceUploadHandoff) -> None:
    """Merge retryable event recipients while the receiver's source and root locks are held."""
    path = package / UPLOAD_HANDOFF_FILENAME
    current = ResourceUploadHandoff.model_validate(files.read_json(path, handoff.model_dump()))
    if current.resource_dir != handoff.resource_dir:
        raise ValueError("Uploaded resource handoff belongs to a different root")
    for identifier, names in handoff.pending.items():
        current.pending[identifier] = sorted(set(current.pending.get(identifier, [])) | set(names))
    files.write_json(path, current.model_dump(mode="json"))


async def acknowledge_upload_handoffs(files: WorkspaceFiles, events, completed) -> None:
    """Release only terminal recipient results after durable Inbox admission."""
    if not completed:
        return
    receipts: dict[Path, set[str]] = {}
    for event in events:
        for relative in event.paths:
            target = files.path(relative)
            parent = target if target.is_dir() else target.parent
            while parent != files.workspace:
                path = parent / UPLOAD_HANDOFF_FILENAME
                if path.exists():
                    receipts.setdefault(files.checked(path), set()).add(event.id)
                    break
                parent = parent.parent
    for path, identifiers in receipts.items():
        saved = await complete_in_thread(files.read_json, path, None)
        if saved is None:
            continue
        state = ResourceUploadHandoff.model_validate(saved)
        if not identifiers.intersection(state.pending):
            continue
        root = files.path(state.resource_dir)
        if not path.is_relative_to(root):
            raise ValueError("Upload handoff must remain inside its resource root")
        async with await get_path_lock(root):
            saved = await complete_in_thread(files.read_json, path, None)
            if saved is None:
                continue
            current = ResourceUploadHandoff.model_validate(saved)
            if current.resource_dir != state.resource_dir:
                raise ValueError("Upload handoff root changed during acknowledgement")
            for identifier in identifiers:
                if identifier in current.pending:
                    remaining = sorted(set(current.pending[identifier]) - set(completed))
                    if remaining:
                        current.pending[identifier] = remaining
                    else:
                        del current.pending[identifier]
            await complete_in_thread(files.write_json, path, current.model_dump(mode="json"))

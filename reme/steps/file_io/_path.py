"""Path resolution, validation, and filetype gating for CRUD steps."""

from pathlib import Path

from ...utils.files.filename import validate_filename_component
from ...utils.logger_utils import get_logger

logger = get_logger(log_to_file=False)

NON_MD_WARNING = (
    "non-markdown file detected; CRUD operations are recommended on markdown files. "
    "Operating in compatibility mode may carry risks of errors."
)

NON_IMAGE_WARNING = (
    "non-image file detected; CRUD image operations are recommended on standard image formats. "
    "Operating in compatibility mode may carry risks of errors."
)

IMAGE_MIME_BY_EXT: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".tiff": "image/tiff",
    ".heic": "image/heic",
}

IMAGE_SUFFIXES = frozenset(IMAGE_MIME_BY_EXT)


def display_path(workspace_path: Path, target: Path) -> str:
    """Return ``target`` as a workspace-relative POSIX path for user-facing messages.

    Falls back to the absolute string when ``target`` is not under ``workspace_path``.
    """
    try:
        return target.relative_to(workspace_path).as_posix()
    except ValueError:
        return str(target)


# pylint: disable=too-many-return-statements
def resolve_path(
    workspace_path: Path,
    raw: str,
    *,
    allow_empty: bool = False,
) -> tuple[Path | None, str | None]:
    """Resolve a `path=` argument against ``workspace_path``.

    Returns ``(abs_path, None)`` on success, or ``(None, error_message)`` on failure.
    """
    if not raw or not str(raw).strip():
        if allow_empty:
            return workspace_path.resolve(), None
        return None, "`path` is required"
    s = str(raw).strip()
    # ``~`` paths refer to the user's home directory rather than the workspace.
    # They are deliberately unsupported: do not expand them (which could make a
    # home-relative path look like a workspace escape), and report them as a
    # missing target to callers.
    if s.startswith("~"):
        return None, f"file {s!r} does not exist"
    p = Path(s)
    workspace = workspace_path.resolve()
    if p.is_absolute():
        logger.info("absolute path detected, recommending relative paths")
        target = p.resolve()
    else:
        for part in p.parts:
            err = validate_filename_component(part, kind="path component")
            if err:
                return None, err
        target = (workspace / p).resolve()
    if not target.is_relative_to(workspace):
        return None, "`path` must stay inside the workspace"
    return target, None


def check_path_permission(
    workspace_path: Path,
    target: Path,
    allowed_paths,
    *,
    constraint_name: str = "_allowed_paths",
) -> bool:
    """Return whether ``target`` is covered by the optional allowed-path scope.

    ``None`` leaves access unrestricted. Existing files allow that exact path;
    existing directories allow their descendants. Missing entries are treated
    as directory-like path prefixes, so a scoped ``write`` may create the path
    itself or a descendant. Containment is path-component based, never a string
    prefix. Entries beginning with ``~`` are ignored. Invalid constraints and
    workspace-escaping entries fail closed.
    """
    if allowed_paths is None:
        return True
    if isinstance(allowed_paths, (str, Path)):
        allowed_paths = [allowed_paths]
    if not isinstance(allowed_paths, (list, tuple)) or not allowed_paths:
        logger.warning(f"invalid {constraint_name} constraint; denying access (fail closed)")
        return False

    allowed_files: list[Path] = []
    allowed_dirs: list[Path] = []
    for raw in allowed_paths:
        if not isinstance(raw, (str, Path)):
            logger.warning(
                f"invalid {constraint_name} entry {raw!r} (must be str or Path); denying access (fail closed)"
            )
            return False
        raw_string = str(raw).strip()
        if raw_string.startswith("~"):
            logger.warning(f"home-relative {constraint_name} entry {raw_string!r}; skipping")
            continue
        resolved, err = resolve_path(workspace_path, raw_string)
        if err or resolved is None:
            logger.warning(f"invalid {constraint_name} entry {raw_string!r} ({err}); denying access (fail closed)")
            return False
        if resolved.is_file():
            allowed_files.append(resolved)
        else:
            allowed_dirs.append(resolved)

    resolved_target = target.resolve()
    return resolved_target in allowed_files or any(
        resolved_target.is_relative_to(directory) for directory in allowed_dirs
    )


def check_write_permission(
    workspace_path: Path,
    target: Path,
    allowed_paths,
    allowed_write_paths,
) -> bool:
    """Return whether ``target`` is permitted by both ``_allowed_paths`` and ``_allowed_write_paths``.

    Both constraints apply simultaneously (logical AND): ``_allowed_write_paths``
    can narrow write access without widening any outer ``_allowed_paths`` scope,
    while read-only steps continue consulting ``_allowed_paths`` alone.
    """
    return check_path_permission(workspace_path, target, allowed_paths) and check_path_permission(
        workspace_path,
        target,
        allowed_write_paths,
        constraint_name="_allowed_write_paths",
    )


def _resolve_scope_entries(workspace: Path, scope) -> list[tuple[Path, bool]] | None:
    """Resolve a path-scope argument into ``(abs_path, is_existing_file)`` pairs, or ``None`` if invalid."""
    if isinstance(scope, (str, Path)):
        scope = [scope]
    if not isinstance(scope, (list, tuple)) or not scope:
        return None
    entries: list[tuple[Path, bool]] = []
    for raw in scope:
        if not isinstance(raw, (str, Path)):
            return None
        raw_string = str(raw).strip()
        if raw_string.startswith("~"):
            continue
        resolved, err = resolve_path(workspace, raw_string)
        if err or resolved is None:
            return None
        entries.append((resolved, resolved.is_file()))
    return entries


def narrow_allowed_paths(workspace_path: Path, existing, extra) -> list[str]:
    """Intersect an optional existing path scope with ``extra`` (fail-closed on invalid entries).

    Returns workspace-relative POSIX paths (or ``[]`` when the intersection is
    empty or either scope is invalid). ``existing=None`` means unrestricted, so
    ``extra`` becomes the effective scope.
    """
    workspace = workspace_path.resolve()
    right = _resolve_scope_entries(workspace, extra)
    if not right:
        return []

    if existing is None:
        return _format_scope_entries(workspace, [path for path, _is_file in right])

    left = _resolve_scope_entries(workspace, existing)
    if not left:
        return []

    hits: list[Path] = []
    for l_path, l_is_file in left:
        for r_path, r_is_file in right:
            hit = _intersect_scope_pair(l_path, l_is_file, r_path, r_is_file)
            if hit is not None:
                hits.append(hit)
    return _format_scope_entries(workspace, hits)


def _intersect_scope_pair(l_path: Path, l_is_file: bool, r_path: Path, r_is_file: bool) -> Path | None:
    """Return the narrower path covered by both scope entries, or ``None`` when disjoint."""
    if l_is_file and r_is_file:
        return l_path if l_path == r_path else None
    if l_is_file:
        return l_path if l_path.is_relative_to(r_path) else None
    if r_is_file:
        return r_path if r_path.is_relative_to(l_path) else None
    if l_path.is_relative_to(r_path):
        return l_path
    if r_path.is_relative_to(l_path):
        return r_path
    return None


def _format_scope_entries(workspace: Path, paths: list[Path]) -> list[str]:
    """Deduplicate resolved workspace paths into entries accepted by ``resolve_path``."""
    out: list[str] = []
    for path in paths:
        entry = str(workspace) if path == workspace else display_path(workspace, path)
        if entry not in out:
            out.append(entry)
    return out


def gate_md(target: Path) -> tuple[Path, bool]:
    """Markdown gate with compatibility fallback.

    Returns ``(path, is_md)``:
        - No suffix -> auto-append `.md`, ``is_md=True``.
        - `.md` suffix -> ``is_md=True``.
        - Any other suffix -> ``is_md=False`` (caller handles degraded mode).
    """
    if target.suffix == "":
        return target.with_suffix(".md"), True
    if target.suffix.lower() != ".md":
        return target, False
    return target, True


def gate_image(target: Path) -> tuple[Path, bool, str | None]:
    """Image gate with compatibility fallback. Returns ``(path, is_image, mime)``."""
    mime = IMAGE_MIME_BY_EXT.get(target.suffix.lower())
    return target, mime is not None, mime

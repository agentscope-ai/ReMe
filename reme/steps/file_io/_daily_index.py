"""Daily-note helpers: session_id validation + day-index rebuild."""

import datetime
import errno
import re
from pathlib import Path

import frontmatter
import yaml

from ._path import check_path_permission, resolve_path, validate_filename_component
from ...utils.logger_utils import get_logger

logger = get_logger(log_to_file=False)


def validate_session_id(session_id: str) -> str | None:
    """Validate a daily-note session_id. Thin wrapper over :func:`validate_filename_component`."""
    return validate_filename_component(session_id, kind="session_id")


def extract_daily_date(value) -> str | None:
    """Return ``YYYY-MM-DD`` from a date or timestamp-like value, or ``None`` when invalid."""
    text = str(value or "").strip()
    if not text:
        return None
    candidate = text[:10]
    try:
        return datetime.date.fromisoformat(candidate).isoformat()
    except ValueError:
        return None


def parse_daily_date(value) -> str | None:
    """Return a strict ``YYYY-MM-DD`` date, or ``None`` when invalid."""
    text = str(value or "").strip()
    return extract_daily_date(text) if len(text) == 10 else None


_NOTES_OPEN = "<!-- notes:auto -->"
_NOTES_CLOSE = "<!-- /notes:auto -->"
_FENCE_LINE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_LIST_MARKER = re.compile(r"^ {0,3}(?:[-+*]|[0-9]{1,9}[.)]) {1,4}(?=\S)")
_INDEX_HIDDEN_METADATA_KEYS = {"schema_version", "session_id", "source_conversation"}


def _render_notes_block(notes: list[dict]) -> str:
    """Render each note as ``- [[path]] key: val ...`` (one line per note)."""
    if not notes:
        return "(none)"
    lines: list[str] = []
    for note in notes:
        meta: dict = note["metadata"]
        keys = [k for k in ("name", "description") if k in meta]
        keys += [k for k in meta if k not in {"name", "description", *_INDEX_HIDDEN_METADATA_KEYS}]
        parts = [f"- [[{note['path']}]]"] + [
            f"{k}: {str(v).replace(chr(10), ' ')}" for k in keys if (v := meta[k]) not in (None, "")
        ]
        lines.append(" ".join(parts))
    return "\n".join(lines)


def _rebuild_body(body: str, notes_content: str) -> str:
    """Replace or append the auto block, preserving surrounding content."""
    block = f"{_NOTES_OPEN}\n{notes_content}\n{_NOTES_CLOSE}"
    lines = body.split("\n")
    markers = []
    fence = ""
    fence_indent = 0
    list_indents: list[int] = []
    for index, line in enumerate(lines):
        # Markdown list continuation is measured in columns, including tabs.
        logical = line.expandtabs(4)
        indent = len(logical) - len(logical.lstrip(" "))
        if fence and logical.strip() and indent < fence_indent:
            # An unterminated fence ends when its containing list item ends.
            fence = ""
        if fence:
            match = _FENCE_LINE.match(logical[fence_indent:])
            if match:
                delimiter, suffix = match.groups()
                if delimiter[0] == fence[0] and len(delimiter) >= len(fence) and not suffix.strip(" "):
                    fence = ""
            continue

        if logical.strip():
            while list_indents and indent < list_indents[-1]:
                list_indents.pop()
        container_indent = list_indents[-1] if list_indents else 0
        logical = logical[container_indent:]
        while marker_prefix := _LIST_MARKER.match(logical):
            container_indent += marker_prefix.end()
            list_indents.append(container_indent)
            logical = logical[marker_prefix.end() :]
        if match := _FENCE_LINE.match(logical):
            delimiter, suffix = match.groups()
            # CommonMark permits backticks only in a tilde fence's info string.
            if delimiter[0] == "~" or "`" not in suffix:
                fence = delimiter
                fence_indent = container_indent
                continue
        if (marker := line.rstrip(" \t")) in (_NOTES_OPEN, _NOTES_CLOSE):
            markers.append((index, marker))
    if not markers:
        if fence and not fence_indent:
            raise ValueError("cannot append notes block inside an unclosed Markdown code fence")
        return f"{body.rstrip()}\n\n{block}\n" if body.strip() else f"{block}\n"
    if [marker for _, marker in markers] != [_NOTES_OPEN, _NOTES_CLOSE]:
        raise ValueError("invalid notes block markers; expected one opening and one closing marker in order")
    start, end = (index for index, _ in markers)
    return "\n".join([*lines[:start], block, *lines[end + 1 :]])


def scan_notes(workspace_dir: Path, date: str, daily_dir: str, *, allowed_paths=None) -> list[dict]:
    """Walk ``<daily_dir>/<date>/*.md`` and pull each note's frontmatter.

    Files under the date folder are named by note ``name``. Conversation
    identity, when present, lives in frontmatter as ``session_id``.

    Returns one dict per note::

        {"path": str, "metadata": dict}
    """
    try:
        date_dir, err = resolve_path(workspace_dir, f"{daily_dir}/{date}")
        if err or date_dir is None:
            logger.info(f"scan_notes skipped invalid daily path date={date!r} daily_dir={daily_dir!r} error={err!r}")
            return []
        if not date_dir.is_dir():
            return []
        entries = sorted(date_dir.iterdir())
    except RuntimeError:
        # Path.resolve reports symlink loops this way before Python 3.13.
        return []
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            return []
        raise
    out: list[dict] = []
    for md_path in entries:
        if md_path.suffix != ".md":
            continue
        try:
            target = md_path
            if md_path.is_symlink():
                target, err = resolve_path(workspace_dir, str(md_path))
                if err or target is None:
                    continue
            if not check_path_permission(workspace_dir, target, allowed_paths):
                continue
            if not target.is_file():
                continue
        except RuntimeError:
            continue
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                continue
            raise
        try:
            post = frontmatter.loads(target.read_text(encoding="utf-8"))
        except Exception:
            continue
        out.append(
            {
                "path": f"{daily_dir}/{date}/{md_path.name}",
                "metadata": dict(post.metadata or {}),
            },
        )
    return out


async def refresh_day_index(file_store, date: str, daily_dir: str) -> dict:
    """Rebuild ``<daily_dir>/<date>.md`` from the current state of its notes.

    Returns a payload with ``date``, ``path``, ``notes``, ``created``, and
    ``changed``. If an existing derived index cannot be decoded or parsed, the
    payload also contains ``error`` and the original index bytes are untouched.
    """
    workspace_dir = Path(file_store.workspace_path or ".").resolve()
    index_rel = f"{daily_dir}/{date}.md"
    index_abs, err = resolve_path(workspace_dir, index_rel)
    if err or index_abs is None:
        return {
            "date": date,
            "path": index_rel,
            "notes": [],
            "created": False,
            "changed": False,
            "error": err or "invalid path",
        }
    notes = scan_notes(workspace_dir, date, daily_dir)

    notes_payload = [{**n["metadata"], "path": n["path"]} for n in notes]

    if not notes and not index_abs.is_file():
        return {
            "date": date,
            "path": index_rel,
            "notes": notes_payload,
            "created": False,
            "changed": False,
        }

    notes_block = _render_notes_block(notes)

    n = len(notes)
    fm = {"name": date, "description": "No notes today." if n == 0 else f"{n} note(s) today."}

    existing_text = ""
    if index_abs.is_file():
        try:
            existing_text = index_abs.read_text(encoding="utf-8")
            post = frontmatter.loads(existing_text)
            new_body = _rebuild_body(post.content, notes_block)
        except (UnicodeError, ValueError, TypeError, yaml.YAMLError, OSError) as exc:
            # Never replace a derived index we could not read. Avoid exposing
            # filesystem paths or other host details from OSError messages.
            reason = type(exc).__name__ if isinstance(exc, OSError) else str(exc)
            return {
                "date": date,
                "path": index_rel,
                "notes": notes_payload,
                "created": False,
                "changed": False,
                "error": f"daily index is unreadable: {reason}",
            }
        merged = dict(post.metadata or {})
        if not merged.get("name"):
            merged["name"] = fm["name"]
        merged["description"] = fm["description"]
        fm = merged
        was_created = False
    else:
        index_abs.parent.mkdir(parents=True, exist_ok=True)
        new_body = f"{_NOTES_OPEN}\n{notes_block}\n{_NOTES_CLOSE}\n"
        was_created = True
    out = frontmatter.Post(new_body, **fm)
    rendered = frontmatter.dumps(out)
    changed = not index_abs.is_file() or existing_text != rendered
    if changed:
        index_abs.write_text(rendered, encoding="utf-8")

    return {
        "date": date,
        "path": index_rel,
        "notes": notes_payload,
        "created": was_created,
        "changed": changed,
    }

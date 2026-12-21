"""One definition of overview location and immutable identity for readers and writers."""

from ...schema.context import Session
from ...schema.file_path import RemePath
from ...schema.file_system import FileSystemError
from ..connector.harness.sessions import intervals
from ..file_system.records import existing, save
from ..index.markdown import editable_frontmatter, render_markdown


def directories(values):
    from .project import absolute_path

    if not isinstance(values, list):
        raise ValueError("Expected working_directories")
    paths = {}
    for value in values:
        if value is not None:
            path = absolute_path(value)
            if path is None:
                raise ValueError("Invalid working directory")
            paths.setdefault(path, str(path))
    return list(paths.values())


def identity(config, path):
    if path.name != "OVERVIEW.md":
        return None
    parent = path.parent
    if parent == RemePath.from_relative(config.global_dir):
        return {"topic_name": "global"}
    if parent.parent == RemePath.from_relative(config.project_dir):
        return {"project_name": parent.name}
    if parent.parent.parent == RemePath.from_relative(config.auto_memory_dir):
        session = Session(parent.parent.name, parent.name)
        resource = RemePath.from_relative(config.resource_dir)
        return {
            "harness": session.harness,
            "session_id": session.session_id,
            "resource_path": str(session.path(resource)),
        }
    return None


def validate(fields, expected):
    if not expected or any(fields.get(key) != value for key, value in expected.items()):
        raise ValueError("Overview identity does not match its source")
    if not isinstance(fields.get("description", ""), str):
        raise ValueError("Invalid description")
    if "session_id" in expected:
        directories(fields.get("working_directories"))


def validate_update(config, path, fields, key, value, expected=None):
    """Protect managed overviews without reserving field names on ordinary notes."""
    expected = expected or identity(config, path)
    if not expected:
        # Topic overviews live outside the context index and can also be edited between runs.
        if path.name != "OVERVIEW.md" or path.parent.parent != RemePath.from_relative(config.global_dir):
            return
        if "topic_name" not in fields:
            return
        expected = {"topic_name": path.parent.name}
    if key in expected or key in {"working_directories", "source_ranges"}:
        raise ValueError(f"Protected overview field: {key}")
    validate({**fields, key: value}, expected)


async def prepare(files, path, expected, items):
    await files.mkdir(path.parent, parents=True)
    for attempt in range(3):
        try:
            blob = await existing(files, path)
            fields, body = editable_frontmatter(blob.data.decode()) if blob else ({"description": "", **expected}, "\n")
            if blob:
                validate(fields, expected)
            identity = expected
            if "session_id" in expected:
                workspaces = [item.get("working_directory") for item in items]
                merged = directories([*fields.get("working_directories", []), *workspaces])
                # Line numbers restart when a retired transcript is recreated.
                sources = dict(fields.get("source_ranges", {}))
                for item in items:
                    generation = item["generation"]
                    sources[generation] = intervals([*sources.get(generation, []), *item["ranges"]])
                identity = {**expected, "working_directories": merged, "source_ranges": sources}
            if blob and all(fields.get(key) == value for key, value in identity.items()):
                return identity
            fields.update(identity)
            await save(files, path, render_markdown(fields, body), blob)
            return identity
        except FileSystemError as exc:
            if attempt == 2 or exc.code not in {"file_conflict", "already_exists"}:
                raise

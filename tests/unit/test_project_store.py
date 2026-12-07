"""Project JSONL preserves source records through moves, failures and external edits."""

# pylint: disable=missing-function-docstring,protected-access,redefined-outer-name

import json

import pytest

from reme.schema import Todo
from reme.utils.files.project_store import ProjectStore, PROJECT_FILES, path_matches
from reme.utils.files import project_store
from reme.utils.documents.markdown_validation import MarkdownRun


def test_empty_initialization_preserves_user_memory_and_discovers_empty_projects(tmp_path):
    store = ProjectStore(tmp_path)
    assert not store.load().projects() and not store.root.exists()
    root = store.initialize("reme")
    assert {path.name for path in root.iterdir()} == set(PROJECT_FILES)
    assert all(path.read_text() == "" for path in root.iterdir())
    (root / "PROJECT.md").write_text("Project description")
    assert store.initialize("ReMe") == root
    assert (root / "PROJECT.md").read_text() == "Project description"


def test_close_and_move_preserves_identity_and_source_layout(tmp_path):
    from datetime import datetime, timezone

    task = Todo(project="reme", text="Verify release")
    ProjectStore(tmp_path).load().put(task)
    closed = task.model_copy(update={"status": "closed", "closed_at": datetime.now(timezone.utc)})
    ProjectStore(tmp_path).load().put(closed)
    assert (tmp_path / "project/reme/todo.jsonl").read_text() == ""
    assert json.loads((tmp_path / "project/reme/done.jsonl").read_text())["id"] == task.id
    moved = closed.model_copy(update={"project": "release", "status": "pending", "closed_at": None})
    ProjectStore(tmp_path).load().put(moved)
    assert (tmp_path / "project/reme/done.jsonl").read_text() == ""
    assert ProjectStore(tmp_path).load().get("todo", task.id).project == "release"


@pytest.mark.parametrize("failed_file", ["todo.jsonl", "done.jsonl"])
def test_interrupted_move_recovers_without_losing_or_duplicating_a_record(tmp_path, monkeypatch, failed_file):
    from datetime import datetime, timezone

    task = Todo(project="reme", text="Verify release")
    ProjectStore(tmp_path).load().put(task)
    store = ProjectStore(tmp_path).load()
    closed = task.model_copy(update={"status": "closed", "closed_at": datetime.now(timezone.utc)})
    write = store.files.write

    def fail(path, text, **kwargs):
        if path.name == failed_file:
            raise OSError("interrupted")
        return write(path, text, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(store.files, "write", fail)
        with pytest.raises(OSError, match="interrupted"):
            store.put(closed)
    assert store.journal.exists()
    restored = ProjectStore(tmp_path).load()
    assert restored.get("todo", task.id).status == "closed"
    assert (tmp_path / "project/reme/todo.jsonl").read_text() == ""
    assert len(restored.records["todo"]) == 1 and not store.journal.exists()


def test_external_edit_is_not_overwritten(tmp_path):
    task = Todo(project="reme", text="Original")
    ProjectStore(tmp_path).load().put(task)
    store = ProjectStore(tmp_path).load()
    target = tmp_path / "project/reme/todo.jsonl"
    changed = target.read_text().replace("Original", "User edit")
    target.write_text(changed)
    with pytest.raises(ValueError, match="changed outside"):
        store.put(task.model_copy(update={"text": "Model edit"}))
    assert target.read_text() == changed and not store.journal.exists()


@pytest.mark.parametrize("intent", [None, {}, []])
def test_invalid_publication_intent_is_not_silently_replaced(tmp_path, intent):
    task = Todo(project="reme", text="Original")
    store = ProjectStore(tmp_path).load()
    store.put(task)
    store.files.write_json(store.journal, intent)
    original = (store.root / "reme/todo.jsonl").read_text()
    with pytest.raises(ValueError, match="publication intent"):
        ProjectStore(tmp_path).load()
    assert store.files.read_json(store.journal, "missing") == intent
    assert (store.root / "reme/todo.jsonl").read_text() == original


def test_project_byte_limits_reject_oversized_sources_without_truncating_them(tmp_path, monkeypatch):
    root = ProjectStore(tmp_path).initialize("reme")
    path = root / "todo.jsonl"
    content = json.dumps(Todo(project="reme", text="x" * 300).model_dump(mode="json")) + "\n"
    path.write_text(content)
    monkeypatch.setattr(project_store, "MAX_FILE_READ_BYTES", 128)
    with pytest.raises(ValueError, match="byte limit"):
        ProjectStore(tmp_path).load()
    assert path.read_text() == content


@pytest.mark.parametrize("text", ['{"id":', "{}\n", '{"id":"a","project":"reme","text":"x","status":"closed"}\n'])
def test_corrupt_source_is_never_repaired_as_an_empty_collection(tmp_path, text):
    store = ProjectStore(tmp_path)
    root = store.initialize("reme")
    path = root / "todo.jsonl"
    path.write_text(text)
    with pytest.raises(ValueError):
        store.load()
    assert path.read_text() == text


def test_workspace_escape_and_symlink_do_not_touch_external_data(tmp_path, tmp_path_factory):
    store = ProjectStore(tmp_path)
    with pytest.raises(ValueError):
        store.initialize("../outside")
    outside = tmp_path_factory.mktemp("project-outside")
    store.root.mkdir()
    (store.root / "reme").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        store.initialize("reme")
    assert not list(outside.iterdir())


@pytest.mark.parametrize("filename", PROJECT_FILES)
@pytest.mark.parametrize("missing_before_run", [True, False])
def test_project_check_reports_missing_required_files_and_allows_agent_repair(tmp_path, filename, missing_before_run):
    store = ProjectStore(tmp_path)
    root = store.initialize("reme")
    if missing_before_run:
        (root / filename).unlink()
    run = MarkdownRun(store.files, root, profile="project")
    if not missing_before_run:
        (root / filename).unlink()
    report = run.check()
    assert not report["valid"]
    assert any(error["path"] == f"project/reme/{filename}" for error in report["errors"])
    (root / filename).write_text("")
    assert run.check()["valid"]


@pytest.mark.parametrize(
    "directory",
    ["/Users/yuli/workspace/ReMe2", "/home/WORKSPACE/reme", "C:\\Users\\me\\workspace\\ReMe3"],
)
def test_path_keywords_are_literal_case_insensitive_substrings(directory):
    assert path_matches(directory, ["workspace/ReMe"])
    assert path_matches(directory, [])
    assert not path_matches(directory, ["workspace/QwenPaw"])

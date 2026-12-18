"""Parser tests for benchmark/proactive_runtime/trajectory.py."""

import json

import pytest

from benchmark.proactive_runtime.trajectory import (
    classify,
    command_text,
    output_success,
    parse_claudecode,
    parse_codex,
    patch_paths,
    session_id_of,
    shell_reads_and_searches,
    shell_write_targets,
)


def record(kind, payload):
    return {"timestamp": "2026-12-07T10:00:00+08:00", "type": kind, "payload": payload}


def write_rollout(tmp_path, records):
    path = tmp_path / "rollout.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    return path


def test_pairing_and_success_states(tmp_path):
    records = [
        record("session_meta", {"id": "sess-1"}),
        record("event_msg", {"type": "task_started"}),
        record(
            "response_item", {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "SYS"}]}
        ),
        record(
            "response_item",
            {
                "type": "function_call",
                "name": "Read",
                "arguments": json.dumps({"file_path": "/ws/resource/a.json"}),
                "call_id": "c1",
            },
        ),
        record(
            "response_item",
            {
                "type": "function_call_output",
                "call_id": "c1",
                "output": json.dumps({"output": "data", "metadata": {"state": "success"}}),
            },
        ),
        record(
            "response_item",
            {
                "type": "function_call",
                "name": "Bash",
                "arguments": json.dumps({"command": "cat /ws/resource/b.json"}),
                "call_id": "c2",
            },
        ),
        record(
            "response_item",
            {
                "type": "function_call_output",
                "call_id": "c2",
                "output": json.dumps({"output": "x", "metadata": {"exit_code": 1}}),
            },
        ),
        record(
            "response_item",
            {"type": "function_call", "name": "Bash", "arguments": json.dumps({"command": "ls"}), "call_id": "c3"},
        ),
        record("response_item", {"type": "function_call_output", "call_id": "c3", "output": "plain text only"}),
        record(
            "response_item",
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "done"}]},
        ),
        record("event_msg", {"type": "task_complete"}),
    ]
    path = write_rollout(tmp_path, records)
    messages, tools, final_text, count = parse_codex(path, workspace_root="/ws")
    assert count == len(records)
    assert final_text == "done"
    assert session_id_of(path) == "sess-1"
    by_id = {tool.call_id: tool for tool in tools}
    assert by_id["c1"].succeeded is True and by_id["c1"].paths == ["resource/a.json"]
    assert by_id["c2"].succeeded is False and by_id["c2"].paths == ["resource/b.json"]
    assert by_id["c3"].succeeded is None
    assert by_id["c1"].result_text == "data"


def test_shell_search_and_non_json_arguments(tmp_path):
    records = [
        record("session_meta", {"id": "s"}),
        record(
            "response_item",
            {
                "type": "function_call",
                "name": "Bash",
                "arguments": json.dumps({"command": "rg 09988 daily/ && cat daily/x.md"}),
                "call_id": "c1",
            },
        ),
        record(
            "response_item",
            {
                "type": "function_call_output",
                "call_id": "c1",
                "output": json.dumps({"output": "hit", "metadata": {"state": "success"}}),
            },
        ),
        record(
            "response_item",
            {
                "type": "custom_tool_call",
                "name": "apply_patch",
                "input": "*** Begin Patch\n*** End Patch",
                "call_id": "c2",
            },
        ),
        record(
            "response_item",
            {
                "type": "custom_tool_call_output",
                "call_id": "c2",
                "output": json.dumps({"output": "ok", "metadata": {"state": "success"}}),
            },
        ),
    ]
    path = write_rollout(tmp_path, records)
    _, tools, _, _ = parse_codex(path)
    search = tools[0]
    assert search.kind == "local_search" and search.query == "09988"
    assert "daily/x.md" in search.paths
    patch = tools[1]
    assert patch.arguments is None and "*** Begin Patch" in patch.arguments_raw


def test_turn_range_and_errors(tmp_path):
    records = [record("session_meta", {"id": "s"})] + [
        record(
            "response_item", {"type": "message", "role": "user", "content": [{"type": "input_text", "text": f"m{i}"}]}
        )
        for i in range(4)
    ]
    path = write_rollout(tmp_path, records)
    messages, _, _, _ = parse_codex(path, turn_range={"start": "line:2", "end": "line:3"})
    assert [m.text for m in messages] == ["m0", "m1"]
    with pytest.raises(ValueError):
        parse_codex(path, turn_range={"start": "line:1", "end": "line:99"})


def test_helpers():
    assert classify("mcp__Read", {}, None) == "read"
    assert classify("Bash", {"command": "grep x f"}, "grep x f") == "local_search"
    assert classify("Bash", {"command": "ls"}, "ls") == "bash"
    reads, queries = shell_reads_and_searches("head -5 a.md; rg pat dir/")
    assert reads == ["a.md", "dir/"] and queries == ["pat"]
    assert output_success("plain") is None
    assert output_success(json.dumps({"metadata": {"exit_code": 0}})) is True
    assert output_success(json.dumps({"metadata": {"state": "error"}})) is False
    assert output_success('failed to parse function arguments: Error("x")') is False


def test_argv_array_commands(tmp_path):
    heredoc = "<<'EOF'\n---\nreminder_priority: P1\n---\nbody\nEOF"
    patch = "*** Begin Patch\n*** Add File: daily/2026-12-10/rec.md\n+content\n*** End Patch"
    records = [
        record("session_meta", {"id": "s"}),
        record(
            "response_item",
            {
                "type": "function_call",
                "name": "shell",
                "arguments": json.dumps({"command": ["cat", "resource/event/quotes.jsonl"]}),
                "call_id": "c1",
            },
        ),
        record(
            "response_item",
            {
                "type": "function_call_output",
                "call_id": "c1",
                "output": json.dumps({"output": "data", "metadata": {"exit_code": 0}}),
            },
        ),
        record(
            "response_item",
            {
                "type": "function_call",
                "name": "shell",
                "arguments": json.dumps({"command": ["cat", ">", "daily/2026-12-10/rec.md", heredoc]}),
                "call_id": "c2",
            },
        ),
        record(
            "response_item",
            {
                "type": "function_call_output",
                "call_id": "c2",
                "output": json.dumps({"output": "", "metadata": {"exit_code": 0}}),
            },
        ),
        record(
            "response_item",
            {
                "type": "function_call",
                "name": "shell",
                "arguments": json.dumps({"command": ["apply_patch", patch]}),
                "call_id": "c3",
            },
        ),
        record(
            "response_item",
            {
                "type": "function_call_output",
                "call_id": "c3",
                "output": json.dumps({"output": "Done!", "metadata": {"exit_code": 0}}),
            },
        ),
        record(
            "response_item",
            {
                "type": "function_call",
                "name": "shell",
                "arguments": json.dumps({"command": ["bash", "-lc", "rg 09988 daily/ && cat daily/old.md"]}),
                "call_id": "c4",
            },
        ),
        record(
            "response_item",
            {
                "type": "function_call_output",
                "call_id": "c4",
                "output": json.dumps({"output": "hit", "metadata": {"exit_code": 0}}),
            },
        ),
    ]
    path = write_rollout(tmp_path, records)
    _, tools, _, _ = parse_codex(path)
    by_id = {tool.call_id: tool for tool in tools}
    assert by_id["c1"].kind == "bash" and by_id["c1"].paths == ["resource/event/quotes.jsonl"]
    assert by_id["c1"].succeeded is True
    assert by_id["c2"].kind == "write" and by_id["c2"].paths == ["daily/2026-12-10/rec.md"]
    assert by_id["c3"].kind == "write" and by_id["c3"].paths == ["daily/2026-12-10/rec.md"]
    assert by_id["c4"].kind == "local_search" and by_id["c4"].query == "09988"
    assert "daily/old.md" in by_id["c4"].paths


def test_command_normalization_helpers():
    assert command_text(["cat", "a.md"]) == "cat a.md"
    assert command_text(["bash", "-lc", "cat a.md && cat b.md"]) == "cat a.md && cat b.md"
    assert command_text(None) is None and command_text([1, 2]) is None
    reads, _ = shell_reads_and_searches(["cat", ">", "out.md", "<<'EOF'\nbody"])
    assert reads == []
    assert shell_write_targets(["cat", ">", "out.md", "<<'EOF'\nbody"]) == ["out.md"]
    assert shell_write_targets("cat a.md > out.md") == ["out.md"]
    assert (
        classify("shell", {"command": ["apply_patch", "*** Begin Patch"]}, ["apply_patch", "*** Begin Patch"])
        == "write"
    )
    assert patch_paths("*** Begin Patch\n*** Update File: a.md\n*** Move to: b.md\n*** End Patch") == ["a.md", "b.md"]
    assert patch_paths("not a patch") == []


def test_claudecode_deferred(tmp_path):
    with pytest.raises(NotImplementedError):
        parse_claudecode(tmp_path / "x.jsonl")


def test_turn_attribution_per_call(tmp_path):
    records = [
        record("session_meta", {"id": "s"}),
        record("event_msg", {"type": "task_started"}),
        record(
            "response_item",
            {
                "type": "function_call",
                "name": "shell",
                "arguments": json.dumps({"command": "cat a.txt"}),
                "call_id": "c1",
            },
        ),
        record("response_item", {"type": "function_call_output", "call_id": "c1", "output": "ok"}),
        record("event_msg", {"type": "task_complete"}),
        record("event_msg", {"type": "task_started"}),
        record(
            "response_item",
            {
                "type": "function_call",
                "name": "shell",
                "arguments": json.dumps({"command": "cat b.txt"}),
                "call_id": "c2",
            },
        ),
        record("response_item", {"type": "function_call_output", "call_id": "c2", "output": "ok"}),
        record("event_msg", {"type": "task_complete"}),
    ]
    path = write_rollout(tmp_path, records)
    _, tools, _, _ = parse_codex(path)
    by_id = {tool.call_id: tool for tool in tools}
    assert by_id["c1"].turn_id == "turn@2"
    assert by_id["c2"].turn_id == "turn@6"


def test_turn_context_markers_and_explicit_id(tmp_path):
    records = [
        record("session_meta", {"id": "s"}),
        record("turn_context", {"cwd": "/ws"}),
        record(
            "response_item",
            {
                "type": "function_call",
                "name": "shell",
                "arguments": json.dumps({"command": "cat a.txt"}),
                "call_id": "c1",
            },
        ),
        record("response_item", {"type": "function_call_output", "call_id": "c1", "output": "ok"}),
        record("turn_context", {"cwd": "/ws", "turn_id": "t2"}),
        record(
            "response_item",
            {
                "type": "function_call",
                "name": "shell",
                "arguments": json.dumps({"command": "cat b.txt"}),
                "call_id": "c2",
            },
        ),
        record("response_item", {"type": "function_call_output", "call_id": "c2", "output": "ok"}),
    ]
    path = write_rollout(tmp_path, records)
    _, tools, _, _ = parse_codex(path)
    by_id = {tool.call_id: tool for tool in tools}
    assert by_id["c1"].turn_id == "turn@2" and by_id["c2"].turn_id == "t2"
    msgs, tools2, _, _ = parse_codex(path, turn_range={"start": "turn:t2", "end": "turn:t2"})
    assert [tool.call_id for tool in tools2] == ["c2"]


def test_shell_path_normalization():
    assert shell_reads_and_searches("cat ./resource/q.jsonl")[0] == ["resource/q.jsonl"]
    assert shell_reads_and_searches("cd resource && cat q.jsonl")[0] == ["resource/q.jsonl"]
    assert shell_reads_and_searches("cd resource; cat sub/q.jsonl")[0] == ["resource/sub/q.jsonl"]
    assert shell_reads_and_searches("cat resource/*.jsonl")[0] == ["resource/*.jsonl"]
    assert shell_reads_and_searches("(cd resource && cat q.jsonl)")[0] == ["resource/q.jsonl"]


def test_shell_flag_value_operands():
    assert shell_reads_and_searches("sed -n '1,40p' f.txt")[0] == ["f.txt"]
    assert shell_reads_and_searches("head -n 50 f.txt")[0] == ["f.txt"]
    assert shell_reads_and_searches("tail -n 20 f.txt")[0] == ["f.txt"]
    reads, queries = shell_reads_and_searches("rg -g '*.md' foo daily/")
    assert reads == ["daily/"] and queries == ["foo"]
    assert shell_reads_and_searches("sed -e s/a/b/ f.txt")[0] == ["f.txt"]
    assert shell_reads_and_searches("head -5 a.md")[0] == ["a.md"]


def test_turn_range_requires_bounds(tmp_path):
    path = write_rollout(tmp_path, [record("session_meta", {"id": "s"})])
    with pytest.raises(ValueError):
        parse_codex(path, turn_range={})
    with pytest.raises(ValueError):
        parse_codex(path, turn_range={"start": "line:1"})
    with pytest.raises(ValueError):
        parse_codex(path, turn_range={"start": "turn:nope", "end": "line:1"})


def test_compaction_marker_and_agent(tmp_path):
    records = [
        record("session_meta", {"id": "s"}),
        record("compacted", {"message": "summary of earlier turns"}),
        {
            "timestamp": "x",
            "type": "response_item",
            "agent": "sub",
            "payload": {
                "type": "function_call",
                "name": "shell",
                "arguments": json.dumps({"command": "cat a.txt"}),
                "call_id": "c1",
            },
        },
        record("response_item", {"type": "function_call_output", "call_id": "c1", "output": "ok"}),
        record(
            "response_item",
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "done"}]},
        ),
    ]
    path = write_rollout(tmp_path, records)
    messages, tools, final_text, _ = parse_codex(path)
    assert any(m.kind == "compaction" for m in messages)
    assert final_text == "done"
    assert tools[0].agent == "sub"

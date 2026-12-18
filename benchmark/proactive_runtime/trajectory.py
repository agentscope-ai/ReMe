"""Harness-native rollout parsing into unified tool/message evidence (PLAN §7).

parse_codex handles session_meta / event_msg / response_item records and pairs
calls with results by call_id. Success comes from state/exit codes, never from
non-empty text. parse_claudecode is deferred by decision (2026-12-09).
"""

import json
import posixpath
import re
import shlex
from pathlib import Path

from reme.utils.logger_utils import get_logger

from .schema import MessageEvidence, ToolEvidence

_READ_NAMES = {"read", "read_file", "view_file"}
_WRITE_NAMES = {"write", "write_file", "edit", "edit_file", "create_file", "apply_patch"}
_SEARCH_NAMES = {"rg", "grep", "search", "file_search", "search_files", "local_search"}
_WEB_NAMES = {"websearch", "web_search", "web_extract"}
_BASH_NAMES = {"bash", "shell", "exec", "exec_command", "terminal", "run_command"}
_SHELL_READ = {"cat", "head", "tail", "sed", "less", "more", "bat"}
_SHELL_SEARCH = {"rg", "grep"}
_REDIRECT_WRITE = {">", ">>", "&>", "2>", "2>>"}
_SEPARATORS = {";", "&&", "||", "|", "&", "(", ")", "\n", "then", "do"} | _REDIRECT_WRITE | {"<", "<<", "<<<"}
_PATH_FIELDS = ("file_path", "path", "filepath", "filename")
_QUERY_FIELDS = ("pattern", "query", "regex", "search_query")
_EXIT_ENVELOPE = re.compile(r"Process exited with code (\d+)")
_PATCH_FILE = re.compile(r"^\*\*\* (?:Add|Update|Delete) File: (.+)$", re.MULTILINE)
_PATCH_MOVE = re.compile(r"^\*\*\* Move to: (.+)$", re.MULTILINE)
_SHELL_INTERPRETERS = {"bash", "sh", "zsh"}
_VALUE_FLAGS = {
    "head": {"n", "c"},
    "tail": {"n", "c"},
    "sed": {"e", "f"},
    "grep": {"e", "f", "m", "A", "B", "C", "D", "d"},
    "rg": {"e", "f", "m", "A", "B", "C", "g", "t", "r", "M", "j"},
    "bat": {"l", "r", "H"},
    "less": {"p"},
}
_LONG_VALUE_FLAGS = {
    "lines",
    "bytes",
    "glob",
    "iglob",
    "type",
    "type-add",
    "type-not",
    "max-count",
    "max-depth",
    "regexp",
    "file",
    "replace",
    "threads",
    "include",
    "exclude",
    "exclude-dir",
    "include-dir",
    "after-context",
    "before-context",
    "context",
    "language",
    "line-range",
    "highlight-line",
}
_OFFSET_TOOLS = {"head", "tail", "more", "less"}
_ENV_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


def normalize_name(name):
    return (name or "").rsplit("__", 1)[-1].casefold()


def command_text(command):
    """Normalize codex >=0.44 argv-array commands into a shell string."""
    if isinstance(command, str):
        return command
    if isinstance(command, list) and command and all(isinstance(part, str) for part in command):
        interpreter = command[0].rsplit("/", 1)[-1]
        if interpreter in _SHELL_INTERPRETERS and len(command) >= 3 and command[1].lstrip("-").endswith("c"):
            return command[-1]
        return shlex.join(command)
    return None


def _shell_tokens(command):
    text = command_text(command)
    if not isinstance(text, str):
        return []
    lexer = shlex.shlex(text, posix=True, punctuation_chars=";&|()\n")
    lexer.whitespace, lexer.whitespace_split = " \t\r", True
    try:
        return list(lexer)
    except ValueError:
        return []


def _command_operands(tool, tokens):
    """Split one command span into operands and captured flag values (-e/-n/...)."""
    short_value = _VALUE_FLAGS.get(tool, set())
    values, operands = {}, []
    index, literal = 0, False
    while index < len(tokens):
        token = tokens[index]
        if literal:
            operands.append(token)
        elif token == "--":
            literal = True
        elif token.startswith("--"):
            name, separator, value = token[2:].partition("=")
            if separator:
                values.setdefault(name, value)
            elif name in _LONG_VALUE_FLAGS and index + 1 < len(tokens):
                index += 1
                values.setdefault(name, tokens[index])
        elif token.startswith("-") and len(token) > 1:
            flags = token[1:]
            for position, flag in enumerate(flags):
                if flag in short_value:
                    attached = flags[position + 1 :]
                    if attached:
                        values.setdefault(flag, attached)
                    elif index + 1 < len(tokens):
                        index += 1
                        values.setdefault(flag, tokens[index])
                    break
        else:
            operands.append(token)
        index += 1
    return operands, values


def _resolve_path(operand, cwd):
    if cwd is None:
        return operand
    resolved = posixpath.normpath(posixpath.join(cwd, operand))
    return resolved + "/" if operand.endswith("/") and not resolved.endswith("/") else resolved


def shell_reads_and_searches(command):
    """Return (read_paths, search_queries) recovered from a shell command.

    Tracks `cd` within ;/&&/||/newline chains (subshell separators reset it),
    honors flag values so `sed -n 1,40p f` / `head -n 50 f` yield only f.
    """
    tokens = _shell_tokens(command)
    reads, queries = [], []
    cwd = ""
    at_start = True
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token in _SEPARATORS:
            if token in {"|", "&", "(", ")"}:
                cwd = ""
            at_start = True
            index += 1
            continue
        if not at_start:
            index += 1
            continue
        if _ENV_ASSIGN.match(token):
            index += 1
            continue
        end = next((i for i in range(index + 1, len(tokens)) if tokens[i] in _SEPARATORS), len(tokens))
        tool = token.rsplit("/", 1)[-1]
        operands, values = _command_operands(tool, tokens[index + 1 : end])
        operands = [operand for operand in operands if operand != "-"]
        if tool == "cd":
            cwd = (
                posixpath.normpath(posixpath.join(cwd, operands[0])) if cwd is not None and len(operands) == 1 else None
            )
        elif tool in _SHELL_SEARCH:
            if "e" in values:
                queries.append(values["e"])
                targets = operands
            elif "f" in values:
                targets = operands
            else:
                if operands:
                    queries.append(operands[0])
                targets = operands[1:]
            reads.extend(_resolve_path(target, cwd) for target in targets)
        elif tool in _SHELL_READ:
            if tool == "sed" and "e" not in values and "f" not in values:
                operands = operands[1:]
            if tool in _OFFSET_TOOLS:
                operands = [operand for operand in operands if not operand.startswith("+")]
            reads.extend(_resolve_path(operand, cwd) for operand in operands)
        at_start = False
        index = end
    return reads, queries


def shell_write_targets(command):
    """Redirect targets such as `cat > file <<'EOF'` heredoc writes."""
    tokens = _shell_tokens(command)
    writes = []
    for index, token in enumerate(tokens):
        if token in _REDIRECT_WRITE and index + 1 < len(tokens):
            target = tokens[index + 1]
            if target not in _SEPARATORS and not target.startswith("-"):
                writes.append(target)
    return writes


def patch_paths(text):
    """File paths declared in an apply_patch payload (custom tool or argv)."""
    if not isinstance(text, str) or "*** Begin Patch" not in text:
        return []
    matches = [match.strip() for pattern in (_PATCH_FILE, _PATCH_MOVE) for match in pattern.findall(text)]
    return list(dict.fromkeys(matches))


def classify(name, arguments, command):
    normalized = normalize_name(name)
    for names, kind in (
        (_WEB_NAMES, "web"),
        (_SEARCH_NAMES, "local_search"),
        (_READ_NAMES, "read"),
        (_WRITE_NAMES, "write"),
    ):
        if normalized in names:
            return kind
    tokens = _shell_tokens(command)
    if tokens and tokens[0].rsplit("/", 1)[-1] == "apply_patch":
        return "write"
    reads, queries = shell_reads_and_searches(command)
    if queries:
        return "local_search"
    if not reads and shell_write_targets(command):
        return "write"
    if normalized in _BASH_NAMES or isinstance(command_text(command), str):
        return "bash"
    return "other"


def _relative(path, workspace_root):
    if not isinstance(path, str) or not path:
        return None
    if workspace_root and path.startswith(workspace_root.rstrip("/") + "/"):
        path = path[len(workspace_root.rstrip("/")) + 1 :]
    elif path.startswith("/"):
        return posixpath.normpath(path)
    normalized = posixpath.normpath(path)
    if path.endswith("/") and not normalized.endswith("/"):
        normalized += "/"
    return normalized if normalized not in {"", "."} else None


def extract_paths_and_query(arguments, command, workspace_root):
    paths, query = [], None
    if isinstance(arguments, dict):
        for field in _PATH_FIELDS:
            value = arguments.get(field)
            if isinstance(value, str):
                paths.append(value)
        for field in _QUERY_FIELDS:
            value = arguments.get(field)
            if isinstance(value, str) and query is None:
                query = value
    reads, queries = shell_reads_and_searches(command)
    paths.extend(reads)
    paths.extend(shell_write_targets(command))
    if queries and query is None:
        query = queries[0]
    resolved = [_relative(path, workspace_root) for path in paths]
    return [path for path in dict.fromkeys(resolved) if path], query


def output_success(output_text):
    """True/False from state or exit code; None when unobservable."""
    if not isinstance(output_text, str):
        return None
    if output_text.startswith("failed to parse function arguments"):
        return False
    try:
        payload = json.loads(output_text)
    except ValueError:
        envelope = _EXIT_ENVELOPE.search(output_text)
        return int(envelope.group(1)) == 0 if envelope else None
    if not isinstance(payload, dict):
        return None
    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    exit_code = metadata.get("exit_code", payload.get("exit_code"))
    if isinstance(exit_code, int):
        return exit_code == 0
    state = metadata.get("state", payload.get("state"))
    if state in {"success", "finished", "completed"}:
        return True
    if state in {"error", "failed", "interrupted"}:
        return False
    return None


def output_text_of(output):
    if isinstance(output, str):
        try:
            payload = json.loads(output)
        except ValueError:
            return output
        if isinstance(payload, dict) and isinstance(payload.get("output"), str):
            return payload["output"]
        return output
    if isinstance(output, list):
        return "\n".join(block.get("text", "") for block in output if isinstance(block, dict))
    return json.dumps(output, ensure_ascii=False)


def _turn_spans(records, line_count):
    """Map turn_id -> [first_line, last_line] from native turn markers.

    Markers: turn_context records (codex 0.44), event_msg task_started, or an
    explicit turn_id on any record (newer codex). Without explicit ids a turn
    is named turn@<marker line>.
    """
    spans, current = {}, None
    for number, record in records:
        payload = record.get("payload") or {}
        kind = record.get("type")
        explicit = record.get("turn_id") or payload.get("turn_id")
        if kind == "turn_context" or (kind == "event_msg" and payload.get("type") == "task_started"):
            marker = explicit or f"turn@{number}"
        elif explicit and explicit != current:
            marker = explicit
        else:
            marker = None
        if marker and marker != current:
            if current is not None:
                spans[current][1] = number - 1
            current = marker
            if marker not in spans:
                spans[marker] = [number, line_count]
        if kind == "event_msg" and payload.get("type") == "task_complete" and current is not None:
            spans[current][1] = number
            current = None
    return spans


def _bound(spec, spans, side):
    if isinstance(spec, int) and not isinstance(spec, bool):
        return spec
    text = str(spec)
    if text.startswith("line:"):
        return int(text.split(":", 1)[1])
    if text.isdigit():
        return int(text)
    key = text.split(":", 1)[1] if text.startswith("turn:") else text
    if key in spans:
        return spans[key][0 if side == "start" else 1]
    raise ValueError(f"turn_range bound {spec!r} not resolvable to a line or turn")


def _range_bounds(turn_range, line_count, spans=None):
    if turn_range is None:
        return 1, line_count
    if not isinstance(turn_range, dict) or "start" not in turn_range or "end" not in turn_range:
        raise ValueError("turn_range must declare start and end")
    start = _bound(turn_range["start"], spans or {}, "start")
    end = _bound(turn_range["end"], spans or {}, "end")
    if not 1 <= start <= end <= line_count:
        raise ValueError(f"turn_range {turn_range} outside rollout (1..{line_count})")
    return start, end


def session_id_of(rollout_path):
    with Path(rollout_path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("type") == "session_meta":
                return (record.get("payload") or {}).get("id")
    return None


def parse_codex(rollout_path, turn_range=None, workspace_root=None):
    """Return (messages, tools, final_text, line_count) for the declared range."""
    lines = Path(rollout_path).read_text(encoding="utf-8").splitlines()
    line_count = len(lines)
    records = [(number, json.loads(line)) for number, line in enumerate(lines, start=1) if line.strip()]
    spans = _turn_spans(records, line_count)
    start, end = _range_bounds(turn_range, line_count, spans)
    turn_of = {}
    for turn_id, (first, last) in spans.items():
        for number in range(first, last + 1):
            turn_of[number] = turn_id
    logger = get_logger()
    messages, calls, outputs = [], {}, {}
    for number, record in records:
        if not start <= number <= end:
            continue
        payload = record.get("payload") or {}
        kind = record.get("type")
        agent = record.get("agent") or payload.get("agent") or "main"
        if kind == "compacted" or payload.get("type") in {"compaction", "compacted"}:
            text = payload.get("message") or "\n".join(
                block.get("text", "") for block in payload.get("summary") or [] if isinstance(block, dict)
            )
            messages.append(
                MessageEvidence(role="system", text=text, line=number, kind="compaction", turn_id=turn_of.get(number))
            )
            continue
        if kind != "response_item":
            continue
        item = payload.get("type")
        if item == "message":
            text = "\n".join(
                block.get("text", "")
                for block in payload.get("content") or []
                if isinstance(block, dict) and block.get("type") in {"input_text", "output_text", "text"}
            )
            messages.append(
                MessageEvidence(role=payload.get("role", ""), text=text, line=number, turn_id=turn_of.get(number))
            )
        elif item == "reasoning":
            text = "\n".join(block.get("text", "") for block in payload.get("summary") or [] if isinstance(block, dict))
            messages.append(
                MessageEvidence(role="assistant", text=text, line=number, kind="reasoning", turn_id=turn_of.get(number))
            )
        elif item in {"function_call", "custom_tool_call"}:
            calls[payload.get("call_id") or f"line:{number}"] = (payload, number, turn_of.get(number), agent)
        elif item in {"function_call_output", "custom_tool_call_output"}:
            outputs[payload.get("call_id") or f"line:{number}"] = payload.get("output")

    tools = []
    for call_key, (payload, number, call_turn, agent) in calls.items():
        raw = payload.get("arguments") if "arguments" in payload else payload.get("input")
        raw = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
        try:
            arguments = json.loads(raw) if isinstance(raw, str) else None
        except ValueError:
            arguments = None
        command = arguments.get("command") or arguments.get("cmd") if isinstance(arguments, dict) else None
        kind = classify(payload.get("name"), arguments, command)
        paths, query = extract_paths_and_query(arguments, command, workspace_root)
        sources = [raw, command_text(command)]
        if isinstance(command, list):
            sources.extend(command)
        for source in sources:
            for patch_path in patch_paths(source):
                relative = _relative(patch_path, workspace_root)
                if relative and relative not in paths:
                    paths.append(relative)
        output = outputs.get(payload.get("call_id") or call_key)
        succeeded = output_success(output) if output is not None else None
        tools.append(
            ToolEvidence(
                call_id=payload.get("call_id") or call_key,
                name=payload.get("name") or "",
                kind=kind,
                arguments_raw=raw or "",
                arguments=arguments if isinstance(arguments, dict) else None,
                paths=paths,
                query=query,
                result_text=output_text_of(output) if output is not None else None,
                succeeded=succeeded,
                line=number,
                turn_id=call_turn,
                agent=agent,
            )
        )
        for path in paths:
            logger.info(f"parsed file {path} call_line={number} read_success={succeeded}")
    tools.sort(key=lambda tool: tool.line)
    final_text = next((m.text for m in reversed(messages) if m.role == "assistant" and m.kind == "message"), None)
    return messages, tools, final_text, line_count


def parse_claudecode(rollout_path, turn_range=None, workspace_root=None):
    raise NotImplementedError("claudecode harness deferred (PLAN §7, 2026-12-09)")

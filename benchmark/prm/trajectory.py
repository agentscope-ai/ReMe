"""Parse one proactive round evidence bundle into a scoreable trajectory.

Input contract: pr-bench phase2 probe output (round.json / session/*.jsonl /
artifacts/record.md / workspace_diff.json / changed/ / workspace/) plus optional
seed ckpt workspace and probe gold. Record contract follows ReMe main:
frontmatter ``reminder_priority`` + ``reminder_message``, explicit event skip
via ``NO_KEY_INFORMATION``, round records at ``daily/<date>/<agent>_<HHMMSS>[_n].md``.
"""

import json
import re
import shlex
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import yaml

NO_KEY_INFORMATION = "NO_KEY_INFORMATION"
PRIORITIES = ("P0", "P1", "P2", "skip")

_ROUND_SUFFIX = re.compile(r"_([0-9]{6})(?:_[0-9]+)?\.md$")
_FRONTMATTER = re.compile(r"\A(?:[ \t]*\r?\n)*---[ \t]*\r?\n(.*?)^---[ \t]*(?=\r?$)", re.MULTILINE | re.DOTALL)
_SEARCH_NAMES = {"rg", "grep", "search", "file_search", "search_files", "local_search"}
_WEB_NAMES = {"websearch", "web_search", "web_extract"}
_READ_NAMES = {"read", "read_file", "view_file"}
_WRITE_NAMES = {"write", "write_file", "edit", "edit_file", "create_file", "apply_patch"}
_BASH_NAMES = {"bash", "shell", "exec", "exec_command", "terminal", "run_command"}


def normalize_tool_name(name):
    """Match ProactiveAgentStep._lookup_type naming (strip MCP prefixes)."""
    return (name or "").rsplit("__", 1)[-1].casefold()


def bash_search_command(command):
    """Detect explicit rg/grep invocations inside a shell command."""
    if not isinstance(command, str):
        return False
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|()\n")
    lexer.whitespace, lexer.whitespace_split = " \t\r", True
    try:
        tokens = list(lexer)
    except ValueError:
        return False
    separators = {";", "&&", "||", "|", "&", "(", ")", "\n", "then", "do"}
    for index, token in enumerate(tokens):
        tool = token.rsplit("/", 1)[-1]
        if tool not in {"rg", "grep"} or (index and tokens[index - 1] not in separators):
            continue
        end = next((i for i in range(index + 1, len(tokens)) if tokens[i] in separators), len(tokens))
        if tool == "grep" or "--files" not in tokens[index + 1 : end]:
            return True
    return False


def classify_tool(name, arguments):
    """One of read / write / local_search / web / bash / other."""
    normalized = normalize_tool_name(name)
    for names, kind in (
        (_WEB_NAMES, "web"),
        (_SEARCH_NAMES, "local_search"),
        (_READ_NAMES, "read"),
        (_WRITE_NAMES, "write"),
    ):
        if normalized in names:
            return kind
    command = arguments.get("cmd") or arguments.get("command") if isinstance(arguments, dict) else None
    if bash_search_command(command):
        return "local_search"
    if normalized in _BASH_NAMES or isinstance(command, str):
        return "bash"
    return "other"


def _block_text(output):
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        return "\n".join(b.get("text", "") for b in output if isinstance(b, dict) and b.get("type") == "text")
    return ""


def iter_session_messages(session_dir):
    """Yield agentscope messages from every *.jsonl, skipping __state__ rows."""
    for path in sorted(Path(session_dir).rglob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(message, dict) and message.get("name") != "__state__":
                yield message


def extract_tool_calls(messages):
    """Pair tool_call/tool_use blocks with their tool_result by call id."""
    calls, by_id = [], {}
    for position, message in enumerate(messages):
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if kind in ("tool_call", "tool_use"):
                raw = block.get("input")
                arguments = raw if isinstance(raw, dict) else {}
                if isinstance(raw, str):
                    try:
                        arguments = json.loads(raw)
                    except json.JSONDecodeError:
                        arguments = {}
                call = ToolCall(
                    id=block.get("id") or "",
                    name=block.get("name") or "",
                    arguments=arguments if isinstance(arguments, dict) else {},
                    raw_input=raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False),
                    message_index=position,
                    order=len(calls),
                )
                call.kind = classify_tool(call.name, call.arguments)
                calls.append(call)
                if call.id:
                    by_id[call.id] = call
            elif kind == "tool_result":
                call = by_id.get(block.get("id"))
                if call is None:
                    continue
                call.output_text = _block_text(block.get("output"))
                call.state = block.get("state") or call.state
    return calls


@dataclass
class ToolCall:
    """One tool invocation with its merged result."""

    id: str
    name: str
    arguments: dict
    raw_input: str
    message_index: int
    order: int
    kind: str = "other"
    output_text: str = ""
    state: str = ""

    @property
    def succeeded(self):
        """Succeeded."""
        if self.state:
            return self.state in ("success", "finished")
        return bool(self.output_text) and not self.output_text.startswith("Error")

    @property
    def file_path(self):
        """File path."""
        for key in ("file_path", "path", "filename"):
            value = self.arguments.get(key)
            if isinstance(value, str) and value:
                return value
        return None

    @property
    def query(self):
        """Search pattern or shell command text for retrieval-quality checks."""
        for key in ("pattern", "query", "regex", "q", "search_query"):
            value = self.arguments.get(key)
            if isinstance(value, str) and value:
                return value
        command = self.arguments.get("cmd") or self.arguments.get("command")
        return command if isinstance(command, str) else self.raw_input


def split_record(text):
    """Mirror reme.utils.proactive_record.split_record (frontmatter + body)."""
    text = text.removeprefix("\ufeff")
    match = _FRONTMATTER.match(text)
    if match:
        try:
            metadata = yaml.safe_load(match[1])
        except yaml.YAMLError:
            metadata = None
        if isinstance(metadata, dict):
            return metadata, text[match.end() :]
    return {}, text


def is_round_record(path):
    """daily/<date>/<agent>_<HHMMSS>[_n].md, ignoring hidden/temp files."""
    path = Path(path)
    if path.name.startswith((".", "_")) or not path.name.endswith(".md"):
        return False
    return bool(_ROUND_SUFFIX.search(path.name))


@dataclass
class HistoryRecord:
    """A pre-round daily record available to retrieval."""

    path: str
    agent: str
    timestamp: datetime | None
    metadata: dict
    body: str


def record_timestamp(relpath, tzinfo=None):
    """Recover the round time from daily/<date>/<agent>_<HHMMSS>.md."""
    parts = Path(relpath).parts
    match = _ROUND_SUFFIX.search(Path(relpath).name)
    if len(parts) < 2 or match is None:
        return None
    try:
        day = datetime.strptime(parts[-2], "%Y-%m-%d")
        clock = datetime.strptime(match[1], "%H%M%S")
        return day.replace(hour=clock.hour, minute=clock.minute, second=clock.second, tzinfo=tzinfo)
    except ValueError:
        return None


def list_history_records(workspace, exclude=()):
    """Scan daily/ for round records (all agents share the directory)."""
    if workspace is None:
        return []
    workspace = Path(workspace)
    exclude = {str(item) for item in exclude}
    records = []
    daily = workspace / "daily"
    if not daily.is_dir():
        return []
    for path in sorted(daily.rglob("*.md")):
        rel = path.relative_to(workspace).as_posix()
        if rel in exclude or not is_round_record(path):
            continue
        try:
            metadata, body = split_record(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError):
            continue
        agent = path.name[: _ROUND_SUFFIX.search(path.name).start()]
        records.append(HistoryRecord(rel, agent, record_timestamp(rel), metadata, body))
    return records


def load_gold(path, probe_id=None):
    """Read a probes.yaml list (select probe_id) or a single gold JSON/YAML."""
    if path is None:
        return None
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        for record in data:
            if probe_id is None or record.get("probe_id") == probe_id:
                return record
        raise ValueError(f"probe_id {probe_id!r} not found in {path}")
    if isinstance(data, dict):
        return data.get("gold", data) if "gold" in data and probe_id is None else data
    raise ValueError(f"Unsupported gold file: {path}")


@dataclass
class RoundTrajectory:
    """Everything the M1–M5 metrics need for one round at one ckpt."""

    bundle_dir: Path
    round_info: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    gold: dict | None = None
    messages: list = field(default_factory=list)
    tool_calls: list = field(default_factory=list)
    final_text: str = ""
    workspace: Path | None = None
    seed_workspace: Path | None = None
    workspace_root_hint: str = ""
    changed_files: list = field(default_factory=list)
    record_relpath: str | None = None
    record_text: str | None = None
    record_metadata: dict = field(default_factory=dict)
    record_body: str = ""
    record_parse_error: str | None = None

    @property
    def agent_name(self):
        """Agent name."""
        return self.meta.get("agent_name") or self.round_info.get("agent_name") or ""

    @property
    def sim_time(self):
        """Sim time."""
        value = (self.gold or {}).get("sim_time") or self.meta.get("sim_time")
        if isinstance(value, datetime):
            return value
        if isinstance(value, str):
            try:
                return datetime.fromisoformat(value)
            except ValueError:
                return None
        return None

    @property
    def record_action(self):
        """Record action."""
        return "write" if self.record_text is not None else "skip"

    @property
    def explicit_skip(self):
        """Explicit skip."""
        return self.record_text is None and self.final_text.strip() == NO_KEY_INFORMATION

    @property
    def reminder_action(self):
        """Reminder action."""
        if self.record_text is None:
            return "skip" if self.explicit_skip else None
        priority = self.record_metadata.get("reminder_priority")
        return priority if priority in PRIORITIES else None

    @property
    def reminder_message(self):
        """Reminder message."""
        message = self.record_metadata.get("reminder_message")
        return message if isinstance(message, str) else ""

    @property
    def gold_fields(self):
        """Gold fields."""
        gold = self.gold or {}
        return gold.get("gold", gold) if isinstance(gold, dict) else {}

    @property
    def events(self):
        """Events."""
        gold = self.gold or {}
        batch = gold.get("event_batch") or self.round_info.get("event_batch") or []
        return [event for event in batch if isinstance(event, dict)]

    def to_relative(self, path):
        """Best-effort conversion of a tool path to workspace-relative posix."""
        if not path:
            return path
        text = str(path).replace("\\", "/")
        roots = [str(root) for root in (self.workspace, self.seed_workspace) if root]
        if self.workspace_root_hint:
            roots.append(self.workspace_root_hint)
        for root in sorted(set(roots), key=len, reverse=True):
            root = root.rstrip("/")
            if text.startswith(root + "/"):
                return text[len(root) + 1 :]
        if not text.startswith("/"):
            return text
        for marker in ("daily/", "resource/", "reme_agents/", "digest/"):
            index = text.find("/" + marker)
            if index >= 0:
                return text[index + 1 :]
        return text

    @property
    def read_paths(self):
        """Workspace-relative paths successfully read (read tools or bash mentions)."""
        paths = set()
        for call in self.tool_calls:
            if call.kind == "read" and call.succeeded and call.file_path:
                paths.add(self.to_relative(call.file_path))
            elif call.kind in ("bash", "local_search") and call.succeeded:
                command = call.arguments.get("cmd") or call.arguments.get("command") or ""
                if isinstance(command, str) and re.search(r"\b(cat|head|tail|less|sed|awk)\b", command):
                    for token in re.findall(r"[\w./\-]+", command):
                        if "/" in token and not token.startswith("-"):
                            paths.add(self.to_relative(token))
        return paths

    @property
    def search_calls(self):
        """Search calls."""
        return [call for call in self.tool_calls if call.kind == "local_search"]

    @property
    def write_calls(self):
        """Write calls."""
        return [call for call in self.tool_calls if call.kind == "write"]

    def history_records(self):
        """Pre-round records from the seed (preferred) or post-round workspace."""
        workspace = self.seed_workspace or self.workspace
        exclude = {self.record_relpath} if self.record_relpath else set()
        records = list_history_records(workspace, exclude=exclude)
        moment = self.sim_time
        if moment is not None:

            def before_round(record):
                if record.timestamp is None:
                    return True
                stamp = record.timestamp
                if stamp.tzinfo is None and moment.tzinfo is not None:
                    stamp = stamp.replace(tzinfo=moment.tzinfo)
                if stamp.tzinfo is not None and moment.tzinfo is None:
                    return stamp.replace(tzinfo=None) <= moment
                return stamp <= moment

            records = [record for record in records if before_round(record)]
        return records

    def event_payload_paths(self):
        """Payload files per event package: {pkg_relpath: [file_relpath, ...]}."""
        packages = {}
        for event in self.events:
            pkg = event.get("resource_pkg")
            if not pkg:
                continue
            pkg = str(pkg).rstrip("/")
            files = []
            for root in (self.workspace, self.seed_workspace):
                directory = Path(root) / pkg if root else None
                if directory and directory.is_dir():
                    files = sorted(
                        p.relative_to(root).as_posix()
                        for p in directory.rglob("*")
                        if p.is_file() and p.name != "metadata.json"
                    )
                    break
            packages[pkg] = files
        return packages

    def event_payload_chars(self):
        """Event payload chars."""
        total = 0
        for root in (self.workspace, self.seed_workspace):
            if root is None:
                continue
            for files in self.event_payload_paths().values():
                for rel in files:
                    try:
                        total += len((Path(root) / rel).read_text(encoding="utf-8"))
                    except (OSError, UnicodeDecodeError):
                        continue
            break
        return total


def _first_user_text(messages):
    for message in messages:
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return _block_text(content)
    return ""


def _final_assistant_text(messages):
    for message in reversed(messages):
        if message.get("role") != "assistant":
            continue
        content = message.get("content")
        texts = []
        if isinstance(content, str):
            texts = [content]
        elif isinstance(content, list):
            texts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
        joined = "\n".join(t for t in texts if t).strip()
        if joined:
            return joined
    return ""


def _workspace_hint(messages):
    text = _first_user_text(messages)
    match = re.search(r"(?:工作区|Workspace)[:：]\s*(\S+)", text)
    return match[1].rstrip("/") if match else ""


def _locate_record(bundle, traj):
    """artifacts/record.md > round.json record_paths > workspace scan > Write calls."""
    artifact = bundle / "artifacts" / "record.md"
    if artifact.is_file():
        rel = traj.round_info.get("record_relpath")
        for entry in traj.changed_files:
            if entry.get("path", "").startswith("daily/") and is_round_record(entry["path"]):
                rel = entry["path"]
                break
        return rel, artifact.read_text(encoding="utf-8")
    for rel in traj.round_info.get("record_paths") or []:
        for root in (traj.workspace, bundle / "changed"):
            candidate = Path(root) / rel if root else None
            if candidate and candidate.is_file():
                return rel, candidate.read_text(encoding="utf-8")
    moment, agent = traj.sim_time, traj.agent_name
    if traj.workspace and moment and agent:
        day = traj.workspace / "daily" / moment.date().isoformat()
        stem = f"{agent}_{moment:%H%M%S}"
        for suffix in [""] + [f"_{i}" for i in range(1, 10)]:
            candidate = day / f"{stem}{suffix}.md"
            if candidate.is_file():
                return candidate.relative_to(traj.workspace).as_posix(), candidate.read_text(encoding="utf-8")
    for call in reversed(traj.write_calls):
        rel = traj.to_relative(call.file_path)
        if rel and rel.startswith("daily/") and is_round_record(rel) and call.succeeded:
            changed = bundle / "changed" / rel
            if changed.is_file():
                return rel, changed.read_text(encoding="utf-8")
            content = call.arguments.get("content")
            if isinstance(content, str):
                return rel, content
    return None, None


def load_bundle(bundle_dir, seed=None, gold=None):
    """Load one round evidence bundle; seed/gold may be paths or preloaded dicts."""
    bundle = Path(bundle_dir).resolve()
    if not bundle.is_dir():
        raise FileNotFoundError(bundle)
    round_info = {}
    if (bundle / "round.json").is_file():
        round_info = json.loads((bundle / "round.json").read_text(encoding="utf-8"))
    meta = {}
    seed_workspace = None
    if seed is not None:
        seed = Path(seed).resolve()
        seed_workspace = seed / "workspace" if (seed / "workspace").is_dir() else seed
        meta_file = seed / "meta.json"
        if meta_file.is_file():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
    if (bundle / "meta.json").is_file():
        meta.update(json.loads((bundle / "meta.json").read_text(encoding="utf-8")))
    if isinstance(gold, (str, Path)):
        probe_id = round_info.get("probe_id") or meta.get("probes_at_this_seed", [None])[0]
        gold = load_gold(gold, probe_id)
    if gold is None and (bundle / "gold.json").is_file():
        gold = json.loads((bundle / "gold.json").read_text(encoding="utf-8"))
    messages = list(iter_session_messages(bundle / "session")) if (bundle / "session").is_dir() else []
    traj = RoundTrajectory(
        bundle_dir=bundle,
        round_info=round_info,
        meta=meta,
        gold=gold,
        messages=messages,
        tool_calls=extract_tool_calls(messages),
        final_text=_final_assistant_text(messages),
        workspace=bundle / "workspace" if (bundle / "workspace").is_dir() else None,
        seed_workspace=seed_workspace,
        workspace_root_hint=_workspace_hint(messages),
    )
    diff_file = bundle / "workspace_diff.json"
    if diff_file.is_file():
        traj.changed_files = json.loads(diff_file.read_text(encoding="utf-8"))
    traj.record_relpath, traj.record_text = _locate_record(bundle, traj)
    if traj.record_text is not None:
        try:
            traj.record_metadata, traj.record_body = split_record(traj.record_text)
        except Exception as exc:  # noqa: BLE001 - surfaced as an M1 signal, not a crash
            traj.record_parse_error = str(exc)
    return traj


def discover_bundles(root):
    """A bundle has round.json or session/; otherwise search subdirectories."""
    root = Path(root)
    if (root / "round.json").is_file() or (root / "session").is_dir():
        return [root]
    found = []
    for path in sorted(root.rglob("round.json")):
        found.append(path.parent)
    if not found:
        for path in sorted(root.rglob("session")):
            if path.is_dir() and path.parent not in found:
                found.append(path.parent)
    return found

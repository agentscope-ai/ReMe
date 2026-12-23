"""Discover running services and probe local listeners without sending credentials."""

import json
import os
import socket
import stat
from collections.abc import Iterator
from contextlib import contextmanager, suppress

import psutil

from ..config import parse_kwargs
from ..config.start import connection_config
from ..constants import (
    REME_API_CHALLENGE,
    REME_DEFAULT_HOST,
    REME_DEFAULT_PORT,
    normalize_connect_host,
)


def should_precheck_start(service: dict) -> bool:
    """Only network listeners participate in local port discovery."""
    return service.get("transport") != "stdio"


async def find_reme(host: str, port: int) -> str:
    """Identify a ReMe listener without sending the instance token to an unknown port."""
    from httpx import HTTPStatusError

    from ..components.client.http import HttpClient

    try:
        async with HttpClient(
            host=normalize_connect_host(host),
            port=port,
            timeout=2.0,
            send_api_token=False,
        ) as client:
            async for chunk in client.stream_chunks("health_check"):
                health = json.loads(chunk.chunk)["metadata"]["health"]
                if isinstance(health.get("healthy"), bool):
                    return "reme"
    except HTTPStatusError as error:
        if error.response.status_code == 401 and error.response.headers.get("www-authenticate") == REME_API_CHALLENGE:
            return "reme"
    except Exception:
        pass
    # Probe the configured address, including conflicts on non-loopback interfaces.
    # This socket never listens or accepts connections and closes before startup.
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            return "free"
        except OSError:
            return "occupied"


def _processes(attrs: list[str]) -> Iterator[psutil.Process]:
    """Process discovery is optional in clients running inside an OS sandbox."""
    try:
        yield from psutil.process_iter(attrs)
    except (PermissionError, psutil.AccessDenied):
        return


def _pid_on_port(port: int) -> int | None:
    """PID listening on TCP ``port``, or None. Cross-platform via psutil.

    Iterates per-process rather than calling the system-wide
    ``psutil.net_connections()`` — the latter needs root on macOS, while
    per-process connection enumeration works without elevation for
    processes the current user owns (which reme's own server always is).
    """
    for proc in _processes(["pid"]):
        try:
            for conn in proc.net_connections(kind="tcp"):
                if conn.status == psutil.CONN_LISTEN and conn.laddr and conn.laddr.port == port:
                    return proc.info["pid"]
        except (psutil.Error, PermissionError, RuntimeError):
            # macOS can fail to enumerate descriptors while a process is closing them.
            continue
    return None


def _start_arguments(cmdline: list[str]) -> list[str] | None:
    """Identify a ReMe CLI process, excluding supervisors containing child argv."""
    if not cmdline:
        return None

    def command_name(value: str) -> str:
        return value.replace("\\", "/").rsplit("/", 1)[-1].lower()

    executable = command_name(cmdline[0])
    if executable in {"reme", "reme.exe"}:
        action_index = 1
    elif executable.startswith(("python", "pypy")):
        action_index = next(
            (
                index
                for index in range(2, len(cmdline))
                if command_name(cmdline[index - 1]) in {"reme", "reme.exe", "reme.py", "reme.reme"}
            ),
            len(cmdline),
        )
        if "-c" in cmdline[:action_index]:
            return None
    else:
        return None
    if action_index >= len(cmdline) or cmdline[action_index] not in {"start", "-start", "--start"}:
        return None
    return [argument for argument in cmdline[action_index + 1 :] if "=" in argument]


def running_http_workers():
    """Read each worker's listener, plugins and CLI aliases from its public arguments."""
    for proc in _processes(["pid", "ppid", "cmdline"]):
        try:
            cmd = proc.info["cmdline"] or []
            if len(cmd) >= 5 and cmd[1:3] == ["-m", "reme.daemon.worker"]:
                yield proc.info["pid"], proc.info["ppid"], cmd[3], int(cmd[4]), cmd[5:]
        except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError):
            continue


def _worker_config(host, port, options):
    plugins = []
    service = {"backend": "http", "host": host, "port": port}
    for option in options:
        key, separator, value = option.partition("=")
        if not separator:
            plugins.append(key)
        elif key == "--mcp-path":
            service["mcp_path"] = value
        else:
            service.setdefault("cli_aliases", {})[key] = value
    return {"service": service, "plugins": plugins}


def _worker_record(port, *, create=False):
    from pathlib import Path
    from tempfile import gettempdir

    if not 0 < int(port) <= 65535:
        raise ValueError("invalid port")
    directory = Path(gettempdir()) / f"reme-workers-{os.getuid()}"
    if create:
        directory.mkdir(mode=0o700, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError("not a private worker directory")
    return directory / str(int(port))


def _read_record(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_size > 100:
        raise ValueError("invalid worker record")
    with path.open("rb") as handle:
        return handle.read(100)


@contextmanager
def worker_record(port):
    """Publish a disposable PID hint. Never persist launch arguments or credentials."""
    from tempfile import NamedTemporaryFile

    if os.name != "posix":
        yield
        return
    try:
        path = _worker_record(port, create=True)
        identity = f"{os.getpid()} {psutil.Process().create_time()}".encode()
        with NamedTemporaryFile(dir=path.parent, delete=False, mode="wb") as handle:
            try:
                handle.write(identity)
                handle.flush()
                os.replace(handle.name, path)
            except OSError:
                with suppress(OSError):
                    os.unlink(handle.name)
                raise
    except (OSError, ValueError, TypeError, psutil.Error):
        yield
        return
    try:
        yield
    finally:
        with suppress(OSError, ValueError):
            if _read_record(path) == identity:
                path.unlink()


def _recorded_worker(host, port):
    """Trust only the live worker's argv, with the same address matching as a full scan."""
    try:
        path = _worker_record(port)
        pid, created = _read_record(path).split()
        proc = psutil.Process(int(pid))
        if proc.create_time() != float(created) or proc.uids().effective != os.geteuid():
            return None
        cmd = proc.cmdline()
        if (
            len(cmd) >= 5
            and cmd[1:3] == ["-m", "reme.daemon.worker"]
            and cmd[4] == str(port)
            and normalize_connect_host(cmd[3]) == normalize_connect_host(host)
            and proc.is_running()
        ):
            return _worker_config(cmd[3], int(cmd[4]), cmd[5:])
    except (OSError, ValueError, TypeError, OverflowError, psutil.Error):
        pass
    return None


def _iter_running_configs(*, allow_partial: bool = False) -> Iterator[tuple[int, dict]]:
    """Replay running ReMe configurations and allow startup overrides for port probes."""
    parents = set()
    for pid, parent, host, port, options in running_http_workers():
        parents.add(parent)
        yield pid, _worker_config(host, port, options)
    from yaml import YAMLError

    for proc in _processes(["pid", "cmdline"]):
        try:
            info = proc.info
            if info["pid"] in parents:
                continue
            cmdline = info["cmdline"] or []
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        arguments = _start_arguments(cmdline)
        if arguments is None:
            continue
        try:
            overrides = parse_kwargs(*arguments)
        except ValueError:
            continue
        if "job" in overrides:
            continue
        try:
            config = connection_config(overrides, get_config_dir=proc.cwd)
        except psutil.NoSuchProcess:
            continue
        except (OSError, ValueError, psutil.AccessDenied, YAMLError):
            # An incomplete replay can supply a probe address without selecting a job client.
            if not allow_partial:
                continue
            service = overrides.get("service")
            if not isinstance(service, dict) or not service:
                continue
            config = overrides
        service = config.get("service", {})
        if isinstance(service, dict) and should_precheck_start(service):
            yield info["pid"], config


def _scan_reme_procs() -> Iterator[tuple[int, str, int]]:
    """Yield running ReMe PIDs and their configured HTTP probe addresses."""
    for pid, config in _iter_running_configs(allow_partial=True):
        service = config.get("service")
        service = service if isinstance(service, dict) else {}
        host = service.get("host") or REME_DEFAULT_HOST
        port_value = str(service.get("port", REME_DEFAULT_PORT))
        port = int(port_value) if port_value.isdigit() else REME_DEFAULT_PORT
        yield pid, host, port


def running_app_config(*, host: str | None = None, port: int | None = None) -> dict | None:
    """Prefer the requested or default worker's hint, then try process discovery."""
    if os.name == "posix":
        hint_host = REME_DEFAULT_HOST if host is None else host
        hint_port = REME_DEFAULT_PORT if port is None else port
        if config := _recorded_worker(hint_host, hint_port):
            return config
    for _, config in _iter_running_configs():
        service = config.get("service", {})
        if port is not None and str(service.get("port", REME_DEFAULT_PORT)) != str(port):
            continue
        if host is not None and normalize_connect_host(
            service.get("host", REME_DEFAULT_HOST)
        ) != normalize_connect_host(host):
            continue
        return config
    return None


async def locate_reme() -> tuple[str, int, int | None] | None:
    """Find a running reme: try default port, then scanned processes."""
    if await find_reme(REME_DEFAULT_HOST, REME_DEFAULT_PORT) == "reme":
        return REME_DEFAULT_HOST, REME_DEFAULT_PORT, _pid_on_port(REME_DEFAULT_PORT)
    for pid, host, port in _scan_reme_procs():
        if await find_reme(host, port) == "reme":
            return normalize_connect_host(host), port, pid
    return None

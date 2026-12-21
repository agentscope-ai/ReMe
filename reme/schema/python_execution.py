"""Isolated Python orchestration requests and trusted execution settings."""

from pydantic import Field, field_validator

from .common import PositiveInt, StrictModel, Timeout

# Each guest method has its own grant. Only these methods may submit argv to the shell executor.
ARGV_METHODS = frozenset({"cat", "head", "tail", "sed", "tee", "sort", "mkdir", "rm", "cp", "mv", "touch"})
STRUCTURED_COMMANDS = {
    "ls": "ls",
    "stat": "stat",
    "find": "find",
    "grep": "rg",
    "iter_find": "find",
    "iter_grep": "rg",
    "iter_lines": "cat",
}
READ_METHODS = frozenset({"cat", "head", "tail", "sed", "sort", "read_bytes", *STRUCTURED_COMMANDS})
FILE_METHODS = ARGV_METHODS.union(READ_METHODS, {"apply_patch", "view_image", "write_bytes"})


def python_commands(ops):
    """Shell commands reachable from the selected Python methods."""
    return (ARGV_METHODS & ops) | {name for op, name in STRUCTURED_COMMANDS.items() if op in ops}


class PythonRequest(StrictModel):
    code: str = Field(min_length=1)
    execution_timeout: Timeout | None = None

    @field_validator("code")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("code must not be blank")
        return value


class PythonConfig(StrictModel):
    max_memory_bytes: PositiveInt = 256 * 1024 * 1024
    max_code_bytes: PositiveInt = 65536
    exposed_ops: list[str] = Field(default_factory=lambda: sorted(FILE_METHODS))
    max_rpc_calls: PositiveInt = 1000

    @field_validator("exposed_ops")
    @classmethod
    def known_operations(cls, values):
        if unknown := set(values).difference(FILE_METHODS):
            raise ValueError(f"unknown python.exposed_ops: {sorted(unknown)}")
        return values

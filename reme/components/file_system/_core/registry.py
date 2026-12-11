"""An instance-owned command table frozen before serving requests."""

from types import MappingProxyType

from ....schema.file_system import FileSystemError
from .spec import SPECS, parse_command


class CommandRegistry:
    def __init__(self, commands=None):
        allowed = tuple(SPECS) if commands is None else commands
        if not isinstance(allowed, (tuple, list)) or any(name not in SPECS for name in allowed):
            raise ValueError("commands must contain registered command names")
        self.commands = MappingProxyType({name: SPECS[name] for name in allowed})

    def require(self, name, scope):
        if name not in self.commands or scope.commands is not None and name not in scope.commands:
            raise FileSystemError("permission_denied", f"command is not allowed: {name}")

    def parse(self, name, argv, scope):
        self.require(name, scope)
        return parse_command(name, argv)

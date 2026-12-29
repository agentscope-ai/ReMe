import socket
from dataclasses import dataclass
from pathlib import Path

from ..schema.config import Workspace


@dataclass(frozen=True)
class Paths:
    launch: Path
    workspace: Path
    app_name: str
    resource_dir: str
    instance: str
    state_root: Path

    @classmethod
    def resolve(cls, app_name, workspace=None, launch=None):
        cfg = workspace or Workspace()
        start = Path(launch or Path.cwd()).resolve()
        root = (start / Path(cfg.root or "." + app_name).expanduser()).resolve()
        state = (start / Path(cfg.state_root).expanduser()).resolve() if cfg.state_root else root
        instance = cfg.instance or f"{app_name}-{socket.gethostname()}"
        Workspace(instance=instance)
        return cls(start, root, app_name, cfg.resource_dir, instance, state)

    @property
    def resource(self):
        return self.workspace / self.resource_dir

    @property
    def daemon(self):
        return self.state_root / "daemon" / self.instance

    @property
    def logs(self):
        return self.state_root / "logs" / self.instance

    @property
    def socket(self):
        return self.daemon / "endpoint.json"

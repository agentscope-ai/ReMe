"""Only the outermost process creates file handlers."""

import time
from logging import Formatter, Logger
from logging.handlers import RotatingFileHandler


def file_logger(paths, cfg):
    root = paths.logs
    if any(p.is_symlink() for p in (root.parent, root, root / "app.log", root / "tasks")):
        raise ValueError("unsafe log directory")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    logger = Logger(paths.app_name, cfg.level)
    handler = RotatingFileHandler(
        root / "app.log", maxBytes=cfg.max_file_mb * 1024**2, backupCount=cfg.backup_count, encoding="utf8"
    )
    handler.setFormatter(Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    return logger


def prune_logs(paths, cfg, active):
    root = paths.logs
    cutoff = time.time() - cfg.task_retention_days * 86400
    files = sorted(
        (p for p in root.rglob("*.log*") if p.is_file() and not p.is_symlink()),
        key=lambda p: p.stat().st_mtime,
    )
    size = sum(p.stat().st_size for p in files)
    for p in files:
        if p.name == "app.log" or p.name.split(".log", 1)[0] in active:
            continue
        stat = p.stat()
        if size > cfg.total_limit_mb * 1024**2 or (p.parent.name == "tasks" and stat.st_mtime < cutoff):
            p.unlink(missing_ok=True)
            size -= stat.st_size

"""Shared process identity checks for workers and independent tasks."""

import contextlib
import os

import psutil


def identity(proc):
    return proc.pid, psutil.Process(proc.pid).create_time()


def signal_group(pid, created, sig):
    with contextlib.suppress(psutil.NoSuchProcess, ProcessLookupError):
        if psutil.Process(pid).create_time() == created:
            os.killpg(pid, sig)

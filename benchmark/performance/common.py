"""Shared environment and statistics for offline benchmarks."""

import argparse
import math
import statistics
from importlib.metadata import version
from platform import machine, python_version, system


def environment():
    return {"system": system(), "machine": machine(), "python": python_version(), "reme-engine": version("reme-engine")}


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def latency(samples):
    return {"median_ms": statistics.median(samples), "p95_ms": sorted(samples)[math.ceil(len(samples) * 0.95) - 1]}


def rounds(items, repeats):
    """Warm up once, then rotate which contender runs first."""
    items = list(items)
    for trial in range(repeats + 1):
        offset = trial % len(items)
        for item in items[offset:] + items[:offset]:
            yield trial, item

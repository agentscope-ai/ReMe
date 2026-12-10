"""Build the engine dependency from its single version source."""

from pathlib import Path
import tomllib

from setuptools import setup

ROOT = Path(__file__).resolve().parent
with (ROOT / "pyproject.toml").open("rb") as config_file:
    config = tomllib.load(config_file)
with (ROOT / "rust" / "Cargo.toml").open("rb") as cargo_file:
    engine = tomllib.load(cargo_file)

setup(install_requires=[f"reme-engine=={engine['package']['version']}", *config["tool"]["reme"]["dependencies"]])

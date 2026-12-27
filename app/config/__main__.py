"""Print the default configuration without starting any components."""

import yaml

from ..builtin.config import DEFAULT
from ..schema import ApplicationConfig
from .loader import resource


def main():
    settings = ApplicationConfig.model_validate(resource(DEFAULT))
    print(f"# Generated with python -m {__package__} > docs/defaults.yaml")
    config = settings.model_dump(mode="json")
    for job in config["jobs"].values():
        for flag in ("enabled", "expose"):
            if job[flag]:
                del job[flag]
    print(yaml.safe_dump(config, sort_keys=False), end="")


if __name__ == "__main__":
    main()

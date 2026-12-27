"""Installed CLI entry point."""

from .application import ReMe


def main():
    return ReMe.cli()


if __name__ == "__main__":
    main()

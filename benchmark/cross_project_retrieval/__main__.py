"""Compare retrieval ranks before and after indexing a sibling project's notes."""

import argparse
import asyncio
import json

from .experiment import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("local", "sqlite"), default="local")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(evaluate(args.backend)), indent=2))


if __name__ == "__main__":
    main()

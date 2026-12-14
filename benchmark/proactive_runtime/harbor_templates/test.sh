#!/bin/bash
set -euo pipefail
mkdir -p /logs/verifier
/opt/venv/bin/python /tests/run_verifier.py 2>&1 | tee /logs/verifier/test-stdout.txt

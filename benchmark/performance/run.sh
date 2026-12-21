#!/usr/bin/env bash
# Run from any directory using the active Python environment.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ ${1:-} == -h || ${1:-} == --help ]]; then
    echo "Usage: $0 [--published] [--repeats N]"
    exit 0
fi
out=$(mktemp -d "${TMPDIR:-/tmp}/reme-performance.XXXXXXXX")
out=$(cd "$out" && pwd)
echo "Results: $out" >&2

if [[ ${1:-} == --published ]]; then
    shift
    revision=11a7df86e19de6892e7fbc5403e1fceef242850b
    source_dir="$out/source"
    mkdir -p "$source_dir/benchmark/performance/shell"
    git archive "$revision" reme | tar -x -C "$source_dir"
    cp benchmark/performance/*.py "$source_dir/benchmark/performance/"
    cp benchmark/performance/shell/*.py "$source_dir/benchmark/performance/shell/"
    cd "$source_dir"
fi

python3 -m benchmark.performance small "$@" > "$out/small.json"
python3 -m benchmark.performance report "$out/small.json" | tee "$out/report.md"
for lang in en zh; do
    python3 -m benchmark.performance report "$out/small.json" --readme "$lang" > "$out/$lang.md"
done

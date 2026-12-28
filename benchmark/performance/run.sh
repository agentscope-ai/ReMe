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
    revision=402a032ae85ff3cb10d363b9488e7f17b1ceee13
    source_dir="$out/source"
    # The published driver predates the plugin split and imports the original storage API.
    driver=0cbe694bc75fc3622e8ab68be9f21525f158719c
    mkdir -p "$source_dir"
    git archive "$revision" reme | tar -x -C "$source_dir"
    git archive "$driver" benchmark/performance | tar -x -C "$source_dir"
    cd "$source_dir"
fi

python -m benchmark.performance small "$@" > "$out/small.json"
python -m benchmark.performance report "$out/small.json" | tee "$out/report.md"
for lang in en zh; do
    python -m benchmark.performance report "$out/small.json" --readme "$lang" > "$out/$lang.md"
done

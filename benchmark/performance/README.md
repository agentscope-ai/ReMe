# Small-file reads and searches on Linux

[中文](README_ZH.md) · [Raw samples](small.json) · [Reproduce](#reproduce)

Bash reads Linux files directly. ReMe Shell runs the same commands on ordinary files (Local) and a SQLite database. The tables compare latency and result consistency separately.

## How to read the table

For Local `rg-16`, sort the 100 times from fastest to slowest. The mean of the middle two is 3.74 ms (median), and the 95th time is 3.83 ms (P95). Searching 64 notes takes a median of 8.40 ms.

Each persistent worker ran 100 trials after warm-up. `cat` reads one note of 128 B to 64 KiB. `rg` searches 4, 16, 32 or 64 notes of 1 KiB each, with one match per note. Timings include output transfer and exclude startup and model calls.

| Task (median / P95, ms) | Bash | ReMe Local | ReMe SQLite |
| --- | ---: | ---: | ---: |
| `cat-128B` | 0.54 / 0.58 | 0.72 / 0.84 | 0.76 / 0.84 |
| `cat-512B` | 0.51 / 0.61 | 0.80 / 0.86 | 0.81 / 0.84 |
| `cat-1KiB` | 0.51 / 0.61 | 0.81 / 0.86 | 0.82 / 0.85 |
| `cat-2KiB` | 0.50 / 0.53 | 0.82 / 1.10 | 0.83 / 1.08 |
| `cat-4KiB` | 0.50 / 0.55 | 0.85 / 0.88 | 0.84 / 0.88 |
| `cat-8KiB` | 0.50 / 0.52 | 0.87 / 0.91 | 0.88 / 0.91 |
| `cat-16KiB` | 0.50 / 0.53 | 0.93 / 0.97 | 0.94 / 0.97 |
| `cat-32KiB` | 0.52 / 0.63 | 1.06 / 1.12 | 1.08 / 1.11 |
| `cat-64KiB` | 0.58 / 0.70 | 1.32 / 1.44 | 1.28 / 1.39 |
| `rg-4` | 3.74 / 4.81 | 2.72 / 2.83 | 2.48 / 2.56 |
| `rg-16` | 3.78 / 3.95 | 3.74 / 3.83 | 3.34 / 3.41 |
| `rg-32` | 3.87 / 4.58 | 5.13 / 5.24 | 4.44 / 4.57 |
| `rg-64` | 4.00 / 4.33 | 8.40 / 8.68 | 7.01 / 7.18 |

| Matching results | Local ↔ Bash | SQLite ↔ Bash | Local ↔ SQLite |
| --- | ---: | ---: | ---: |
| Read and search | 10/10 | 10/10 | 10/10 |
| Pipelines and control flow | 7/7 | 7/7 | 7/7 |
| File changes | 5/5 | 5/5 | 5/5 |
| Total | 22/22 | 22/22 | 22/22 |

## Do the results match?

All three pairs agreed on exit status, output and file changes in the 22 cases tested. For designated path listings, the check strips `remefs://` and sorts the lines before comparing.

The three workers rotated on the same four physical cores of an Intel Xeon Platinum 8369B server with local ext4, glibc 2.35, Python 3.12 and reme-engine 0.1.

## Reproduce

To verify the tables, use Python 3.11+ at the repository root to render the published samples.

```bash
python -m benchmark.performance report benchmark/performance/small.json
```

For new timings on Linux, install Git, Bash, GNU coreutils, grep, sed and ripgrep. The [script](run.sh) uses `--published` to export `reme/` from [402a032a](https://github.com/agentscope-ai/ReMe/commit/402a032ae85ff3cb10d363b9488e7f17b1ceee13). It pairs that source with the benchmark scripts from [0cbe694b](https://github.com/agentscope-ai/ReMe/commit/0cbe694bc75fc3622e8ab68be9f21525f158719c). Use a full Git checkout containing both revisions and install the source revision in a separate environment for its pinned engine.

```bash
git worktree add --detach ../reme-perf 402a032ae85ff3cb10d363b9488e7f17b1ceee13
python3 -m venv ../reme-perf/.venv
source ../reme-perf/.venv/bin/activate
python -m pip install -e "../reme-perf[core,dev]"
bash benchmark/performance/run.sh --published
```

The results directory contains `small.json`, the full `report.md` and summaries `zh.md` and `en.md`. The script runs all 13 cases together. The published 64 KiB read and 64-note search were measured separately on the same host.

To benchmark this checkout, switch back to its Python environment and omit `--published`. Add `--repeats 1` for a single trial.

[Workloads](shell/small.py) · [Consistency checks](shell/cases.py) · [Timing and validation](shell/suite.py) · [Statistics](common.py) · [Report generation](report.py)

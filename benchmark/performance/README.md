# Small-file reads and searches on Linux

[中文](README_ZH.md) · [Raw samples](small.json) · [Reproduce](#reproduce)

How long does it take to open one note or search dozens of notes? Bash works directly on Linux files. The other two runs use ReMe Shell with ordinary local files or a SQLite database.

## How to read the table

Start with `rg-16`, a search across 16 notes. The Local cell reads `3.74 / 3.83`. Sort the 100 timings from fastest to slowest. The mean of the middle two is 3.74 milliseconds (median). The 95th result is 3.83 milliseconds (P95).

For `rg-64`, the same Local median rises to 8.40 milliseconds. Pick the row closest to your file sizes and counts. These timings exclude model reasoning and response generation.

Persistent workers ran each task 100 times after warm-up. `cat` reads one note from 128 B to 64 KiB. `rg` searches 4, 16, 32 or 64 notes of 1 KiB each, with one matching line per note. Times include output transfer and exclude startup.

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

Each column of the second table compares two runners. The first `10/10` means all ten read and search cases matched. All three pairs agreed across the 22 tested cases. Check untested commands separately.

The three workers rotated on the same four physical cores of an Intel Xeon Platinum 8369B server with local ext4, glibc 2.35, Python 3.12.14 and reme-engine 0.1.3.

## Reproduce

From the repository root on Linux, with Python 3.11+, Git, Bash, GNU coreutils, grep, sed and ripgrep installed, run

```bash
python3 -m pip install -e ".[core,dev]"
bash benchmark/performance/run.sh --published
```

The [script](run.sh) exports the [published revision](https://github.com/agentscope-ai/ReMe/commit/402a032ae85ff3cb10d363b9488e7f17b1ceee13) from local Git history into a temporary directory without switching branches. Omit `--published` to test the current checkout. For a single trial, run `bash benchmark/performance/run.sh --repeats 1`.

The script prints the results directory containing raw samples (`small.json`), full tables (`report.md`) and homepage tables (`en.md` and `zh.md`). The 64 KiB read and 64-note search were measured separately on the same host. The script runs all 13 tasks together.

To rebuild the tables from published samples, run `python3 -m benchmark.performance report benchmark/performance/small.json`.

[Workloads](shell/small.py) · [Consistency checks](shell/cases.py) · [Timing and validation](shell/suite.py)

To verify a number, inspect individual [timings](small.json), compute the [median and P95](common.py) and compare them with the [rendered table](report.py).

# Small-file reads on Linux

[12,000 timings and commands](small.json) · [Fixtures and expected output](../shell/small.py) · [Host and tool versions](README.md#environment)

We held the input and output at 16 KiB while increasing the file count. Local's median speedup rose from 1.03× for one file to 1.75× for four, 2.74× for 16 and 3.66× for 64. A single `cat` can now batch small reads. Piping the same kind of input to `wc -l` showed a smaller gain of 1.08× for 32 files. The pipeline still uses demand-driven reads.

## What each command reads

- `cat-128B` through `cat-32KiB` read a single UTF-8 note. Each line is 64 bytes including the newline. Each note has a distinct ID, line numbers and one TODO per eight lines.
- `head` through `preview` use the same 8 KiB note. They read the first or last five lines, extract lines 61–65, count lines, find all 16 TODO lines with grep or ripgrep, search for an absent token, or pipe grep to head for three matches.
- `cat-NxB` reads N files of B bytes in filename order with one glob. The fixed-total comparison uses `cat-16KiB`, `cat-4x4096`, `cat-16x1024` and `cat-64x256`.
- `rg-N`, `miss-N` and `count-N` use N notes of 1 KiB each. They return one hit per file, return no hits with exit status 1, or pipe all files through `wc -l`. Bash starts external tools for these commands.

## Results

All 30 commands passed on all four workers. Times are milliseconds per complete command. Local speedup divides the unrounded baseline median by the optimized median. Small differences near 1× may reflect run-to-run variation.

| Case (median / P95, ms) | Bash | Local before | Local after | SQLite | Local speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cat-128B` | 0.59 / 0.67 | 0.81 / 0.89 | 0.77 / 1.09 | 0.78 / 0.85 | 1.05× |
| `cat-512B` | 0.55 / 0.60 | 0.85 / 0.89 | 0.79 / 0.84 | 0.79 / 0.85 | 1.08× |
| `cat-1KiB` | 0.55 / 0.64 | 0.87 / 0.90 | 0.82 / 0.85 | 0.79 / 0.82 | 1.06× |
| `cat-2KiB` | 0.56 / 0.59 | 0.86 / 0.93 | 0.83 / 0.87 | 0.80 / 0.85 | 1.04× |
| `cat-4KiB` | 0.56 / 0.59 | 0.87 / 0.92 | 0.85 / 0.88 | 0.83 / 0.86 | 1.02× |
| `cat-8KiB` | 0.55 / 0.61 | 0.91 / 0.95 | 0.88 / 0.92 | 0.87 / 0.90 | 1.03× |
| `head` | 0.60 / 0.68 | 1.29 / 1.38 | 1.31 / 1.36 | 1.38 / 1.43 | 0.99× |
| `tail` | 0.58 / 0.68 | 1.53 / 1.59 | 1.47 / 1.55 | 1.53 / 1.59 | 1.03× |
| `range` | 0.78 / 0.85 | 1.75 / 1.82 | 1.70 / 2.23 | 1.75 / 1.92 | 1.03× |
| `count` | 0.54 / 0.61 | 1.43 / 1.47 | 1.39 / 1.43 | 1.33 / 1.40 | 1.03× |
| `grep` | 0.76 / 0.84 | 2.15 / 2.86 | 1.78 / 2.39 | 1.70 / 1.76 | 1.21× |
| `rg` | 1.54 / 1.63 | 2.17 / 2.32 | 1.78 / 2.14 | 1.71 / 1.82 | 1.22× |
| `miss` | 1.42 / 1.51 | 2.04 / 2.11 | 1.66 / 1.72 | 1.62 / 1.68 | 1.23× |
| `preview` | 0.85 / 0.97 | 2.82 / 2.96 | 2.83 / 2.92 | 2.96 / 3.07 | 1.00× |
| `cat-16KiB` | 0.56 / 0.63 | 0.98 / 1.01 | 0.95 / 0.98 | 0.96 / 0.98 | 1.03× |
| `cat-32KiB` | 0.57 / 0.63 | 1.11 / 1.15 | 1.05 / 1.11 | 1.07 / 1.13 | 1.06× |
| `cat-4x4096` | 0.61 / 0.69 | 2.82 / 3.13 | 1.61 / 1.71 | 1.45 / 1.51 | 1.75× |
| `cat-64x256` | 1.14 / 1.37 | 27.65 / 29.43 | 7.55 / 7.89 | 6.30 / 6.44 | 3.66× |
| `cat-4x1024` | 0.67 / 0.84 | 2.95 / 3.27 | 1.56 / 1.73 | 1.37 / 1.52 | 1.90× |
| `rg-4` | 3.80 / 4.74 | 5.25 / 5.58 | 2.76 / 2.91 | 2.54 / 2.69 | 1.90× |
| `miss-4` | 3.26 / 3.51 | 4.96 / 5.30 | 2.65 / 2.91 | 2.35 / 2.42 | 1.87× |
| `count-4` | 0.79 / 1.04 | 4.14 / 4.34 | 4.01 / 4.25 | 3.51 / 3.64 | 1.03× |
| `cat-16x1024` | 0.78 / 0.89 | 8.05 / 8.59 | 2.93 / 3.09 | 2.46 / 2.53 | 2.74× |
| `rg-16` | 3.88 / 4.20 | 13.93 / 14.68 | 4.03 / 4.29 | 3.42 / 3.57 | 3.46× |
| `miss-16` | 3.37 / 4.38 | 13.28 / 14.17 | 3.76 / 4.08 | 3.16 / 3.29 | 3.53× |
| `count-16` | 0.91 / 1.22 | 10.76 / 11.38 | 10.31 / 10.63 | 9.09 / 9.36 | 1.04× |
| `cat-32x1024` | 0.93 / 1.21 | 15.10 / 15.85 | 4.59 / 4.98 | 3.82 / 4.30 | 3.29× |
| `rg-32` | 4.06 / 4.78 | 25.10 / 26.19 | 5.46 / 6.02 | 4.58 / 5.03 | 4.60× |
| `miss-32` | 3.43 / 4.49 | 24.62 / 25.65 | 5.13 / 5.45 | 4.25 / 4.43 | 4.80× |
| `count-32` | 1.07 / 1.34 | 19.50 / 20.56 | 18.00 / 19.14 | 16.42 / 19.19 | 1.08× |

## Method

This separate run used CPU IDs 40–43 on the same Linux host with glibc 2.35, local ext4 and reme-engine 0.1.3. We rotated four persistent workers in sequential order for one warm-up and 100 measured trials per task. Bash ran with GNU tools and ripgrep. The other workers ran Local before optimization, Local after optimization and SQLite after optimization. The two Python source hashes in [small.json](small.json) match [before.json](before.json) and [linux.json](linux.json). The baseline is a development snapshot. The optimized runtime is [11a7df86](https://github.com/agentscope-ai/ReMe/commit/11a7df86e19de6892e7fbc5403e1fceef242850b).

Each worker had a separate workspace. Timings include the request and response over pipes, shell execution, authorization in ReMe and all output bytes. They exclude startup, writing fixtures and validation. We checked stdout, stderr and exit status each time, plus the changed paths reported by ReMe. We compared file contents before timing, after warm-up and after each task. For unordered multi-file search only, we normalized the path prefix and sorted records. This measures warm command latency with cached files. It does not measure cold disk access or CLI startup.

## Reproduce

Run from the current checkout with the [benchmark dependencies](../README.md#复现). Point `--baseline` at a trusted checkout containing the earlier `reme/` package. Both versions use the same interpreter, worker script and engine. Omit the option to run just Bash, Local and SQLite. Adjust CPU IDs for the host.

```bash
taskset -c 40-43 python -m benchmark small --baseline ../reme-before --repeats 100 > run.json
python -m benchmark report run.json
python -m benchmark report run.json --readme en
```

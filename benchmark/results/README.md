# Linux Shell benchmark

[Method and commands](../README.md) · [Scripts and expected output](../shell/cases.py) · [5,400 individual Shell timings](linux.json) · [Storage and search measurements](diagnostics.json)

[Small-file reads](small.md) compare Bash, both versions of Local and SQLite in a separate 30-task run with 100 trials per cell.

## Environment

We ran Bash, ReMe Local and ReMe SQLite on one Linux server. Each batch used four physical cores. All three configurations used separate workspaces on the same local ext4 volume.

| Setting | Value |
| --- | --- |
| Machine | 2 × Intel Xeon Platinum 8369B at 2.90 GHz, 64 physical cores, 128 logical CPUs, approximately 755 GiB RAM |
| OS | Alibaba Group Enterprise Linux Server 7.2 (Paladin), x86_64, kernel 4.19.91-009.ali4000.alios7.x86_64 |
| C library | glibc 2.35, loaded by isolated copies of Python, Bash and GNU utilities |
| Shell tools | Bash 4.2.46, GNU coreutils 8.22, GNU grep 2.20, GNU sed 4.2.2, ripgrep 14.1.1 (standalone musl binary), LC_ALL=C |
| Runtime | ReMe 0.5.0 development snapshot, Python source digest `9c3e3b117088`, reme-engine 0.1.3 built in release mode with Rust 1.100.1, Python 3.12.14 |
| Storage | Local ext4 files and SQLite 3.53.4 on ext4, WAL journal with the default FULL synchronous setting |
| Host load | 1-minute load average sampled every 5 seconds from 2026-12-21T01:19:58+0800 to 2026-12-21T01:23:03+0800, range 4.14–5.96, median 5.40 |
| CPU affinity | Warm batches on CPU IDs 40–43 and 12–15, CLI batches on 48–51 and 20–23. Each ID in these sets maps to a distinct physical core. |

The warm and CLI batches ran in parallel on disjoint CPU sets. The second pair started 45 seconds after the first. CPU affinity limits where each process can run. It does not reserve the cores or isolate the disk from other work on this server.

Each batch checked 22 scripts, then ran 15 tasks with one untimed warm-up and 30 measured trials per task and implementation. Within a task the implementations ran sequentially in rotating order. Data preparation, validation and diagnostic counters were outside the timed intervals. The tables use all 60 samples per cell, in batch order. The raw JSON includes the scripts, fixture hashes and individual measurements.

## Findings

- All three implementations agreed on 22 scripts in every batch. We checked stdout, stderr, exit status and resulting files, normalizing path prefixes and traversal order for unordered multi-file results.
- Median read times for 1 KiB were 0.59 / 0.79 / 0.79 ms in warm workers and 1.71 / 72.89 / 72.91 ms in fresh CLI processes, in Bash, Local and SQLite order. A ReMe CLI call includes the new client and a loopback HTTP request to an existing worker with an explicit host and port.
- Median times for searching 1,000 notes were 8.60 / 87.61 / 69.14 ms. Moving all eight matches from the start to the end of a 4 MiB log changed preview medians from 2.31 / 3.34 / 5.45 to 3.11 / 21.04 / 25.51 ms.
- Bash appends with built-in printf and redirection. Local stages and syncs a replacement and SQLite commits a transaction. Command completion does not establish equivalent crash durability.

Each cell shows **median / P95 in milliseconds**. Ratios divide unrounded medians. The [optimization report](../OPTIMIZATION.md) compares the same scripts against the [pre-change snapshot](before.json) using the same engine. Each snapshot digest covers the sorted relative paths and contents of all Python files under `reme/`, each path and file followed by a NUL byte.

## Warm workers

| Matching results | Local ↔ Bash | SQLite ↔ Bash | Local ↔ SQLite |
| --- | ---: | ---: | ---: |
| Read and search | 10/10 | 10/10 | 10/10 |
| Pipelines and control flow | 7/7 | 7/7 | 7/7 |
| File changes | 5/5 | 5/5 | 5/5 |
| Total | 22/22 | 22/22 | 22/22 |

| Task (median / P95, ms) | Bash | ReMe Local | ReMe SQLite | Local/Bash | SQLite/Bash | SQLite/Local |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cat-1KiB` | 0.59 / 0.82 | 0.79 / 0.90 | 0.79 / 0.86 | 1.36× | 1.35× | 0.99× |
| `cat-32KiB` | 0.58 / 0.63 | 0.82 / 0.89 | 0.79 / 0.86 | 1.41× | 1.35× | 0.96× |
| `sed-1MiB` | 1.39 / 1.66 | 6.09 / 6.31 | 6.17 / 6.45 | 4.39× | 4.44× | 1.01× |
| `append-1MiB` | 0.18 / 0.20 | 6.59 / 7.11 | 8.54 / 9.88 | 36.85× | 47.76× | 1.30× |
| `sed-4MiB` | 3.11 / 3.50 | 20.24 / 21.02 | 25.89 / 26.80 | 6.51× | 8.33× | 1.28× |
| `head-early` | 2.31 / 2.86 | 3.34 / 3.60 | 5.45 / 6.05 | 1.44× | 2.36× | 1.63× |
| `append-4MiB` | 0.20 / 0.22 | 14.61 / 17.82 | 33.27 / 35.95 | 71.41× | 162.58× | 2.28× |
| `head-late` | 3.11 / 3.53 | 21.04 / 21.72 | 25.51 / 27.11 | 6.76× | 8.19× | 1.21× |
| `head-one` | 2.87 / 3.38 | 21.08 / 22.00 | 25.96 / 27.10 | 7.36× | 9.06× | 1.23× |
| `rg-100` | 4.20 / 5.10 | 10.84 / 11.37 | 8.79 / 9.22 | 2.58× | 2.09× | 0.81× |
| `miss-100` | 3.93 / 4.67 | 10.48 / 11.13 | 8.58 / 8.90 | 2.67× | 2.18× | 0.82× |
| `dedup-100` | 1.68 / 2.27 | 13.41 / 13.92 | 11.57 / 12.10 | 7.97× | 6.88× | 0.86× |
| `rg-1000` | 8.60 / 9.75 | 87.61 / 89.37 | 69.14 / 70.16 | 10.18× | 8.04× | 0.79× |
| `miss-1000` | 7.09 / 8.20 | 85.23 / 86.51 | 67.09 / 69.72 | 12.02× | 9.46× | 0.79× |
| `dedup-1000` | 9.52 / 9.94 | 110.78 / 112.05 | 91.86 / 92.99 | 11.64× | 9.65× | 0.83× |

## Fresh CLI processes

| Matching results | Local ↔ Bash | SQLite ↔ Bash | Local ↔ SQLite |
| --- | ---: | ---: | ---: |
| Read and search | 10/10 | 10/10 | 10/10 |
| Pipelines and control flow | 7/7 | 7/7 | 7/7 |
| File changes | 5/5 | 5/5 | 5/5 |
| Total | 22/22 | 22/22 | 22/22 |

| Task (median / P95, ms) | Bash | ReMe Local | ReMe SQLite | Local/Bash | SQLite/Bash | SQLite/Local |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cat-1KiB` | 1.71 / 2.04 | 72.89 / 74.05 | 72.91 / 74.32 | 42.66× | 42.67× | 1.00× |
| `cat-32KiB` | 1.65 / 2.01 | 71.90 / 74.17 | 71.93 / 74.21 | 43.68× | 43.70× | 1.00× |
| `sed-1MiB` | 2.50 / 3.00 | 76.73 / 82.41 | 76.69 / 78.78 | 30.72× | 30.70× | 1.00× |
| `append-1MiB` | 1.38 / 1.66 | 78.26 / 80.34 | 80.64 / 82.52 | 56.65× | 58.38× | 1.03× |
| `sed-4MiB` | 4.08 / 4.45 | 91.55 / 93.55 | 98.17 / 100.40 | 22.45× | 24.07× | 1.07× |
| `head-early` | 4.07 / 4.59 | 73.81 / 76.21 | 76.95 / 78.68 | 18.13× | 18.90× | 1.04× |
| `append-4MiB` | 1.45 / 2.36 | 86.92 / 88.79 | 107.90 / 111.30 | 59.92× | 74.38× | 1.24× |
| `head-late` | 4.66 / 5.06 | 93.84 / 96.68 | 99.27 / 101.11 | 20.14× | 21.30× | 1.06× |
| `head-one` | 4.34 / 4.82 | 93.24 / 95.90 | 98.94 / 101.28 | 21.49× | 22.81× | 1.06× |
| `rg-100` | 5.50 / 5.97 | 82.30 / 85.76 | 80.45 / 85.47 | 14.97× | 14.64× | 0.98× |
| `miss-100` | 5.35 / 6.20 | 82.70 / 85.01 | 80.20 / 82.69 | 15.45× | 14.99× | 0.97× |
| `dedup-100` | 3.01 / 3.33 | 85.63 / 88.43 | 83.38 / 87.26 | 28.47× | 27.73× | 0.97× |
| `rg-1000` | 9.39 / 10.39 | 158.19 / 161.71 | 139.86 / 142.83 | 16.85× | 14.90× | 0.88× |
| `miss-1000` | 8.16 / 8.82 | 155.99 / 163.64 | 138.34 / 145.86 | 19.12× | 16.96× | 0.89× |
| `dedup-1000` | 10.71 / 10.98 | 182.48 / 190.29 | 163.73 / 166.31 | 17.04× | 15.29× | 0.90× |

## Does head reduce the work?

With 100 notes, we compared a full search with the same search piped to `head -n 5`. Each preview had to match the first five lines of that worker's full output in order. External ripgrep used one thread for this diagnostic to keep traversal order stable.

| Matches | Bash median, full → head (ms) | Local median (ms) | SQLite median (ms) | Local reads | SQLite reads |
| --- | ---: | ---: | ---: | ---: | ---: |
| Every file | 2.57 → 2.62 | 10.41 → 7.19 | 8.36 → 6.10 | 100 → 5 | 100 → 5 |
| Every 20th file | 2.35 → 2.40 | 10.46 → 58.11 | 8.28 → 54.51 | 100 → 85 | 100 → 81 |
| Just one file | 2.41 → 2.50 | 10.23 → 66.81 | 8.18 → 65.11 | 100 → 100 | 100 → 100 |

Read counts include individual streams and files delivered in batches. The full scan batches small files. The preview reads on demand, so a sparse preview can take longer even when it reads fewer files.

## Storage and BM25

These [component measurements](diagnostics.json) used 30 trials each. The preview, update, filter and storage suites ran on CPU IDs 40–43, 48–51, 12–15 and 20–23 respectively.

- Walking 1,000 empty files returned 1,001 entries including the root. Median times were 25.18 ms on Local and 23.05 ms on SQLite.
- Replacing one document in a 1,000-document BM25 index took 0.009 ms at the median. Rebuilding the in-memory index took 4.035 ms.
- With 100 allowed documents out of 100,000, filtering inside BM25 took 12.26 ms at the median. Returning the complete ranking and filtering in Python took 135.92 ms. The top ten IDs, scores and evidence lines agreed.

## Reproduce

For the same runtime, use the source snapshot above with the pinned `reme-engine==0.1.3` wheel. Use the same Python environment and temporary volume for the workers and CLI. Adapt the CPU IDs to the machine.

```bash
taskset -c 40-43 python -m benchmark shell --mode warm --repeats 30 > warm1.json &
taskset -c 48-51 python -m benchmark shell --mode cli --repeats 30 > cli1.json &
sleep 45
taskset -c 12-15 python -m benchmark shell --mode warm --repeats 30 > warm2.json &
taskset -c 20-23 python -m benchmark shell --mode cli --repeats 30 > cli2.json &
wait
python -m benchmark report benchmark/results/linux.json
```

For each mode, verify that both batches agree on the checks, scripts, input hashes and expected exits. Concatenate their sample arrays before computing quantiles. The final command renders the published tables directly from the saved samples.

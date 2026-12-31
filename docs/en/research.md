# Benchmarks and papers

After a meeting moves, an assistant instantly finds the old notice and gives the wrong time. Retrieval speed, answer accuracy and the ability to flag a conflict are separate questions.

## Research papers {#papers}

| Paper | Question |
| --- | --- |
| [Remember Me, Refine Me](./papers/reme.md) | What should an agent keep after completing a task? |
| [ExpG](./papers/expg.md) | How can past calls improve tool selection, arguments and interpretation of results? |
| [HoMe](./papers/home.md) | How can a wrong answer reveal which part of a memory system to change? |

For research citations, use the BibTeX on each paper's page. To cite the software, see the [project README](../../README.md).

## Memory and context benchmarks {#memory-benchmarks}

These five [archived experiments](https://github.com/agentscope-ai/ReMe/tree/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark) describe earlier code, models and datasets.

| What to check | Benchmark | How to read the result |
| --- | --- | --- |
| Update a decision while preserving history | [LongMemEval](./benchmarks/longmemeval.md#metrics) | Full set and held-out denominators |
| Follow a change in a long conversation | [BEAM](./benchmarks/beam.md#metrics) | History size, question sets, graded score and pass rate |
| Find and interpret evidence in images and text | [MemLens](./benchmarks/memlens.md#metrics) | Common exclusions and semantic scoring |
| Answer from details in screenshots | [MobileMem-Omni](./benchmarks/mobilemem.md#metrics) | Task subset, completed answers and total questions |
| Account for unstated preferences | [π-Bench](./benchmarks/pibench.md#metrics) | Completeness (COMP) and proactiveness (PROC) |

## File system performance {#file-system-performance}

The [Shell benchmarks](../../benchmark/performance/README.md) check result consistency across Bash, ReMe Local and ReMe SQLite and measure small-file reads and searches. Rebuild the tables from the published samples without running the workloads.

For end-to-end cost, track memory construction, answering, tool calls and grading separately. Use an isolated environment for the archived experiments.

## How to reproduce an archived run {#reproduce}

The five historical benchmarks use the same revision. From a repository containing that commit, create a separate checkout without disturbing your current branch or edits.

```bash
git worktree add --detach ../reme-benchmarks 02256ff185ab60c0c04fa9a37a33b758ff2ce606
cd ../reme-benchmarks
```

Follow the experiment guide on each page for the environment, dataset and models. Start with the smallest supported run and check inputs, answers and scores. External model calls may incur charges.

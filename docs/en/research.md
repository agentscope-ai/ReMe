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

| Benchmark | Evaluation setup | Historical result |
| --- | --- | --- |
| [LongMemEval](./benchmarks/longmemeval.md) | Same 250 held-out cleaned-s questions before and after HoMe | Accuracy rose from 88.8% to 91.6%, seven more correct answers |
| [BEAM](./benchmarks/beam.md) | 400 questions at 100K history and 700 at 1M | Binary pass rates of 62.0% and 60.9%, respectively |
| [MemLens](./benchmarks/memlens.md) | Qwen3.8-Max, 256K history, 189 questions scored for every method | Full multimodal history scored 65.61% accuracy and ReMe Image 72.49% |
| [MobileMem-Omni](./benchmarks/mobilemem.md) | Qwen3.8-Max, 1,333 questions, missing answers scored zero | Full multimodal history scored 46.81% accuracy and ReMe Image 60.69% |
| [π-Bench](./benchmarks/pibench.md) | Five simulated user types with implicit needs | Proactivity score (PROC) of 0.580 |

## File system performance {#file-system-performance}

The [Shell benchmarks](../../benchmark/performance/README.md) check result consistency across Bash, ReMe Local and ReMe SQLite and measure small-file reads and searches. Rebuild the tables from the published samples without running the workloads.

## Three questions to ask about a score

1. **Same questions?** LongMemEval has full and held-out results. BEAM changes questions across lengths, so length alone cannot explain the gap.
2. **How are missing answers scored?** MemLens excludes six questions across all methods. MobileMem-Omni keeps the full set. Both main comparisons score remaining omissions as zero.
3. **Which costs count?** Query tokens cover answering. Include memory construction, tool calls and scoring for an end-to-end estimate.

## How to reproduce an archived run {#reproduce}

The five historical benchmarks use the same revision. From a repository containing that commit, create a separate checkout without disturbing your current branch or edits.

```bash
git worktree add --detach ../reme-benchmarks 02256ff185ab60c0c04fa9a37a33b758ff2ce606
cd ../reme-benchmarks
```

Follow the experiment guide on each page for the environment, dataset and models. Start with the smallest supported run and check inputs, answers and scores. External model calls may incur charges.

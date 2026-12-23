# Benchmarks and papers

You ask when tomorrow’s meeting was rescheduled. The assistant finds last week’s notice in one second and gives you the old time. Three different questions help explain what happened.

- **Is the answer current?** Can it find and use the later notice? Start with [LongMemEval](./benchmarks/longmemeval.md).
- **Does it help at the right time?** Will it notice a conflict with earlier plans and ask? See [π-Bench](./benchmarks/pibench.md).
- **How fast is search?** How long does it take to scan a known collection of notes? See the [Shell report](../../benchmark/performance/README.md).

## Research papers {#papers}

| Paper | Question |
| --- | --- |
| [Remember Me, Refine Me](./papers/reme.md) | What should an agent keep after completing a task? |
| [ExpG](./papers/expg.md) | How can a failed tool call help an agent avoid the same mistake? |
| [HoMe](./papers/home.md) | How can a wrong answer reveal which part of a memory system to change? |

For research citations, use the BibTeX on each paper's page. To cite the software, see the [project README](../../README.md).

## Memory and context benchmarks {#memory-benchmarks}

These [archived experiments](https://github.com/agentscope-ai/ReMe/tree/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark) describe earlier versions of ReMe. Results apply to the stated code, model and dataset. Use the linked revision to reproduce each run.

| Benchmark | Evaluation setup | Historical result |
| --- | --- | --- |
| [LongMemEval](./benchmarks/longmemeval.md) | Same 250 held-out cleaned-s questions before and after HoMe | Accuracy rose from 88.8% to 91.6%, seven more correct answers |
| [BEAM](./benchmarks/beam.md) | 400 questions at 100K history and 700 at 1M | Binary pass rates of 62.0% and 60.9%, respectively |
| [MemLens](./benchmarks/memlens.md) | Qwen3.8-Max, 256K history, 189 questions shared by all methods | Full multimodal history scored 65.61% accuracy and ReMe Image 72.49% |
| [MobileMem-Omni](./benchmarks/mobilemem.md) | Qwen3.8-Max, 1,333 questions, missing answers scored zero | Full multimodal history scored 46.81% accuracy and ReMe Image 60.69% |
| [π-Bench](./benchmarks/pibench.md) | Five simulated user types with implicit needs | Proactivity score (PROC) of 0.580 |

To judge an improvement, compare the same model on the same questions. BEAM uses different questions at each length, so length alone cannot explain the gap. The π-Bench proactivity score does not measure task completion.

## File system performance {#file-system-performance}

The [Shell benchmarks](../../benchmark/performance/README.md) compare script results across Bash, ReMe Local and ReMe SQLite. They also measure the time to read and search small files. The report includes raw samples, environment details and reproduction steps.

## Three questions to ask about a score

1. **Were the questions identical?** One LongMemEval table covers 500 questions and another covers 250 held-out questions. Compare both versions on a shared set.
2. **What happens to missing answers?** The archived MemLens comparison uses a common set of 189 questions. MobileMem-Omni keeps all 1,333 and scores unfinished answers as zero.
3. **What did it cost?** Reading less text for the same accuracy may reduce query costs. Include memory construction, tool calls and evaluation for an end-to-end estimate.

## How to reproduce an archived run {#reproduce}

The five benchmark runners live in an earlier revision. From the ReMe repository root, create a separate directory for that revision while preserving the current branch and edits. Your local history must include the commit.

```bash
git worktree add --detach ../reme-benchmarks 02256ff185ab60c0c04fa9a37a33b758ff2ce606
cd ../reme-benchmarks
```

Follow the experiment guide linked at the end of the selected page for its Python environment, data and models. Try one or two questions to verify loading, answering and scoring before starting a full run. External model calls can incur charges.

To check the Shell table, stay in the current checkout and follow the [report](../../benchmark/performance/README.md) to render the published samples.

# MemLens

You send a ticket with the message “Leaving Friday.” Days later you ask for the platform. If the assistant cannot find the ticket, check storage and retrieval. If it gives the carriage number, inspect how it read the image.

## Why does the table use 189 out of 195 questions?

The [dataset](https://huggingface.co/datasets/xiyuRenBill/MEMLENS) file `agent_subset_195.json` contains 195 questions. In the 256K experiment, provider moderation blocked six questions for some methods. All methods across four models excluded the same six. The other 189 count toward accuracy, with zero credit for missing answers.

The table shows the judge model’s decisions for Qwen3.8-Max.

| Input method | Correct | Accuracy |
| --- | ---: | ---: |
| Full Context Image | 124 / 189 | 65.61% |
| ReMe Text | 100 / 189 | 52.91% |
| ReMe Image | 137 / 189 | 72.49% |

ReMe Image answered 37 more questions correctly than ReMe Text on these 256K histories.

## Does matching text mean the answer is correct?

If the reference is “platform 3,” an answer of “avoid platform 3, go to 5” can still match the normalized substring test (SubEM). F1 measures token overlap. The judge applies the question’s scoring rules. Inspect the original image and answer if the metrics disagree.

## How to try it

From the [archived checkout at `02256ff1`](../research.md#reproduce), follow the [setup guide](#code) for dependencies and models. Set `MEMLENS_DATA` to the dataset and `EXPERIMENT_DIR` to a new output directory. Try one complete scene first.

```bash
python -m benchmark.memlens.run --model qwen3.8-max --context-length 256k --limit-scenes 1
```

Check `memory_complete` in `status.json` and inspect `diagnostics/` for failed requests. For a full run, remove `--limit-scenes 1` and use a fresh output directory. Exclude the same six questions listed in the [evaluation notes](#code) when comparing results.

## Code references {#code}

- [Experiment guide](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/memlens/README.md)
- [config.yaml](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/memlens/config.yaml)
- Run the benchmark · [run.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/memlens/run.py)
- Inspect run artifacts · [artifacts.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/memlens/artifacts.py)
- Check judging protocol · [protocol.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/memlens-judge/src/judge_memlens/protocol.py)
- Check sample coverage · [evaluation.md](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/memlens/docs/en/evaluation.md)

[MobileMem-Omni](../benchmarks/mobilemem.md) · [Overview](../research.md)

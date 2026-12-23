# MemLens

You sent a ticket image with the message “Leaving Friday.” Days later you ask which platform to go to. The assistant must find the ticket and read the platform number.

This illustration separates a retrieval failure from a reading error. A missing ticket points to storage or search. Confusing the carriage number with the platform calls for inspecting the image and answer.

## Why does the table use 189 out of 195 questions?

The selected [dataset](https://huggingface.co/datasets/xiyuRenBill/MEMLENS) subset has 195 questions. Provider moderation blocked six under some methods in the archived 256K experiment. All methods across all four models excluded those same six.

These three rows use Qwen3.8-Max. The last column is the share marked correct by the judge model.

| Input method | Correct | Accuracy |
| --- | ---: | ---: |
| Full Context Image | 124 / 189 | 65.61% |
| ReMe Text | 100 / 189 | 52.91% |
| ReMe Image | 137 / 189 | 72.49% |

ReMe Image answered 37 more questions correctly than ReMe Text in this comparison. The 128K setting uses different histories and needs its own run.

## Does matching text mean the answer is correct?

Suppose the reference says “platform 3” and the answer says “avoid platform 3, go to 5.” SubEM checks for a normalized substring and may match. F1 measures token overlap. The judge follows the question’s scoring rules. Inspect the image and answer when the signals disagree.

## How to try it

Run from the [historical checkout](../research.md#reproduce) after following the [setup guide](#code) for dependencies and models. Set `MEMLENS_DATA` to the dataset and `EXPERIMENT_DIR` to a fresh output directory. This selects the table’s 256K setting.

```bash
python -m benchmark.memlens.run --model qwen3.8-max --context-length 256k
```

For missing answers, check `memory_complete` in `status.json` and the request records in `diagnostics/`. Match excluded IDs against the report below before comparing with this table.

## Code references {#code}

The links below use historical revision `02256ff1`.

- [Experiment guide](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/memlens/README.md)
- Run the benchmark · [run.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/memlens/run.py)
- Inspect run artifacts · [artifacts.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/memlens/artifacts.py)
- Check judging protocol · [protocol.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/memlens-judge/src/judge_memlens/protocol.py)
- Check sample coverage · [evaluation.md](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/memlens/docs/en/evaluation.md)

[MobileMem-Omni](../benchmarks/mobilemem.md) · [Overview](../research.md)

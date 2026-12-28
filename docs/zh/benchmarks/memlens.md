# MemLens

你发过一张车票，只写了“周五出发”。几天后问“去几号站台”，助手要先找到车票，再从图中读出站台号。找不到图就查存储和检索，答成车厢号就检查读图过程。

## 为什么有 195 题，表里却只算 189 题？

[数据集](https://huggingface.co/datasets/xiyuRenBill/MEMLENS)的 `agent_subset_195.json` 包含 195 题。256K 历史实验中，部分方法有 6 题触发服务商的内容审核，四个模型的所有方法统一排除这 6 题。其余 189 题都计入分母，未完成按零分算。

下表是评分模型对 Qwen3.8-Max 回答的判分。

| 给助手的材料 | 答对题数 | 准确率 |
| --- | ---: | ---: |
| 完整图文历史 | 124 / 189 | 65.61% |
| ReMe Text | 100 / 189 | 52.91% |
| ReMe Image | 137 / 189 | 72.49% |

ReMe Image 比 ReMe Text 多答对 37 题。这组结果只适用于 256K 历史。

## 答案里的字对了，意思就对了吗？

标准答案是“3 号站台”，助手却说“别去 3 号站台，去 5 号”。SubEM 检查规范化后的答案子串，可能命中。F1 衡量用词重叠程度。评分模型按题目要求判断含义。指标不一致时，回看原图和回答。

## 怎样试跑？

在[历史版本 `02256ff1`](../research.md#reproduce) 根目录按[实验说明](#code)准备环境和模型。将 `MEMLENS_DATA` 指向数据集，`EXPERIMENT_DIR` 指向新的结果目录。先用一个场景检查完整流程。

```bash
python -m benchmark.memlens.run --model qwen3.8-max --context-length 256k --limit-scenes 1
```

检查 `status.json` 的 `memory_complete`，请求失败时查看 `diagnostics/`。跑全量前去掉 `--limit-scenes 1`，换一个结果目录。复核表格时按[评测记录](#code)排除同样的 6 题。

## 参考代码 {#code}

- [实验说明](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/memlens/README_ZH.md)
- [config.yaml](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/memlens/config.yaml)
- 运行评测 · [run.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/memlens/run.py)
- 查看中间结果 · [artifacts.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/memlens/artifacts.py)
- 核对评分规则 · [protocol.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/memlens-judge/src/judge_memlens/protocol.py)
- 核对样本范围 · [evaluation.md](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/memlens/docs/zh/evaluation.md)

[MobileMem-Omni](../benchmarks/mobilemem.md) · [回到总览](../research.md)

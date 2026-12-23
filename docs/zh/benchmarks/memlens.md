# MemLens

你给助手发过一张车票，消息里只写了“周五出发”。过了几天你问“我去几号站台？”助手得先找回那张票，再看清站台号。

拿这个例子排查错误很方便。没找到车票，就查记忆和搜索。找到了票却把车厢号当成站台号，就看助手读图时拿到了什么。

## 为什么有 195 题，表里却只算 189 题？

[数据集](https://huggingface.co/datasets/xiyuRenBill/MEMLENS)里选定的子集有 195 题。历史 256K 实验中，有 6 题在部分方法下触发了服务商的内容审核。为了让大家答同一套题，四个模型的所有方法都去掉了这 6 题。

下面只摘出 Qwen3.8-Max 的三种做法。最后一列是评分模型判对的比例。

| 给助手的材料 | 答对题数 | 准确率 |
| --- | ---: | ---: |
| 完整图文历史 | 124 / 189 | 65.61% |
| ReMe Text | 100 / 189 | 52.91% |
| ReMe Image | 137 / 189 | 72.49% |

保留图片的 ReMe 在这组题里比文字版多答对 37 题。换成 128K 历史要重新跑，不能直接沿用这张表。

## 答案里的字对了，意思就对了吗？

假设标准答案是“3 号站台”，助手回答“别去 3 号站台，去 5 号”。SubEM 查标准答案有没有出现在回答中，这里可能命中。F1 看两边用词重叠多少。评分模型还会按题目要求判断意思。遇到不同指标给出相反信号，最好打开原图和回答核对。

## 怎样试跑？

从[历史版本](../research.md#reproduce)的根目录运行。按[实验说明](#code)装好依赖、配置模型。 先把 `MEMLENS_DATA` 指向数据集，`EXPERIMENT_DIR` 指向新的结果目录。下面选的是表里的 256K 历史。

```bash
python -m benchmark.memlens.run --model qwen3.8-max --context-length 256k
```

如果某题没出答案，先看 `status.json` 里的 `memory_complete`，确认历史是否处理完，再查 `diagnostics/` 中的请求记录。复查上表还要按下方报告核对排除的题号。

## 参考代码 {#code}

以下代码来自历史版本 `02256ff1`。

- [实验说明](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/memlens/README_ZH.md)
- 运行评测 · [run.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/memlens/run.py)
- 查看中间结果 · [artifacts.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/memlens/artifacts.py)
- 核对评分规则 · [protocol.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/memlens-judge/src/judge_memlens/protocol.py)
- 核对样本范围 · [evaluation.md](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/memlens/docs/zh/evaluation.md)

[MobileMem-Omni](../benchmarks/mobilemem.md) · [回到总览](../research.md)

# BEAM

项目原定周五发布，后来改到周一，最后因为测试失败而暂缓。问“现在定在哪天发布”，正确答案是“暂缓，新日期未定”。只搜两个日期，就可能漏掉真正改变结论的消息。

## 100K 和 1M 是什么意思？

100K 和 1M 分别表示约十万和一百万个 token 的对话历史。每段对话按时间分批写入独立工作区，同一段历史可以有多道题。

| 历史长度 | 对话数 | 题数 | 分级平均分 | 二元通过率 | 每题平均查询 token 数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100K | 20 | 400 | 0.661 | 62.0% | 65.0K |
| 1M | 35 | 700 | 0.650 | 60.9% | 101.8K |

同一批回答有两种评分。以 1M 为例，分级平均分 0.650 允许部分得分，二元通过率 60.9% 只统计通过的题。两档对话和题目不同，分差不能单独归因于长度。

## 复现前先看配置里的两个长度

在[历史版本 `02256ff1`](../research.md#reproduce) 根目录按[实验说明](#code)准备环境和模型。将 `dataset.beam_root` 指向数据集。普通评测的 `dataset.chat_size` 默认为 `1M`。试跑时把 `dataset.num_items` 设为 `1`，只读取一段对话。

```bash
python benchmark/beam/run.py --config benchmark/beam/config.yaml
```

[HoMe](../papers/home.md) 的跨长度实验用 100K 优化，再用 1M 的 700 题评测，分级平均分为 0.704，每题查询平均用 60.4K 个 token。

两份 HoMe 配置默认都选 `100K`。复现时保持 `config_home.yaml` 不变，在 `config_home_eval.yaml` 把 `benchmark.variant` 改为 `1M`，使用新的 `test_workspace`，再核对实际加载的 35 个 `case_ids`。

## 参考代码 {#code}

- [实验说明](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/beam/README_ZH.md)
- [config.yaml](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/beam/config.yaml)
- 运行评测 · [run.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/beam/run.py)
- 选择优化用题 · [config_home.yaml](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/beam/config_home.yaml)
- 选择评测用题 · [config_home_eval.yaml](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/beam/config_home_eval.yaml)
- 给答案打分 · [llm_judge.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/beam-judge/src/judge_beam/llm_judge.py)

[HoMe](../papers/home.md) · [回到总览](../research.md)

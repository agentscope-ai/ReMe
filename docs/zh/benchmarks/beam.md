# BEAM

一个项目聊了几个月。第一次会议说周五发布，第二次改到下周一，后来测试没通过，团队又决定暂缓。现在问“我们最后定在哪天发布？”一个靠谱的回答是“后来暂缓了，还没定新日期”。

这道示例题难在最后一条消息里压根没有日期。只搜“周五”和“周一”，很容易错过真正改变结论的那句话。

## 100K 和 1M 是什么意思？

它们表示对话历史的长度档位。K 是千，M 是百万，单位是模型处理文本的 token。一段对话可以出很多道题，比如先发生了什么、哪项要求被撤销了、现有证据够不够下结论。

历史评测把同一段对话分批写入一个工作区，再让助手查资料回答。下面两列分数来自同一批回答。分级评分允许部分得分，二元评分只看过没过。

| 历史长度 | 对话数 | 题数 | 分级平均分 | 二元通过率 | 每题平均查询用量 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100K | 20 | 400 | 0.661 | 62.0% | 65.0K |
| 1M | 35 | 700 | 0.650 | 60.9% | 101.8K |

例如 1M 的 0.650 表示按评分细则平均拿到的分数。想知道多少题被判通过，就看 60.9%。两行用的对话和题数也不同，分数差距不能全算到长度上。

## 复现前先看配置里的两个长度

从[历史版本](../research.md#reproduce)的根目录运行。按[实验说明](#code)装好依赖、配置模型。 确认 `dataset.beam_root` 指向数据集。默认读 1M，第一次可以把 `dataset.num_items` 设为 `1`，只跑一段对话。

```bash
python benchmark/beam/run.py --config benchmark/beam/config.yaml
```

普通评测看 `dataset.chat_size`。另一个 [HoMe](../papers/home.md) 实验用 100K 找改法，换到 1M 的 700 道题上评测，报告得分 0.704，每题查询平均 60.4K token。

历史代码里，优化和评测配置默认都可能选中 100K 的全部对话。复现跨长度实验时，要检查 `config_home_eval.yaml` 的 `variant` 和实际加载的 `case_ids`，确认评测读到的是 1M。

## 参考代码 {#code}

以下代码来自历史版本 `02256ff1`。

- [实验说明](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/beam/README_ZH.md)
- 运行评测 · [run.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/beam/run.py)
- 选择优化用题 · [config_home.yaml](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/beam/config_home.yaml)
- 选择评测用题 · [config_home_eval.yaml](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/beam/config_home_eval.yaml)
- 给答案打分 · [llm_judge.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/beam-judge/src/judge_beam/llm_judge.py)

[HoMe](../papers/home.md) · [回到总览](../research.md)

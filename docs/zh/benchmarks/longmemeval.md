# LongMemEval

三月用户说“寄到杭州”，六月又说“搬到苏州了，以后寄新家”。七月问“现在寄哪儿”，答案是苏州。问“三月寄到哪儿”，答案仍是杭州。LongMemEval 检查助手能否跨会话找到相关记录，并用对时间。

## 一道题怎么判对错？

每题用独立工作区，按时间顺序写入历史会话。助手检索记忆后作答，评分模型对照参考答案判定对错。准确率等于答对题数除以总题数。

## 为什么会看到三个分数？

[历史报告](#code)中，cleaned-s 全部 500 题的准确率为 **89.4%**。HoMe 实验用第 1–5 组的 250 题优化，其余 250 题留作评测。下面两行才能直接比较。

| 同样的 250 题 | 答对 | 准确率 | 每题平均查询 token 数 |
| --- | ---: | ---: | ---: |
| 原来的 ReMe | 222 | 88.8% | 43.9K |
| [HoMe](../papers/home.md) 改进后 | 229 | 91.6% | 17.9K |

优化后多答对 7 题，准确率提高 2.8 个百分点。每题查询平均少用约 26,000 个 token，未计入整理历史的开销。

## 自己跑时先查哪一步？

在[历史版本 `02256ff1`](../research.md#reproduce) 根目录按[实验说明](#code)准备环境和模型。让 `dataset.path` 指向 [cleaned-s 数据](https://huggingface.co/datasets/agentscope-ai/ReMe_longmemeval_clean_s_v2)。`dataset.num_items` 默认为 `500`，试跑时先改为 `1`。

```bash
python benchmark/longmemeval/run.py --config benchmark/longmemeval/config.yaml
```

上面运行普通评测。答错时依次核对历史写入、检索和回答。复现 HoMe 对照需另跑 `run_home_eval.py`，提供优化后的提交号，确认 `exclude_training_cases: true`，检查评测题号与优化用题没有重叠。

## 参考代码 {#code}

- [实验说明](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/longmemeval/README_ZH.md)
- [config.yaml](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/longmemeval/config.yaml)
- 运行评测 · [run.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/longmemeval/run.py)
- 检索证据 · [search_v2.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/lme/src/reme_lme/search_v2.py)
- 给答案打分 · [llm_judge.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/lme-judge/src/judge_lme/llm_judge.py)
- 核对测试集 · [config_home_eval.yaml](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/longmemeval/config_home_eval.yaml)

[HoMe](../papers/home.md) · [回到总览](../research.md)

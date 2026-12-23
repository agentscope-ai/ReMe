# LongMemEval

三月，用户说“把快递寄到杭州”。六月，他说“我搬到苏州了，以后寄新家”。七月再问“快递该寄哪儿”，助手应该答苏州。可要是问“三月寄到了哪儿”，就得回到杭州那条记录。

这个例子说明了 LongMemEval 在测什么。助手既要能找到以前的对话，也要分清用户问的是哪段时间。

## 一道题怎么判对错？

1. 给这道题单独准备一个工作区，按时间顺序放入过去几次对话。下一题重新开始，避免拿到别人的记忆。
2. 让助手查记忆、找原文，再回答问题。比如同时查到了杭州和苏州，就得看“以后”指的是哪一天以后。
3. 评分模型拿着参考答案判断对错。答对的题数除以总题数，就是准确率。

## 为什么会看到三个分数？

[历史实验报告](#code)里，cleaned-s 全部 500 题的准确率是 **89.4%**。另一个实验把题分成两半，前 250 题用来找改进办法，另外 250 题留到最后再考。下面两行只看留出的那一半。

| 同样的 250 题 | 答对 | 准确率 | 每题平均查询用量 |
| --- | ---: | ---: | ---: |
| 原来的 ReMe | 222 | 88.8% | 43.9K |
| [HoMe](../papers/home.md) 改进后 | 229 | 91.6% | 17.9K |

同一套题多答对了 7 道。每题查询时，模型平均少处理约 26,000 个 token。这里没有算提前整理历史的成本。直接拿 91.6% 减去 89.4% 会混进题目差异。

## 自己跑时先查哪一步？

从[历史版本](../research.md#reproduce)的根目录运行。按[实验说明](#code)装好依赖、配置模型。 先把 [cleaned-s 数据](https://huggingface.co/datasets/agentscope-ai/ReMe_longmemeval_clean_s_v2)放到配置文件里指定的位置。默认会跑 500 题，第一次可以把 `dataset.num_items` 改成 `1`。

```bash
python benchmark/longmemeval/run.py --config benchmark/longmemeval/config.yaml
```

这是普通评测入口。答错时，先查原始对话有没有写进去，再看检索结果和最终答案。要复现上面的 HoMe 对照，还需按实验说明运行 `run_home_eval.py`，核对测试题号与优化用题没有重叠。

## 参考代码 {#code}

以下代码来自历史版本 `02256ff1`。

- [实验说明](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/longmemeval/README_ZH.md)
- 运行评测 · [run.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/longmemeval/run.py)
- 检索证据 · [search_v2.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/lme/src/reme_lme/search_v2.py)
- 给答案打分 · [llm_judge.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/lme-judge/src/judge_lme/llm_judge.py)
- 核对测试集 · [config_home_eval.yaml](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/longmemeval/config_home_eval.yaml)

[HoMe](../papers/home.md) · [回到总览](../research.md)

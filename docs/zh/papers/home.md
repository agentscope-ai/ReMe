# HoMe

用户先说“我住杭州”，后来告诉助手“我搬到苏州了”。助手今天还答杭州。该改哪儿？

| 查到的现象 | 先检查哪里 |
| --- | --- |
| 搬家那次对话根本没记下来 | 哪些消息会被保存 |
| 两座城市都记了，搜索只找到杭州 | 搜索范围和排序 |
| 两条记录都给了模型，它仍选了旧地址 | 如何判断时间和新旧信息 |

论文把控制记忆写入、维护、检索和作答的代码、提示词及配置统称为 **Harness**。[接入新 Harness](../plugins/harness_connector.md) 用同一个词指产生日志的客户端。

## HoMe 怎么找改进办法？

1. **查错。** 保留每次会话后的记忆版本和答题记录，定位多道错题是否出在同一步。
2. **试改。** 可以从任何已测版本继续改。先筛选候选方案，比如给当前住址加标记，再用少量题检查能否跑通。
3. **复核。** 既问“现在住哪儿”，也问“去年住哪儿”。用未参与优化的题验证，避免新地址覆盖历史答案。

## 答对了多少？每次要读多少内容？

在 [LongMemEval](../benchmarks/longmemeval.md) 同一组 250 道留出题上，答对题数从 222 道增至 229 道。作答阶段每题平均用量从 4.39 万降至 1.79 万个 token，未计入整理记忆和筛选方案的开销。

## 原文与引用

[HoMe: Toward Practical Harness Optimization of Memory Systems for Personal Assistants](https://arxiv.org/abs/2611.34624) · [BibTeX](https://arxiv.org/bibtex/2611.34624)

## 参考代码

历史实现 `02256ff1`，实验设置见原文。

- [实验说明](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/home/README.md)
- 准备实验 · [prepare.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/home/examples/prepare.py)
- 诊断错误 · [diagnostic.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/home/src/reme_home/agent/diagnostic.py)
- 筛选改动 · [candidate_gate.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/home/src/reme_home/agent/candidate_gate.py)

[BEAM](../benchmarks/beam.md) · [回到总览](../research.md)

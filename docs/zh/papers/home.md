# HoMe

用户先说“我住杭州”，后来告诉助手“我搬到苏州了”。助手今天还答杭州。该改哪儿？

| 查到的现象 | 先检查哪里 |
| --- | --- |
| 搬家那次对话根本没记下来 | 哪些消息会被保存 |
| 两座城市都记了，搜索只找到杭州 | 搜索范围和排序 |
| 两条记录都给了模型，它仍选了旧地址 | 如何判断时间和新旧信息 |

论文把控制这些步骤的代码、提示词和配置合在一起叫 **Harness**。这里用这个词指记忆系统的整套处理流程。[接入新 Harness](../plugins/harness_connector.md) 那篇讲的是产生会话日志的客户端。

## HoMe 怎么找改进办法？

先在原来的系统上跑一遍题，留住每次会话结束时的记忆和答题过程。这样能回到出错的那一步，看几道错题是否有同一个原因。

接着提出几个改法。比如一个改法让搜索优先找最近的记录，另一个保留历史地址，额外标记现在的住址。先拿少量题检查改动能不能跑通，再扩大范围。后面的尝试可以从之前任何一个测过的版本继续。

还要反过来问“去年住在哪儿”。如果只会答最新的城市，旧问题就答错了。最后留出没参与修改的题，看看改法换一批问题还管不管用。

## 答对了多少？每次要读多少内容？

[LongMemEval 的历史对照](../benchmarks/longmemeval.md)用同一组 250 道留出题比较。原版答对 222 道，优化后答对 229 道。每题查询平均用了 43.9K 和 17.9K 个 token。token 是模型处理文字时使用的小单位，K 表示千。

这个数字只算查询。跑实验、构建记忆和试验改法也要花钱。对话长度变化时的结果见 [BEAM](../benchmarks/beam.md)。

## 原文与引用

[HoMe: Toward Practical Harness Optimization of Memory Systems for Personal Assistants](https://arxiv.org/abs/2611.34624) · [BibTeX](https://arxiv.org/bibtex/2611.34624)

## 参考代码

以下代码来自历史版本 `02256ff1`。代码用来帮助理解方法，复现论文时还需核对原文的实验设置。

- [实验说明](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/home/README.md)
- 准备实验 · [prepare.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/home/examples/prepare.py)
- 诊断错误 · [diagnostic.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/home/src/reme_home/agent/diagnostic.py)
- 筛选改动 · [candidate_gate.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/home/src/reme_home/agent/candidate_gate.py)

[LongMemEval](../benchmarks/longmemeval.md) · [BEAM](../benchmarks/beam.md) · [回到总览](../research.md)

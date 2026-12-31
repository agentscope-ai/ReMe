# Remember Me, Refine Me

邮件请求超时后，助手立即重发，收件人却收到了两封。下次可以先按消息编号查投递记录，确认未投递后再重试。论文将这种能用于后续任务的做法称为**过程记忆**。

## 一条经验是怎么来的？

以邮件为例，论文的方法可以分成三步。

| 步骤 | 邮件示例 |
| --- | --- |
| 提炼经验 | 对比直接重发和先查记录的结果，找出避免重复投递的关键步骤。 |
| 按场景复用 | 换服务后，改用新服务的查询方式。无法查询时，说明投递状态未知。 |
| 根据效果修订 | 查看后续任务的结果，保留有效做法，删掉过时的接口说明。 |

## 怎么判断经验真的帮上忙了？

换一个服务再试两种情况。超时时，助手应先查证。服务明确拒收时，助手应根据拒收原因处理。两次都回答“不要重发”，说明它没有学会区分情况。

邮件是示例。论文在 BFCL-V3 上评测工具调用，在 AppWorld 上评测任务执行。作者报告，在其测试设置下，使用 ReMe 的 Qwen3-8B 可以超过未使用记忆的 Qwen3-14B。

## 原文与引用

[Remember Me, Refine Me: A Dynamic Procedural Memory Framework for Experience-Driven Agent Evolution](https://aclanthology.org/2026.findings-acl.829/) · [BibTeX](https://aclanthology.org/2026.findings-acl.829.bib)

如果问题集中在一个工具怎么用，接着读 [ExpG](./expg.md)。

## 参考代码 {#code}

想在当前代码中试验“保留一次重试”这条规则，可从[项目任务模板](../manage_agent.md#task)入手。下面的向量检索示例取自论文时期的代码。

历史实现 `20b37414`，实验设置见原文。

- 提炼经验 · [procedural_summarizer.py](https://github.com/agentscope-ai/ReMe/blob/20b37414cbb0e0dde9a38d08f2aa59edc5af0515/reme/memory/vector_based/procedural/procedural_summarizer.py)
- 找回经验 · [procedural_retriever.py](https://github.com/agentscope-ai/ReMe/blob/20b37414cbb0e0dde9a38d08f2aa59edc5af0515/reme/memory/vector_based/procedural/procedural_retriever.py)
- 运行 AppWorld 示例 · [run_appworld.py](https://github.com/agentscope-ai/ReMe/blob/20b37414cbb0e0dde9a38d08f2aa59edc5af0515/benchmark/appworld/run_appworld.py)

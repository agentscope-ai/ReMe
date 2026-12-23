# Remember Me, Refine Me

上次发邮件，客户端等了半天才报超时。助手马上重发，收件人却收到了两封。下次再遇到超时，助手该记住什么？

记住“42 号邮件发了两次”，只能解释上次的事故。记住“超时后先用消息编号查投递记录，确认没有发出再重试”，就能帮到下一封邮件。论文把这类“遇到什么情况，应该怎么做”的经验叫作**过程记忆**。

## 一条经验是怎么来的？

用发邮件这个例子，看论文里的三个步骤。

| 步骤 | 助手做什么 |
| --- | --- |
| 从结果里找原因 | 对比两次操作。一次直接重发，出了重复邮件。另一次先查记录，发现邮件已经被接收。差别在于有没有先核实。 |
| 下次按情况使用 | 新任务换了邮件服务，就找新服务提供的查询方式。没有查询接口时，先说明状态不确定。 |
| 再看它管不管用 | 观察这条建议后来有没有帮上忙。保留有效做法，把只适用于旧接口的步骤改掉或移除。 |

## 怎么判断经验真的帮上忙了？

把邮件编号、收件人和服务都换掉，再给助手一次超时。看它能否主动查证。还要试一个相反的情况，服务已经明确拒绝了请求。若助手一律回答“不要重发”，它只记住了一句口号。

论文在 BFCL-V3 和 AppWorld 上做了实验。前者考工具调用，后者要在应用里办完一件事。作者报告，在论文的测试设置下，带 ReMe 的 Qwen3-8B 可以超过没有这套记忆的 Qwen3-14B。换模型或任务后，需要重新比较。上面的邮件故事只是帮助理解方法的例子。

## 原文与引用

[Remember Me, Refine Me: A Dynamic Procedural Memory Framework for Experience-Driven Agent Evolution](https://aclanthology.org/2026.findings-acl.829/) · [BibTeX](https://aclanthology.org/2026.findings-acl.829.bib)

如果问题集中在一个工具怎么用，接着读 [ExpG](./expg.md)。

## 参考代码

以下代码来自历史版本 `20b37414`。代码用来帮助理解方法，复现论文时还需核对原文的实验设置。

- 提炼经验 · [procedural_summarizer.py](https://github.com/agentscope-ai/ReMe/blob/20b37414cbb0e0dde9a38d08f2aa59edc5af0515/reme/memory/vector_based/procedural/procedural_summarizer.py)
- 找回经验 · [procedural_retriever.py](https://github.com/agentscope-ai/ReMe/blob/20b37414cbb0e0dde9a38d08f2aa59edc5af0515/reme/memory/vector_based/procedural/procedural_retriever.py)
- 运行 AppWorld 示例 · [run_appworld.py](https://github.com/agentscope-ai/ReMe/blob/20b37414cbb0e0dde9a38d08f2aa59edc5af0515/benchmark/appworld/run_appworld.py)

[回到总览](../research.md)

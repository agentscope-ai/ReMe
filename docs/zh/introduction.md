# 认识 ReMe

ReMe 是开源的 AI 记忆工具，让不同助手共享可编辑的 Markdown 笔记。昨天你和 Codex 排查重复邮件，今天换 Claude Code 接手，它也能查到昨天的决定和原始证据。

<a id="开始使用-reme"></a>
[安装 ReMe](./installation.md) 后，选一件你想试的事。

- [体验记忆](./quick_start.md)　用两份笔记排查重复邮件，写下决定，再查回项目摘要。无需模型。
- [接入你的 Agent](./quick_start_agent.md)　让助手记下发布约定，换个会话或客户端读回原文。
- [体验上下文](./quick_start_context.md)　给同一段对话补充新证据，观察摘要里的决定如何变化。

前两篇可以共用一个文件服务。第三篇会把选中的对话发给你配置的模型，启动前请确认允许采集哪些日志。

![助手直接读写工作区里的笔记，Context Agent 根据获准读取的对话更新摘要](../figure/reme-overview-animated.svg)

## 笔记、摘要和索引各有什么用？

文件工作区里可以同时保留原始证据和当前结论。用邮件项目举例。

| 手里的线索 | 该读什么 | 能回答什么 |
| --- | --- | --- |
| 知道路径 | 用 `shell` 读 `project/mailer/tue.md` | 服务端何时收到邮件？ |
| 只记得一个词 | 用 `search` 搜索 `accepted` | 哪份笔记提到了接收时间？ |
| 需要接手项目 | 用 `list_context` 查 `mailer` | 团队目前决定怎么重试？ |

`list_context` 读取已保存的 `SUMMARY.md`。刚建好笔记时，搜索可以有结果，摘要列表仍可能为空。你可以[手写摘要并链接证据](./quick_start.md#summary)，也可以让 [Context Agent](./context_agent.md) 根据新证据更新它。查询已有摘要无需调用模型。

首次采集默认从已有日志末尾开始。需要整理旧对话时，先看[导入历史记录](./connector.md#history)。

已有工作区可以按[任务查手册](./guide.md)。要跟踪一次请求，读[设计与架构](./architecture.md)。要接入自己的程序，先选[开发路线](./developers.md)。

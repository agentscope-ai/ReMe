# ReMe 能帮你做什么？

一个会话查清了故障，另一个会话负责修复。怎样让接手的 Agent 找到已经查过的证据？ReMe 让它们使用同一份有路径、有权限边界的记忆。

![Agent 可以直接读写文件，也可以查询 Context Agent 在同一个 ReMe 文件系统里整理的记忆。](../figure/reme-overview-animated.svg)

## 选择你的起点

- **让现有 Agent 自己读写。** 用 [File System](./file_system.md) 存 Markdown。Agent 通过 Skill 和 CLI 或 MCP 搜索、编辑、批量处理。工作区可以独立运行，无需模型。
- **让 ReMe 持续整理。** 开启 [Context Agent](./context_agent.md) 后，允许采集的会话增量进入 Inbox。整理结果可按会话、项目和全局查询。先核对数据范围和模型配置。
- **贡献更多能力。** [插件](./plugins/index.md)可以引入新的会话格式或新的领域判断。

第一次使用建议先做[两份笔记的交接实验](./quick_start.md)。要了解设计取舍，读 [ReMe 设计博客](./blog/reme5.md)。

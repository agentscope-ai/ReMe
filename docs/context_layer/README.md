# ReMe Context Layer 重构方案

## 背景

ReMe 从以 Memory Layer 为主线，扩展为管理用户上下文的 Context Layer。它持续接入 Claude Code、Codex、截图和外部事件，过滤无效信息、提炼重要信息，以用户拥有的文件保存和更新上下文，并支持跨平台集中管理。

Proactive 是主要应用场景：服务持续运行，事件到达或时间到期时处理，必要时主动提醒用户。通过去重、批处理、限定检索范围和复用已读内容，减少重复工作，追求更低成本与及时响应。

原 Proactive Runtime 统一改称 Context Agent，覆盖自动记录、长期记忆整理、项目跟进和研究任务。Chat Agent 的角色保持不变；Remy 作为展示这些能力的 POC Demo。

以下是基于 2026-12-09 当前工作区整理的目标方案，尚未实施。技能、工具、命名、配置和文件布局的改动分别在六个维度中说明。

## 大纲

| 维度 | 文档 | 内容 |
| --- | --- | --- |
| Skill | [skill.md](./skill.md) | 记录、整理、提醒、Todo、调度和管理技能的职责与组合 |
| Tool | [tool.md](./tool.md) | 每个工具两张表：完整参数、系统注入、必填与含义，以及逐场景调用例子 |
| Context | [context.md](./context.md) | 系统定位、Agent 分工、本轮输入、目录范围和提交过程 |
| Code | [code.md](./code.md) | 两个 proactive 目录的 Component / workflow Step 分工、生命周期、实施与验收 |
| Config | [config.md](./config.md) | 在 reme/config/proactive.yaml 内配置组件、Jobs、四类预设与工具授权 |
| Workspace | [workspace.md](./workspace.md) | 文件目录、存储格式、读写归属和恢复规则 |

<h1 align="center">
  <img src="docs/figure/reme_logo.svg" width="38%" alt="ReMe" style="margin-inline: auto">
</h1>

<p align="center" class="reme-badges">
  <a href="https://pypi.org/project/reme-ai/"><img src="https://img.shields.io/badge/python-3.11+-blue" alt="Python Version"></a>
  <a href="https://pypi.org/project/reme-ai/"><img src="https://img.shields.io/pypi/v/reme-ai.svg?logo=pypi" alt="PyPI Version"></a>
  <a href="https://pepy.tech/project/reme-ai/"><img src="https://img.shields.io/pypi/dm/reme-ai" alt="PyPI Downloads"></a>
  <a href="https://github.com/agentscope-ai/ReMe"><img src="https://img.shields.io/github/commit-activity/m/agentscope-ai/ReMe?style=flat-square" alt="GitHub commit activity"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-black" alt="License"></a>
  <a href="https://reme.agentscope.io/zh/"><img src="https://img.shields.io/badge/docs-ReMe-blue" alt="文档"></a>
  <a href="./README.md"><img src="https://img.shields.io/badge/English-Click-yellow" alt="English"></a>
  <a href="./README_ZH.md"><img src="https://img.shields.io/badge/简体中文-点击查看-orange" alt="简体中文"></a>
  <a href="https://github.com/agentscope-ai/ReMe"><img src="https://img.shields.io/github/stars/agentscope-ai/ReMe?style=social" alt="GitHub Stars"></a>
  <a href="https://deepwiki.com/agentscope-ai/ReMe"><img src="https://img.shields.io/badge/DeepWiki-Ask_Devin-navy.svg" alt="DeepWiki"></a>
</p>

<p align="center" class="reme-badges">
  <a href="https://trendshift.io/repositories/20528"><img src="https://trendshift.io/api/badge/repositories/20528" alt="ReMe · GitHub Trending (Trendshift)" width="250" height="55"></a>
</p>

<p align="center">
  <strong>面向 AI Agent 的本地优先记忆文件系统与统一上下文层。</strong>
</p>

## ReMe 是什么？

ReMe 是一个开源、本地优先的 AI Agent 记忆系统，由**记忆文件系统（Memory File System）**和**统一上下文层（Unified Context Layer）**构成。

记忆文件系统让 Agent 用熟悉的 Shell 命令和 Python 读写、整理 Markdown 记忆文件。开启统一上下文层后，ReMe 会持续将授权的会话整理为共享记忆，让不同 Agent 跨会话延续工作、共享上下文，并通过个人助手主动提醒你值得关注的变化。

<img src="docs/figure/reme-overview-animated.svg" width="100%" alt="Agent 可以通过 CLI 或 MCP 直接读写文件。开启 Context Layer 后，Context Agent 会把会话日志整理成共享记忆，保存在同一个 ReMe 文件系统里。">

## 为什么用 ReMe？

- **统一的集中式上下文层。** 不同 Agent 共享会话进展、项目决策和长期偏好，换个会话也能接着做。遇到需要你决策的重要变化时，ReMe 可以把提醒和依据写入统一收件箱，由个人助手通知你。→ [跨会话上下文](https://reme.agentscope.io/zh/context) · [主动提醒](https://reme.agentscope.io/zh/reminder)
- **Agent 熟悉的文件系统。** Agent 可以用 Linux 风格的 Shell 命令和管道定位原文，也能用 Python CodeAct 自定义处理逻辑，在一次沙箱调用中完成跨文件检索、去重和写回。→ [Shell](https://reme.agentscope.io/zh/shell) · [Python CodeAct](https://reme.agentscope.io/zh/python)
- **Memory as File, File as Memory。** Markdown 正文保存记忆，YAML frontmatter 记录摘要和标签。BM25 索引、标签索引和链接图都能从文件重建。搜索结果能定位到笔记原文，交接记录还能追溯到对应的会话片段。→ [记忆检索](https://reme.agentscope.io/zh/memory_search) · [会话采集](https://reme.agentscope.io/zh/connector)

## 📰 最新动态

- [2026.12] - **`NEW`** **[ReMe5 正式发布](https://reme.agentscope.io/zh/blog/reme5)** —— 面向 AI Agent 的本地优先记忆文件系统与统一上下文层。

## 🚀 快速开始

### 安装

需要 Python 3.11+。

**从 pip 安装**

```bash
pip install "reme-ai[core]"
```

**从源码安装**（需要 [Rust](https://rustup.rs/) 1.100.1）

```bash
git clone https://github.com/agentscope-ai/ReMe.git
cd ReMe
pip install ./rust -e ".[core]"
```

### 启动 ReMe 服务

ReMe 默认监听 Codex 和 Claude Code 会话，并将选中的内容发给模型。先[配置模型和日志来源](https://reme.agentscope.io/zh/configuration)，再在第一个终端启动服务并保持运行。

```bash
reme start

# 自定义监听地址、端口和工作区
# reme start service.host=127.0.0.1 service.port=2444 workspace_dir=./.reme-demo
```

### 5 分钟 ReMe Demo

在第二个终端激活同一个 Python 环境。ReMe CLI 默认连接 `127.0.0.1:2333`。使用上面的自定义配置时，给每条命令加上 `host=127.0.0.1 port=2444`。

**`reme shell` 写入并查找待办事项**

请使用空工作区，示例会覆盖 `project/` 下的 `mon.md` 和 `tue.md`。

```bash
reme shell <<'SH'
echo 'TODO trace mail 42' > remefs://project/mon.md
echo 'TODO trace mail 42' > remefs://project/tue.md
echo 'TODO test retries' >> remefs://project/tue.md
rg -n '^TODO ' remefs://project | head -n 5
SH
```

```text
remefs://project/mon.md:1:TODO trace mail 42
remefs://project/tue.md:1:TODO trace mail 42
remefs://project/tue.md:2:TODO test retries
```

**`reme python` 保存并打印去重后的两项任务**

```bash
reme python <<'PY'
notes = reme.iter_grep("^TODO ", "remefs://project", glob="*.md")
tasks = sorted({hit.text.strip() for hit in notes})
handoff = "\n".join(tasks)
reme.tee("remefs://project/handoff.md", stdin=handoff, create_only=True)
print(handoff)
PY
```

```text
TODO test retries
TODO trace mail 42
```

**`reme list_context` 查询最近一次会话**

```bash
reme list_context type=session limit=1
```

下面是 ReMe [处理一轮 Codex 会话](#上下文层)后返回的 `session.items[0]` 示例。新工作区如果只有上面两份笔记，`items` 为空。

```json
{
  "description": "Trace mail 42 and test retries with the same message ID.",
  "origin_path": "remefs://auto_memory/codex/mail-42/OVERVIEW.md",
  "harness": "codex",
  "session_id": "mail-42"
}
```

[查看使用 `reme apply_patch` 并保留出处的完整示例](https://reme.agentscope.io/zh/quick_start)

<details>
<summary>切换存储后端，保留相同的 remefs:// 路径</summary>

默认把文件保存在本地目录。内置后端还支持 SSH、SFTP 和 SQLite。接入其他数据库需要自定义存储适配器。切换后端不会自动迁移已有文件。要试用 SQLite，先停止当前服务，再启动空工作区，重跑上面的 Shell 和 Python 示例。

```bash
reme start config=file_system workspace_dir=.reme-shell-demo/db \
  components.storage.notes.backend=sqlite \
  components.file_system.default.storage=notes
```

[文件系统与权限](https://reme.agentscope.io/zh/file_system) · [Docker 部署与备份](https://reme.agentscope.io/zh/deployment) · [自定义存储](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/storage/base.py)

</details>

## 🤝 将 ReMe 接入你的 Agent

保持 ReMe 服务运行，把 [ReMe Skill](reme/builtin/skills/reme_zh/SKILL.md) 保存到 Agent 的技能目录下，路径为 `reme/SKILL.md`。在 Agent 的终端运行 `reme health_check`，返回 `healthy` 即可通过 CLI 使用 ReMe。

完成上面的演示后，在新会话中试试这句话。

> 用 ReMe 读取 `remefs://project/handoff.md`。哪项任务同时出现在 `mon.md` 和 `tue.md` 中？请给出文件路径和行号。

[接入指南](https://reme.agentscope.io/zh/integration) · [命令参考](https://reme.agentscope.io/zh/reference/jobs)

## 上下文层

在 `default` 预设下，[Harness Watcher](https://reme.agentscope.io/zh/connector) 将 Codex 和 Claude Code 的新增会话消息保存到 `resource/`。其他 Harness 可以通过插件接入。每轮对话结束后，Watcher 把会话标识和行号范围发到各个已配置的收件箱。[Context Agent](https://reme.agentscope.io/zh/context_agent) 据此读取会话片段，按[三个范围](https://reme.agentscope.io/zh/memory)维护共享的 Markdown 记忆。

| 范围 | 下一个 Agent 能查到什么 | 文件示例 |
| --- | --- | --- |
| 会话 | 第 42 号邮件发生了什么，下一步要做哪个测试 | `auto_memory/codex/<id>/OVERVIEW.md` |
| 项目 | 邮件服务为什么要先验证去重机制，再调整重试策略 | `project/mailer/OVERVIEW.md` |
| 全局 | 用户在不同项目中都适用的偏好，例如用哪种语言回复 | `global/OVERVIEW.md` |

### 跨会话共享上下文

**先确定哪些日志可以交给模型。** 直接执行 `reme start` 默认会监听 `~/.codex/sessions` 和 `~/.claude/projects`，并把选中的内容发给配置的模型。请按[配置指南](https://reme.agentscope.io/zh/configuration)设置模型、`REME_CODEX_SESSIONS` 和 `REME_CLAUDE_PROJECTS`。如需项目记忆，请先[绑定项目目录](https://reme.agentscope.io/zh/context)。

修改配置后请重启 ReMe。ReMe 默认从日志末尾开始读取。启动后，在授权目录中产生一轮新对话。等整理完成后，重新运行上面的 `reme list_context` 命令。

个人助手还可以用 `reme manage_reminder action=list status=pending` 查询[待处理提醒](https://reme.agentscope.io/zh/reminder)。

## 扩展 ReMe

| 想贡献什么 | 从哪里开始 |
| --- | --- |
| 让 ReMe 读懂另一种 Agent 的会话日志 | 实现 [Harness Connector](https://reme.agentscope.io/zh/plugins/harness_connector)，复用现有的收件箱和记忆整理流程。 |
| 把领域事件转成记忆或提醒 | 编写[领域 Context Agent](https://reme.agentscope.io/zh/plugins/domain_context_agent)。[Finance Watch](https://reme.agentscope.io/zh/plugins/finance-watch) 演示了如何处理财经新闻和行情变化。 |

## 研究与评测

| 论文 | 研究问题 |
| --- | --- |
| [ReMe · Findings of ACL](https://aclanthology.org/2026.findings-acl.829/) | Agent 怎样把过去的经验整理成可以复用和改进的操作步骤？ |
| [ExpG](https://arxiv.org/abs/2608.03403) | 以前调用工具时积累的哪些经验，能帮助 Agent 选择下一步操作？[实验](https://reme.agentscope.io/zh/benchmarks/toolmemory) |
| [HoMe](https://arxiv.org/abs/2611.34624) | 怎样利用评测中的失败案例改进记忆系统？[方法与结果](https://github.com/agentscope-ai/ReMe/blob/afac2d7814d18a037ddffecd1383646a27f94026/docs/zh/blog_20261124.md) |

以下为历史版本的评测报告，保留了各次实验的模型、数据集和评测设置。

[LongMemEval](https://reme.agentscope.io/zh/benchmarks/longmemeval)、[BEAM](https://reme.agentscope.io/zh/benchmarks/beam)、[MemLens](https://reme.agentscope.io/zh/benchmarks/memlens)、[MobileMem](https://reme.agentscope.io/zh/benchmarks/mobilemem)、[π-Bench](https://reme.agentscope.io/zh/benchmarks/pibench)。

<details>
<summary>引用 ReMe 软件</summary>

```bibtex
@software{ReMe2026,
  title = {Remember me, Refine me: Memory Management Kit for Agents},
  author = {{ReMe Team}},
  url = {https://reme.agentscope.io},
  year = {2026}
}
```

</details>

---

[上一版本 · ReMe 4（v0.4.2.3）](https://github.com/agentscope-ai/ReMe/tree/v0.4.2.3) · [贡献指南](https://reme.agentscope.io/zh/contributing) · [反馈问题](https://github.com/agentscope-ai/ReMe/issues) · <a href="./LICENSE">Apache 2.0</a>

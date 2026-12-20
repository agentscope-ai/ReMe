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

- [2026.12] - **`NEW`** **[认识 ReMe5](https://reme.agentscope.io/zh/blog/reme5)** —— 面向 AI Agent 的本地优先记忆文件系统与统一上下文层。

## 快速开始

一封邮件投递了两次，应该增加重试次数吗？用 `file_system` 预设查一查。它不采集会话，也不需要模型或 API 密钥。

**1. 启动 ReMe。** 准备好 Rust 工具链，在[仓库根目录](https://github.com/agentscope-ai/ReMe)打开两个终端，激活同一个 Python 3.11+ 虚拟环境。在第一个终端执行以下命令，保持服务运行。

```bash
python -m pip install ./rust -e .
reme start config=file_system workspace_dir=.reme-shell-demo/mailer
```

**2. 查清第 42 号邮件的投递过程。** 在第二个终端写入两天的排查记录，按邮件编号搜索。请使用空的示例工作区，`Add File` 会覆盖同名文件。

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Add File: project/mon.md
+The client timed out sending mail 42.
+TODO trace mail 42
*** Add File: project/tue.md
+The server accepted mail 42 before the timeout.
+TODO trace mail 42
+TODO test retries with the same message ID
*** End Patch
PATCH

reme shell cmd="rg -n 'mail 42' remefs://project"
```

关键线索在 `tue.md` 第一行。**客户端超时前，服务端已经收到了邮件。** 此时重试可能导致重复投递。

**3. 留下交接清单。** 两天的笔记里有三行 TODO，实际只有两件事。下面的脚本合并重复项，保留每条记录的文件路径和行号。

```bash
reme python <<'PY'
tasks = {}
for hit in reme.iter_grep("^TODO ", "remefs://project", glob="*.md"):
    tasks.setdefault(hit.text, []).append(f"{hit.path}#{hit.line}")
lines = [f"{task} ({', '.join(refs)})" for task, refs in tasks.items()]
reme.tee("remefs://project/handoff.md", stdin="\n".join(lines), create_only=True)
PY

reme shell cmd="cat remefs://project/handoff.md"
```

```text
TODO trace mail 42 (remefs://project/mon.md#2, remefs://project/tue.md#2)
TODO test retries with the same message ID (remefs://project/tue.md#3)
```

现在打开 `.reme-shell-demo/mailer/project/handoff.md`，就能看到同一份清单。`create_only=True` 保护已有文件，重跑示例时请换一个空工作区。

<details>
<summary>切换存储后端，保留相同的 remefs:// 路径</summary>

默认把文件保存在本地目录。内置后端还支持 SSH、SFTP 和 SQLite。接入其他数据库需要自定义存储适配器。切换后端不会自动迁移已有文件。要试用 SQLite，先停止当前服务，再启动空工作区，重跑快速开始的第 2、3 步。

```bash
reme start config=file_system workspace_dir=.reme-shell-demo/db \
  components.storage.notes.backend=sqlite \
  components.file_system.default.storage=notes
```

[文件系统与权限](https://reme.agentscope.io/zh/file_system) · [Docker 部署与备份](https://reme.agentscope.io/zh/deployment) · [自定义存储](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/storage/base.py)

</details>

## 上下文层

在 `default` 预设下，[Harness Watcher](https://reme.agentscope.io/zh/connector) 将 Codex 和 Claude Code 的新增会话消息保存到 `resource/`。其他 Harness 可以通过插件接入。每轮对话结束后，Watcher 把会话标识和行号范围发到各个已配置的收件箱。[Context Agent](https://reme.agentscope.io/zh/context_agent) 据此读取会话片段，按[三个范围](https://reme.agentscope.io/zh/memory)维护共享的 Markdown 记忆。

| 范围 | 下一个 Agent 能查到什么 | 文件示例 |
| --- | --- | --- |
| 会话 | 第 42 号邮件发生了什么，下一步要做哪个测试 | `auto_memory/codex/<id>/OVERVIEW.md` |
| 项目 | 邮件服务为什么要先验证去重机制，再调整重试策略 | `project/mailer/OVERVIEW.md` |
| 全局 | 用户在不同项目中都适用的偏好，例如用哪种语言回复 | `global/OVERVIEW.md` |

### 跨会话共享上下文

**先确定哪些日志可以交给模型。** 直接执行 `reme start` 默认会监听 `~/.codex/sessions` 和 `~/.claude/projects`，并把选中的内容发给配置的模型。请按[配置指南](https://reme.agentscope.io/zh/configuration)设置模型、`REME_CODEX_SESSIONS` 和 `REME_CLAUDE_PROJECTS`。如需项目记忆，请先[绑定项目目录](https://reme.agentscope.io/zh/context)。

停止第一个终端里的服务，为这个示例启动独立工作区。

```bash
python -m pip install ./rust -e ".[core]"
reme start config=default workspace_dir=.reme-shell-demo/context
```

ReMe 默认从日志末尾开始读取。启动后，在授权目录中产生一轮新对话。等整理完成后，在第二个终端按范围查询已有记录。

```bash
reme list_context type=session
reme list_context type=project
reme list_context type=global
```

个人助手还可以用 `reme manage_reminder action=list status=pending` 查询[待处理提醒](https://reme.agentscope.io/zh/reminder)。

## 接入你的 Agent

- **通过 CLI 接入**。把 [ReMe Skill](reme/builtin/skills/reme_zh/SKILL.md) 交给能运行 `reme` 的 Agent，它就可以直接调用 `reme shell`、`reme python` 和 `reme search`。
- **通过 MCP 接入**。保持服务运行，让客户端连接 `http://127.0.0.1:2333/mcp`。

根据正在运行的工作区，在新会话中试试下面的任务。

> **快速开始** · 用 ReMe 读取 `remefs://project/handoff.md`，查回两天的原始笔记。我们应该直接增加发信重试次数吗？请引用证据，给出下一步测试建议。

> **上下文层** · 用 ReMe 找到我最近一次 Codex 会话的交接记录。哪些结论已经验证？还有什么问题没解决？我应该从哪里接着做？

[接入指南](https://reme.agentscope.io/zh/integration) · [命令参考](https://reme.agentscope.io/zh/reference/jobs) · [内置 Skills](https://reme.agentscope.io/zh/reference/skills)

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

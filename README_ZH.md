<h1 align="center">
  <img src="docs/figure/reme_logo.svg" width="38%" alt="ReMe" style="margin-inline: auto">
</h1>

<p align="center">
  <strong>ReMe · AI Agent 的记忆文件系统与上下文层</strong><br>
  <em>Memory as File, File as Memory</em>
</p>

<p align="center">
  <a href="./README.md">English</a> · <a href="#快速开始">快速开始</a> · <a href="#跨会话共享上下文">跨会话记忆</a> · <a href="https://reme.agentscope.io/zh/">文档</a> · <a href="https://reme.agentscope.io/zh/blog/">博客</a> · <a href="https://github.com/agentscope-ai/ReMe/issues">Issues</a>
</p>

<p align="center">
  <code>Python 3.11+</code> <a href="https://pypi.org/project/reme-ai/"><code>reme-ai</code></a> <a href="./LICENSE"><code>Apache&nbsp;2.0</code></a>
</p>

**ReMe 是一个开源、本地优先的 Agent 记忆系统。** 记忆保存在你能读写的 Markdown 文件里。Agent 可以用 Shell 和 Python 操作这些文件，也可以让 Context Agent 自动整理授权会话。

昨天你和 Codex 排查了邮件重复投递的问题。今天换 Claude Code 修复，它可以从交接记录查回原始证据，再决定是否调整重试策略。

<img src="docs/figure/reme-overview-animated.svg" width="100%" alt="Agent 可以通过 CLI 或 MCP 直接读写文件。开启 Context Layer 后，Context Agent 会把会话日志整理成共享记忆，保存在同一个 ReMe 文件系统里。">

## 为什么用 ReMe？

- **记忆有路径，也有出处。** 一条决定可以写进 `remefs://project/mailer/OVERVIEW.md`。把已有的 Markdown 放进 `daily/` 或 `digest/`，就能参与[关键词检索](https://reme.agentscope.io/zh/memory_search)。BM25 索引、标签和链接图都可以从文件重建。
- **用熟悉的命令操作记忆。** 通过 [Shell](https://reme.agentscope.io/zh/shell) 执行 `rg`、`grep` 和管道命令定位证据，用 [Python CodeAct](https://reme.agentscope.io/zh/python) 在沙箱里跨文件做统计、去重和写回。只使用文件工具时，ReMe 无需模型。
- **换会话也能接着做。** 开启 [Context Layer](https://reme.agentscope.io/zh/context_agent) 后，ReMe 从授权的 Codex 和 Claude Code 会话中整理交接记录、项目决策和长期偏好。其他 Agent 通过同一套 CLI 或 MCP 按需查询。

## 快速开始

先用 `file_system` 预设试一次邮件故障交接。它不采集会话，也不需要 API 密钥。

**1. 启动文件服务。** 准备 Python 3.11+ 和 Rust 工具链。在第一个终端进入[仓库根目录](https://github.com/agentscope-ai/ReMe)，激活虚拟环境。启动后保持服务运行。

```bash
python -m pip install ./rust -e .
reme start config=file_system workspace_dir=.reme-shell-demo/mailer
```

**2. 查回原始证据。** 在第二个终端激活同一环境，写入两天的排查记录。请使用空的示例工作区，`Add File` 会覆盖同名文件。

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Add File: daily/mon.md
+The client timed out sending mail 42.
+TODO trace mail 42
*** Add File: daily/tue.md
+The server accepted mail 42 before the timeout.
+TODO trace mail 42
+TODO test retries with the same message ID
*** End Patch
PATCH

reme shell cmd="rg -n 'mail 42' remefs://daily"
```

关键线索在 `tue.md` 第一行。**服务端在客户端超时前就收到了邮件。** 直接增加重试次数可能导致重复投递。

**3. 给下一个 Agent 留下交接清单。** 两天的笔记里有三行 TODO。下面的脚本合并重复项，保留文件路径和行号。

```bash
reme python <<'PY'
tasks = {}
for hit in reme.iter_grep("^TODO ", "remefs://daily", glob="*.md"):
    tasks.setdefault(hit.text, []).append(f"{hit.path}#{hit.line}")
lines = [f"{task} ({', '.join(refs)})" for task, refs in tasks.items()]
reme.tee("remefs://digest/handoff.md", stdin="\n".join(lines), create_only=True)
PY

reme shell cmd="cat remefs://digest/handoff.md"
```

```text
TODO trace mail 42 (remefs://daily/mon.md#2, remefs://daily/tue.md#2)
TODO test retries with the same message ID (remefs://daily/tue.md#3)
```

现在打开 `.reme-shell-demo/mailer/digest/handoff.md`，就能看到同一份清单。`create_only=True` 保护已有文件，重跑示例时请换一个空工作区。

## 接入你的 Agent

保持服务运行，把 [ReMe Skill](reme/builtin/skills/reme_zh/SKILL.md) 交给能运行 `reme` 的 Agent。无需为每种 Agent 安装专用插件。打开一个新会话，试试这个任务。

> 用 ReMe 读取 `remefs://digest/handoff.md`，查回两天的原始笔记。我们应该直接增加发信重试次数吗？请引用证据，给出下一步测试建议。

终端 Agent 可以直接调用 `reme shell`、`reme python` 和 `reme search`。只支持工具调用的客户端可连接 `http://127.0.0.1:2333/mcp`。

[接入指南](https://reme.agentscope.io/zh/integration) · [命令参考](https://reme.agentscope.io/zh/reference/jobs) · [内置 Skills](https://reme.agentscope.io/zh/reference/skills)

## 跨会话共享上下文

希望 ReMe 自动整理每次调查的进展时，使用 `default` 预设。它继承 `file_system` 的文件工具，并增加会话采集和 Context Agent。

**先确定哪些内容可以交给模型。** 直接执行 `reme start` 默认会监听 `~/.codex/sessions` 和 `~/.claude/projects`，并把选中的内容发给配置的模型。请按[配置指南](https://reme.agentscope.io/zh/configuration)设置模型、`REME_CODEX_SESSIONS` 和 `REME_CLAUDE_PROJECTS`，再停止第一个终端里的服务，启动独立工作区。

```bash
python -m pip install ./rust -e ".[core]"
reme start config=default workspace_dir=.reme-shell-demo/context
```

Connector 默认从日志末尾开始读取。启动后，在授权目录中产生一轮新对话。新增消息进入 Inbox，Context Agent 读取来源，更新相应的 `OVERVIEW.md`。等整理完成后，在第二个终端按范围查询。项目查询需要先配置目录映射。

```bash
reme list_context type=session
reme list_context type=project
reme list_context type=global
```

新工作区初始为空。下面以 `mailer` 项目为例，展示手写笔记和自动生成的记忆如何保存在同一个工作区。

```text
remefs://
├── daily/mon.md                       # 原始笔记
├── digest/handoff.md                  # Agent 写下的交接清单
├── auto_memory/codex/<id>/OVERVIEW.md # 这次会话查到了什么
├── project/mailer/OVERVIEW.md         # 项目决定和待验证事项
└── dream_global/OVERVIEW.md           # 跨项目的长期偏好
```

[绑定项目目录](https://reme.agentscope.io/zh/context)后，同一项目在不同目录里的会话可以共用一份项目记录。个人助手还可以用 `reme manage_reminder action=list status=pending` 读取[待处理提醒](https://reme.agentscope.io/zh/reminder)，再通过自己的通知渠道联系用户。

<details>
<summary>切换存储后端，保留相同的 remefs:// 路径</summary>

默认把文件保存在本地目录。也可以使用 SQLite、SSH 或 SFTP。切换后端不会自动迁移已有文件。要试用 SQLite，先停止当前服务，再启动空工作区，重跑快速开始的第 2、3 步。

```bash
reme start config=file_system workspace_dir=.reme-shell-demo/db \
  components.storage.notes.backend=sqlite \
  components.file_system.default.storage=notes
```

[文件系统与权限](https://reme.agentscope.io/zh/file_system) · [Docker 部署与备份](https://reme.agentscope.io/zh/deployment) · [自定义存储](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/storage/base.py)

</details>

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

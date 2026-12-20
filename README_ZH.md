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

ReMe 是面向 AI Agent 的开源记忆系统。**ReMe File System** 默认将记忆保存为本地 Markdown 文件。你可以直接用编辑器修改，Agent 也能用 Shell 命令或 Python 检索、读写同一份文件。

开启**统一上下文层**后，ReMe 会把你授权的会话整理成共享记忆。你可以在 Codex 里开始一项任务，再让 Claude Code 根据上次会话的决策和待办接着做。ReMe 还可以把提醒发到个人助手的收件箱。

<img src="docs/figure/reme-overview-animated.svg" width="100%" alt="ReMe 采集会话日志，为共享上下文建立索引并发送提醒。Agent 通过 Shell 命令和 Python 读写记忆文件。">

## 为什么用 ReMe？

- **统一的集中式上下文层。** 不同 Agent 共享会话进展、项目决策和长期偏好，换个会话也能接着做。遇到需要你决策的重要变化时，ReMe 可以把提醒和依据写入统一收件箱，由个人助手通知你。→ [跨会话上下文](https://reme.agentscope.io/zh/context) · [主动提醒](https://reme.agentscope.io/zh/reminder)
- **Agent 熟悉的文件系统。** Agent 可以用 Linux 风格的 Shell 命令和管道定位原文，也能用 Python CodeAct 自定义处理逻辑，在一次沙箱调用中完成跨文件检索、去重和写回。→ [Shell](https://reme.agentscope.io/zh/shell) · [Python CodeAct](https://reme.agentscope.io/zh/python)
- **Memory as File, File as Memory。** Markdown 正文保存记忆，YAML frontmatter 记录摘要和标签。BM25 索引、标签索引和链接图都能从文件重建。搜索结果能定位到笔记原文，交接记录还能追溯到对应的会话片段。→ [记忆检索](https://reme.agentscope.io/zh/memory_search) · [会话采集](https://reme.agentscope.io/zh/connector)
- **面向不同领域的 Context Agent。** Context Agent 能结合已有知识理解新动态、更新长期记忆，并判断何时需要主动提醒。例如，[Finance Watch](https://reme.agentscope.io/zh/plugins/finance-watch) 持续跟踪金融新闻和市场行情。欢迎社区贡献更多领域的 Context Agent。→ [构建你的 Context Agent](https://reme.agentscope.io/zh/plugins/domain_context_agent)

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

```bash
reme shell <<'SH'
echo 'TODO trace mail 42' > remefs://project/mon.md
echo 'TODO trace mail 42' > remefs://project/tue.md
echo 'TODO test retries' >> remefs://project/tue.md
rg -n '^TODO ' remefs://project | head -n 5
SH
```

**输出**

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

**输出**

```text
TODO test retries
TODO trace mail 42
```

**`reme list_context` 查询最近一次会话**

```bash
reme list_context type=session limit=1
```

**示例输出**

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

## 🧠 ReMe 如何工作？

### ReMe File System

Agent 可以用 Linux 风格的 Shell 命令和 Python CodeAct 在共享的 `remefs://` 工作区中读写记忆。以上面的邮件任务为例，ReMe 处理完一次 Codex 会话后，工作区可能包含这些文件。

```text
remefs://
├── global/                       # 跨项目的知识和偏好
│   ├── OVERVIEW.md
│   └── preferences.md
├── project/                      # 项目笔记和决策
│   ├── handoff.md
│   └── mailer/OVERVIEW.md
├── auto_memory/                  # 会话摘要和后续任务
│   └── codex/mail-42/OVERVIEW.md
└── resource/                     # 采集到的会话消息
    └── codex/mail-42.jsonl
```

记忆以 Markdown 文件为准。ReMe 可以根据正文、frontmatter 和链接重建索引。

| 文件系统 CLI 命令 | 用途 |
| --- | --- |
| `reme shell` | 浏览文件、用 `rg` 匹配原文，或通过管道组合命令。 |
| `reme python` | 在沙箱中运行 Python，一次调用即可处理多个文件并保存结果。 |
| `reme apply_patch` | 通过补丁创建、修改或删除文本文件。 |
| `reme view_image` | 预览工作区中的图片。 |
| `reme search` | 按关键词检索相关段落，按标签筛选笔记，或组合使用两种条件。 |
| `reme list_tags` | 列出标签及使用每个标签的文件数。 |
| `reme update_frontmatter` | 更新 Markdown 笔记的描述或标签，保留正文。 |
| `reme traverse` | 沿链接查找相关笔记，或反查哪些笔记引用了当前文件。 |
| `reme upload` | 将本地文件或目录上传到 `remefs://`。 |
| `reme download` | 将 `remefs://` 中的文件或目录下载到本地。 |

[文件系统](https://reme.agentscope.io/zh/file_system) · [Shell](https://reme.agentscope.io/zh/shell) · [Python CodeAct](https://reme.agentscope.io/zh/python) · [记忆检索](https://reme.agentscope.io/zh/memory_search)

### 统一上下文层

开启上下文层后，ReMe 会把你授权的会话整理成共享记忆。

- **采集。** [Harness Watcher](https://reme.agentscope.io/zh/connector) 将 Codex、Claude Code 和其他已接入的 Harness 的新增消息保存到 `resource/`。
- **整理。** 每轮对话结束后，[Context Agent](https://reme.agentscope.io/zh/context_agent) 根据收到的文件路径和行号读取会话片段，将决策、后续任务和证据链接写入 Markdown 概览。
- **回顾。** 新会话中的 Agent 可以用 `reme list_context` 找到概览，再打开 `origin_path` 指向的文件，接着上次的进度继续工作。
- **提醒。** 遇到需要你关注的变化时，获授权的 Agent 可以把[提醒](https://reme.agentscope.io/zh/reminder)和相关依据发到个人助手的收件箱。

`default` 预设内置三个 Context Agent，分别负责[会话、项目和全局记忆](https://reme.agentscope.io/zh/memory)。

| Context Agent | 范围 | 职责 |
| --- | --- | --- |
| `auto_memory` | 会话 | 总结当前进展和下一步任务，方便其他 Agent 接手。 |
| `auto-project` | 项目 | 汇总已绑定工作目录下各次会话中的项目决策和待解决问题。 |
| `auto-dream` | 全局 | 将跨项目的长期偏好记录到 `global/`，并可发送提醒。 |

运行 `reme manage_agent action=list` 可查看当前能管理的 Agent 及其启用状态。

### 跨会话共享上下文

**先确定哪些日志可以交给模型。** 直接执行 `reme start` 默认会监听 `~/.codex/sessions` 和 `~/.claude/projects`，并把选中的内容发给配置的模型。请按[配置指南](https://reme.agentscope.io/zh/configuration)设置模型、`REME_CODEX_SESSIONS` 和 `REME_CLAUDE_PROJECTS`。如需项目记忆，请先[绑定项目目录](https://reme.agentscope.io/zh/context)。

修改配置后请重启 ReMe。ReMe 默认从日志末尾开始读取。启动后，在授权目录中产生一轮新对话。等整理完成后，重新运行上面的 `reme list_context` 命令。

个人助手还可以用 `reme manage_reminder action=list status=pending` 查询[待处理提醒](https://reme.agentscope.io/zh/reminder)。

## 🤝 社区与贡献

- **反馈问题或提出需求。** 先在 [GitHub Issues](https://github.com/agentscope-ai/ReMe/issues) 查找相关讨论。新建 Issue 时，请附上一个简单示例并说明预期行为。
- **开发 [Context Agent](https://reme.agentscope.io/zh/plugins/domain_context_agent)。** 根据你熟悉的领域，定义哪些事件值得记录、何时需要主动提醒。例如，可选插件 [Finance Watch](https://reme.agentscope.io/zh/plugins/finance-watch) 提供的 `finance_watch` 会跟踪财经新闻和行情变化，更新金融笔记，并在重要事件发生时发送提醒。
- **添加 [Harness Connector](https://reme.agentscope.io/zh/plugins/harness_connector)。** 将其他 Agent 的会话日志接入 ReMe，交给现有的 Context Agent 整理。
- **改进代码或文档。** 按照[贡献指南](https://reme.agentscope.io/zh/contributing)配置开发环境、运行检查并提交 Pull Request。

## 研究与评测

敬请期待。

## 📚 文档

| 任务 | 指南 |
| --- | --- |
| 快速上手 | [快速开始](https://reme.agentscope.io/zh/quick_start) · [接入 Agent](https://reme.agentscope.io/zh/integration) |
| 读写和检索记忆 | [文件系统](https://reme.agentscope.io/zh/file_system) · [Shell](https://reme.agentscope.io/zh/shell) · [Python CodeAct](https://reme.agentscope.io/zh/python) · [记忆检索](https://reme.agentscope.io/zh/memory_search) |
| 跨 Agent 共享上下文 | [会话采集](https://reme.agentscope.io/zh/connector) · [Context Agent](https://reme.agentscope.io/zh/context_agent) · [共享上下文](https://reme.agentscope.io/zh/context) · [主动提醒](https://reme.agentscope.io/zh/reminder) |
| 配置和部署 ReMe | [配置](https://reme.agentscope.io/zh/configuration) · [部署](https://reme.agentscope.io/zh/deployment) · [命令参考](https://reme.agentscope.io/zh/reference/jobs) |

## 👥 贡献者

感谢每一位为 ReMe 做出贡献的朋友！

<a href="https://github.com/agentscope-ai/ReMe/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=agentscope-ai/ReMe" alt="ReMe 贡献者" />
</a>

## 📄 引用

```bibtex
@software{ReMe2026,
  title = {Remember me, Refine me: Memory Management Kit for Agents},
  author = {{ReMe Team}},
  url = {https://reme.agentscope.io},
  year = {2026}
}
```

## ⚖️ 许可证

ReMe 采用 <a href="./LICENSE">Apache License 2.0</a> 开源。

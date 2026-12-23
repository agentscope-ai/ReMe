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

ReMe 是给 AI Agent 用的开源记忆系统。比如昨天你和助手查邮件超时，今天再问“还要重发吗？”，助手需要找到昨天的记录，还要知道今天有没有新的投递结果。

**[记忆文件系统](https://reme.agentscope.io/zh/guide/file_system)** 让你和助手读写同一份笔记。默认用本地 Markdown 文件保存。你可以直接打开原文，助手可以用 Shell 找到邮件编号，用 Python 汇总多份记录。

**[上下文层](https://reme.agentscope.io/zh/guide/context)** 在这些文件上继续整理信息。比如今天的会话里确认服务器已经接收邮件，助手可以把“考虑重发”更新为“先核对是否送达”，并保留依据。你也可以通过插件接入新闻、日历等新来源。

<img src="docs/figure/reme-overview-animated.svg" width="100%" alt="ReMe 采集会话日志，为共享上下文建立索引并发送提醒。Agent 通过 Shell 命令和 Python 读写记忆文件。">

## 为什么用 ReMe？

- **统一的集中式上下文层。** 不同 Agent 共享会话进展、项目决策和长期偏好，换个会话也能接着做。遇到需要你决策的重要变化时，ReMe 可以把提醒和依据写入统一收件箱，由个人助手通知你。→ [跨会话上下文](https://reme.agentscope.io/zh/guide/context) · [主动提醒](https://reme.agentscope.io/zh/guide/reminder)
- **Agent 熟悉的文件系统。** Agent 可以用 Linux 风格的 Shell 命令和管道定位原文，也能用 Python CodeAct 自定义处理逻辑，在一次沙箱调用中完成跨文件检索、去重和写回。→ [Shell](https://reme.agentscope.io/zh/guide/shell) · [Python CodeAct](https://reme.agentscope.io/zh/guide/python)
- **Memory as File, File as Memory。** Markdown 正文保存记忆，YAML frontmatter 记录摘要和标签。BM25 索引、标签索引和链接图都能从文件重建。搜索结果能定位到笔记原文，会话概览还能追溯到对应的会话片段。→ [记忆检索](https://reme.agentscope.io/zh/guide/memory_search) · [会话采集](https://reme.agentscope.io/zh/guide/connector)
- **面向不同领域的 Context Agent。** Context Agent 能结合已有知识理解新动态、更新长期记忆，并判断何时需要主动提醒。例如，[Auto Finance](https://reme.agentscope.io/zh/developers/plugins/auto-finance) 持续跟踪金融新闻和市场行情。欢迎社区贡献更多领域的 Context Agent。→ [构建你的 Context Agent](https://reme.agentscope.io/zh/developers/plugins/domain_context_agent)

## 📰 最新动态

- **2026 年 12 月 · ReMe 5 正式发布** — [从记忆文件系统到个人上下文中心](https://reme.agentscope.io/zh/blog/reme5)

## 🚀 快速开始

### 安装

需要 Python 3.11+。

**从 pip 安装**

```bash
python -m pip install "reme-ai[core]"
```

**从源码安装**

```bash
git clone https://github.com/agentscope-ai/ReMe.git
cd ReMe
python -m pip install -e ".[core]"
```

### 启动 ReMe 服务

在第一个终端选一条命令启动，保持运行。第一次体验建议从第一行开始。

| 想试什么 | 启动命令 | 需要准备什么 |
| --- | --- | --- |
| [写笔记、查待办、用 Python 去重](https://reme.agentscope.io/zh/start/quick_start) | `reme start config=file_system workspace_dir=.reme-shell-demo/mailer` | 不用模型，不采集会话。可以跑下面前两个示例 |
| [让助手自动整理上下文](https://reme.agentscope.io/zh/start/quick_start_context) | `reme start` | 先[配置模型和授权目录](https://reme.agentscope.io/zh/guide/configuration)。默认采集 Codex 和 Claude Code 的新消息，选中的内容会发给模型 |

第一条命令使用独立的演示工作区，和快速开始共用笔记。要换端口，在命令后加 `service.port=2444`。

### 5 分钟 ReMe Demo

在第二个终端激活同一个 Python 环境。ReMe CLI 默认连接 `127.0.0.1:2333`。使用上面的自定义配置时，给每条命令加上 `host=127.0.0.1 port=2444`。

**[`reme shell`](https://reme.agentscope.io/zh/guide/reference/jobs#shell) 写入并查找待办事项**

先写两份笔记。已有的文件会保留。

```bash
reme shell <<'SH'
dir=remefs://project/mailer
mkdir -p "$dir"
[ -f "$dir/mon.md" ] || printf '%s\n' \
  'Mail 42 arrived twice after a timeout.' \
  'TODO trace message 42' | tee --create-only "$dir/mon.md"
[ -f "$dir/tue.md" ] || printf '%s\n' \
  'The server accepted mail 42 before the client timed out.' \
  'TODO trace message 42' \
  'TODO test retry with the same message ID' | tee --create-only "$dir/tue.md"
SH
```

再查两天的待办。

```bash
reme shell <<'SH'
dir=remefs://project/mailer
grep -n '^TODO ' "$dir"/*.md |
  sed "s|$dir/||" | sort
SH
```

**输出**

```text
mon.md:2:TODO trace message 42
tue.md:2:TODO trace message 42
tue.md:3:TODO test retry with the same message ID
```

**[`reme python`](https://reme.agentscope.io/zh/guide/reference/jobs#python) 打印去重后的两项任务**

```bash
reme python <<'PY'
notes = reme.iter_grep("^TODO ", "remefs://project/mailer", glob="*.md")
tasks = sorted({hit.text.strip() for hit in notes})
print("\n".join(tasks))
PY
```

**输出**

```text
TODO test retry with the same message ID
TODO trace message 42
```

同一条 `TODO trace message 42` 写了两次，所以 Shell 找到三行，Python 去重后只剩两项。原文件没有改动。

**第三个示例需要上下文层。** 刚才手写的两份笔记不会自动变成会话摘要。用默认预设启动后，在已授权的客户端里完成一次对话，等助手整理后再查。下面展示一条示例结果，实际内容取决于你的会话。

**[`reme list_context`](https://reme.agentscope.io/zh/guide/reference/jobs#list-context) 查询最近更新的会话摘要**

```bash
reme list_context type=session limit=1
```

**会话条目示例**（`session.items[0]`）

```json
{
  "summary": "Trace mail 42 and test retries with the same message ID.",
  "path": "remefs://session/codex/mail-42",
  "harness": "codex",
  "session_id": "mail-42"
}
```

参见[用 `reme apply_patch` 修改笔记](https://reme.agentscope.io/zh/guide/memory_files#patch)和[查询会话概览并核实依据](https://reme.agentscope.io/zh/guide/context)。

<details>
<summary>切换存储后端，保留相同的 remefs:// 路径</summary>

默认把文件保存在本地目录。内置后端还支持 SSH、SFTP 和 SQLite。接入其他数据库需要自定义存储适配器。切换后端不会自动迁移已有文件。要试用 SQLite，先停止当前服务，再启动空工作区，重跑上面的 Shell 和 Python 示例。

```bash
reme start config=file_system workspace_dir=.reme-shell-demo/db \
  components.storage.notes.backend=sqlite \
  components.file_system.default.storage=notes
```

[存储后端与权限](https://reme.agentscope.io/zh/guide/file_system) · [接入存储后端](https://reme.agentscope.io/zh/developers/plugins/storage_backend) · [Docker 部署与备份](https://reme.agentscope.io/zh/guide/deployment)

</details>

## 🤝 将 ReMe 接入你的 Agent

保持 ReMe 服务运行，把 [ReMe CLI Skill](reme/builtin/skills/reme-cli_zh/SKILL.md) 保存到 Agent 的技能目录下，路径为 `reme-cli/SKILL.md`。在 Agent 的终端运行 [`reme health_check`](https://reme.agentscope.io/zh/guide/reference/jobs#health-check)，返回 `healthy` 即可通过 CLI 使用 ReMe。

完成上面的演示后，在新会话中试试这句话。

> 用 ReMe 检查 `remefs://project/mailer/` 下的笔记。哪项任务同时出现在 `mon.md` 和 `tue.md` 中？请给出文件路径和行号。

[接入指南](https://reme.agentscope.io/zh/guide/integration) · [HTTP 与 MCP](https://reme.agentscope.io/zh/guide/integration#http-api) · [文件传输](https://reme.agentscope.io/zh/guide/integration#file-transfers)

## 🧠 ReMe 如何工作？

### ReMe File System

`search` 和 `traverse` 返回的 `remefs://` 路径可直接用于 [Shell](https://reme.agentscope.io/zh/guide/shell)、[Python CodeAct](https://reme.agentscope.io/zh/guide/python) 和 `apply_patch`。记忆以 Markdown 文件为准，ReMe 可以从文件重建[全文索引、标签索引和链接图](https://reme.agentscope.io/zh/guide/memory_search)。

[虚拟 Shell](https://reme.agentscope.io/zh/principles/shell_engine)先把脚本解析成语法树，检查命令和路径，再执行管道。Rust 引擎按需处理数据，`head` 取够结果后可以让上游提前停止。

| 文件系统 CLI 命令 | 用途 |
| --- | --- |
| [`reme shell`](https://reme.agentscope.io/zh/guide/reference/jobs#shell) | 浏览文件、用 `rg` 匹配原文，或通过管道组合命令。 |
| [`reme python`](https://reme.agentscope.io/zh/guide/reference/jobs#python) | 在沙箱中运行 Python，一次调用即可处理多个文件并保存结果。 |
| [`reme apply_patch`](https://reme.agentscope.io/zh/guide/reference/jobs#apply-patch) | 通过补丁创建、修改或删除文本文件。 |
| [`reme view_image`](https://reme.agentscope.io/zh/guide/reference/jobs#view-image) | 预览工作区中的图片。 |
| [`reme search`](https://reme.agentscope.io/zh/guide/reference/jobs#search) | 按关键词检索相关段落，按标签筛选笔记，或组合使用两种条件。 |
| [`reme list_tags`](https://reme.agentscope.io/zh/guide/reference/jobs#list-tags) | 列出标签及使用每个标签的文件数。 |
| [`reme list_frontmatter`](https://reme.agentscope.io/zh/guide/reference/jobs#list-frontmatter) | 按文件或目录列出 Markdown 文件名、`remefs://` 路径和完整的 YAML 文件头。 |
| [`reme update_frontmatter`](https://reme.agentscope.io/zh/guide/reference/jobs#update-frontmatter) | 新增或替换一个自定义 Markdown 文件头字段，保留正文。 |
| [`reme traverse`](https://reme.agentscope.io/zh/guide/reference/jobs#traverse) | 沿链接查找相关笔记，或反查哪些笔记引用了当前文件。 |
| [`reme upload`](https://reme.agentscope.io/zh/guide/reference/jobs#upload) | 将本地文件或目录上传到 `remefs://`。 |
| [`reme download`](https://reme.agentscope.io/zh/guide/reference/jobs#download) | 将 `remefs://` 中的文件或目录下载到本地。 |

[设计与架构](https://reme.agentscope.io/zh/principles/architecture) · [服务与权限](https://reme.agentscope.io/zh/guide/runtime) · [全部命令和参数](https://reme.agentscope.io/zh/guide/reference/jobs)

### 统一上下文层

开启上下文层后，ReMe 会把你授权的会话整理成共享记忆。

- **采集。** [Harness Watcher](https://reme.agentscope.io/zh/guide/connector) 将 Codex、Claude Code 和其他已接入的 Harness 的新增消息保存到 `resource/`。
- **整理。** 每轮对话结束后，[Context Agent](https://reme.agentscope.io/zh/principles/context_agent) 根据收到的文件路径和行号读取会话片段，将决策、后续任务和证据链接写入 Markdown 概览。
- **回顾。** 用 [`reme list_context`](https://reme.agentscope.io/zh/guide/reference/jobs#list-context) 直接读 `summary`。需要核实依据时，将 `path` 传给 `list_frontmatter` 查看相关主题。
- **提醒。** 遇到需要你关注的变化时，获授权的 Agent 可以把[提醒](https://reme.agentscope.io/zh/guide/reminder)和相关依据发到个人助手的收件箱。

`default` 预设内置三个 Context Agent，分别负责[会话、项目和全局记忆](https://reme.agentscope.io/zh/principles/memory)。

| Context Agent | 范围 | 职责 |
| --- | --- | --- |
| `auto_memory` | 会话 | 总结当前进展和下一步任务，方便其他 Agent 接手。 |
| `auto-project` | 项目 | 汇总已绑定工作目录下各次会话中的项目决策和待解决问题。 |
| `auto-dream` | 全局 | 将跨项目的长期偏好记录到 `global/`，并可发送提醒。 |

运行 [`reme manage_agent action=list`](https://reme.agentscope.io/zh/guide/reference/jobs#manage-agent) 可查看当前能管理的 Agent 及其启用状态。

### 跨会话共享上下文

1. [选择授权的会话日志](https://reme.agentscope.io/zh/guide/configuration)。用 `REME_CODEX_SESSIONS` 或 `REME_CLAUDE_PROJECTS` 指定监听目录。需要项目记忆时，再[绑定项目工作目录](https://reme.agentscope.io/zh/guide/context)。
2. 修改配置后重启 ReMe。[首次采集默认从日志末尾开始](https://reme.agentscope.io/zh/guide/connector)，请在启动后用 Codex 或 Claude Code 完成一轮新对话。
3. 运行 [`reme list_context type=session limit=1`](https://reme.agentscope.io/zh/guide/reference/jobs#list-context)。如果没找到会话或概览，请[检查采集和处理进度](https://reme.agentscope.io/zh/guide/troubleshooting)。

个人助手还可以用 [`reme manage_reminder action=list status=pending`](https://reme.agentscope.io/zh/guide/reference/jobs#manage-reminder) 查询[待处理提醒](https://reme.agentscope.io/zh/guide/reminder)。

### 想看看一条命令是怎么执行的？

从 [CLI 入口](https://github.com/agentscope-ai/ReMe/blob/main/reme/reme.py)找到命令名，在[文件系统配置](https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/config/file_system.yaml)里搜 `shell:`，再跟到 [Shell Step](https://github.com/agentscope-ai/ReMe/blob/main/reme/steps/file_system/execution.py)。Shell 是内置能力。想接入自己的数据源，先看[开发者导览](https://reme.agentscope.io/zh/developers)，再[跑通一个插件](https://reme.agentscope.io/zh/developers/plugins/)。

## 🤝 社区与贡献

熟悉某个领域，或正在使用尚未接入 ReMe 的编码助手？欢迎从这两个方向参与。

| 你想做什么 | 可以从这里开始 |
| --- | --- |
| [开发领域 Context Agent](https://reme.agentscope.io/zh/developers/plugins/domain_context_agent) | 跟踪论文修订，更新研究笔记，只在关键结论改变时提醒用户。参考 [Auto Finance](https://reme.agentscope.io/zh/developers/plugins/auto-finance) 如何处理新消息。 |
| [开发 Harness Connector](https://reme.agentscope.io/zh/developers/plugins/harness_connector) | 为你常用的编码助手接入会话日志。用模拟对话验证追加和重启后不漏收、不重复。 |

第一次参与？可以先[反馈问题或提出需求](https://github.com/agentscope-ai/ReMe/issues)、补一条测试，或改进文档示例。查看[贡献指南](CONTRIBUTING_ZH.md)，了解如何参与存储、检索、Shell 和性能评测的开发与验证。

## ReMe Shell 实测

- 读取 128 B 到 16 KiB 的单篇笔记时，Local 和 SQLite 的中位耗时均低于 **1 毫秒**。
- 用 `rg` 搜索 **4 篇** 1 KiB 笔记时，Local 和 SQLite 的中位耗时比 Bash 分别减少 **27%** 和 **34%**。搜索 **16 篇**时，Local 与 Bash 基本持平，SQLite 耗时减少 **12%**。
- 按中位耗时折算，搜索 **32 篇**时，Local 和 SQLite 的搜索速度分别为 Bash 的 **75%** 和 **87%**。

ReMe Local 和 SQLite 在 **22/22** 个脚本上与 Bash 结果一致。每项在 Linux 常驻进程中预热后测 100 次。

| 小文件任务（中位数，毫秒） | Bash | ReMe Local | ReMe SQLite |
| --- | ---: | ---: | ---: |
| 读取 1 KiB | 0.51 | 0.81 | 0.82 |
| 读取 16 KiB | 0.50 | 0.93 | 0.94 |
| 读取 32 KiB | 0.52 | 1.06 | 1.08 |
| 读取 64 KiB | 0.58 | 1.32 | 1.28 |
| 用 rg 搜索 4 篇 1 KiB 笔记 | 3.74 | 2.72 | 2.48 |
| 用 rg 搜索 16 篇 1 KiB 笔记 | 3.78 | 3.74 | 3.34 |
| 用 rg 搜索 32 篇 1 KiB 笔记 | 3.87 | 5.13 | 4.44 |
| 用 rg 搜索 64 篇 1 KiB 笔记 | 4.00 | 8.40 | 7.01 |

[全部 13 项实测、P95 与原始数据](benchmark/performance/README_ZH.md) · [复现实验](benchmark/performance/README_ZH.md#复现实验)

## 📚 文档

| 任务 | 指南 |
| --- | --- |
| 快速上手 | [认识 ReMe](https://reme.agentscope.io/zh/start/introduction) · [快速开始](https://reme.agentscope.io/zh/start/quick_start) · [设计与架构](https://reme.agentscope.io/zh/principles/architecture) · [配置与授权](https://reme.agentscope.io/zh/guide/configuration) |
| 读写记忆文件 | [文件系统](https://reme.agentscope.io/zh/guide/file_system) · [Shell](https://reme.agentscope.io/zh/guide/shell) · [Python CodeAct](https://reme.agentscope.io/zh/guide/python) · [记忆检索](https://reme.agentscope.io/zh/guide/memory_search) |
| 四类索引 | [全文索引](https://reme.agentscope.io/zh/principles/indexes/full_text) · [标签索引](https://reme.agentscope.io/zh/principles/indexes/tags) · [链接图索引](https://reme.agentscope.io/zh/principles/indexes/links) · [上下文索引](https://reme.agentscope.io/zh/principles/indexes/context) |
| 共享上下文 | [会话采集](https://reme.agentscope.io/zh/guide/connector) · [Context Agent](https://reme.agentscope.io/zh/principles/context_agent) · [记忆范围](https://reme.agentscope.io/zh/principles/memory) · [跨会话查询](https://reme.agentscope.io/zh/guide/context) · [主动提醒](https://reme.agentscope.io/zh/guide/reminder) |
| 接入与扩展 | [接入 Agent](https://reme.agentscope.io/zh/guide/integration) · [开发者导览](https://reme.agentscope.io/zh/developers) · [Auto Finance](https://reme.agentscope.io/zh/developers/plugins/auto-finance) · [开源贡献](CONTRIBUTING_ZH.md) |
| 查阅参考 | [命令与参数](https://reme.agentscope.io/zh/guide/reference/jobs) · [内置 Skills](https://reme.agentscope.io/zh/prompts/skills) · [HTTP 与 MCP](https://reme.agentscope.io/zh/guide/integration#http-api) |
| 部署与维护 | [部署与恢复](https://reme.agentscope.io/zh/guide/deployment) · [问题排查](https://reme.agentscope.io/zh/guide/troubleshooting) |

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

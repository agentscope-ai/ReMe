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
  <strong>面向 AI Agent 的本地优先记忆基础设施与统一上下文层</strong>
</p>

## ReMe 是什么？

**ReMe 5 的核心变化是从记忆基础设施走向开放的统一上下文层。** ReMe 通过可扩展的数据连接器接入会话记录和自定义数据源，持续维护统一的上下文，让不同应用中的 Agent 共享记忆与知识。

**[记忆基础设施（Memory Infrastructure）](https://reme.agentscope.io/zh/principles/memory_fs)** 以 ReMe 文件系统（ReMeFS）和 Linux 风格的 [Shell](https://reme.agentscope.io/zh/guide/shell) 为核心。Agent 可以用熟悉的命令创建、查找、修改和删除 Markdown 格式的记忆文件，也可以通过 [Python CodeAct](https://reme.agentscope.io/zh/guide/python) 编写脚本，扩展 Shell 管道的处理能力。

**[统一上下文层（Context Layer）](https://reme.agentscope.io/zh/principles/context_agent)** 建立在 ReMeFS 之上。内置的 Context Agent 从你授权的会话中整理出项目进展、关键决策和长期偏好。你也可以通过插件接入金融快讯、视频字幕等信息，由相应领域的 Context Agent 持续更新笔记和摘要。这些记录共同构成可追溯的共享上下文，为多个 Agent 跨应用、跨会话协作提供统一的知识基础。

<img src="docs/figure/reme-overview-animated.svg" width="100%" alt="Agent 可以直接读写 ReMeFS，也可以查询共享上下文。Context Agent 根据授权会话、Auto Finance 插件接入的金融消息或自定义插件接入的视频字幕，核对并更新记忆，按需提交提醒。">

## 为什么用 ReMe？

- **Memory as File, File as Memory。** 你可以直接编辑、备份和迁移 Agent 写下的 [Markdown 笔记](https://reme.agentscope.io/zh/guide/memory_files)。把已有的 Markdown 文件放进工作区的笔记目录，Agent 也能通过[正文、标签和链接](https://reme.agentscope.io/zh/guide/memory_search)找到它们。索引可以从文件重建。
- **Agent 原生的文件操作体验。** Agent 可以用 [Shell](https://reme.agentscope.io/zh/guide/shell) 管道定位原文，用 [Python CodeAct](https://reme.agentscope.io/zh/guide/python) 在一次沙箱调用中汇总多份笔记里的待办、去重并写回。无论使用本地目录、SQLite、SSH/SFTP 还是[自定义存储后端](https://reme.agentscope.io/zh/developers/plugins/storage_backend)，Agent 都用同一套 `remefs://` 路径。
- **跨应用、跨会话的多 Agent 协作。** 昨天你用 Codex 排查邮件重复发送的问题，今天换 Claude Code 接手。它可以在同一个 ReMe 工作区[查阅项目摘要](https://reme.agentscope.io/zh/guide/context)，了解哪些原因已经排除、下一步该验证什么，还能沿着引用核对原始对话。
- **可扩展的领域 Context Agent。** 你可以[通过插件接入自定义数据源](https://reme.agentscope.io/zh/developers/plugins/domain_context_agent)，让 Context Agent 结合已有记忆判断哪些变化值得关注。例如，经济数据推迟发布时，[Auto Finance 插件](https://reme.agentscope.io/zh/developers/plugins/auto-finance)可以更新笔记中的发布日期。如果延期会影响你周五要交的报告，它还可以把变化和依据写入个人助手的[提醒收件箱](https://reme.agentscope.io/zh/guide/reminder)。

## 📰 最新动态

- **2026 年 12 月 · ReMe 5 正式发布** — [从记忆基础设施到上下文层](https://reme.agentscope.io/zh/blog/reme5)

## 🚀 快速开始

### 安装

需要 Python 3.11+。

**从 pip 安装**

```bash
python -m pip install "reme-ai[core]"
```

**从源码安装**

可编辑安装默认使用项目指定版本的 `reme-engine`，修改 Python 代码无需重新编译 Rust。

```bash
git clone https://github.com/agentscope-ai/ReMe.git
cd ReMe
python -m pip install -e ".[core]"
```

如果同时修改了 Rust 引擎，准备好 Rust 1.100.1 和链接工具，把最后一条命令换成 `python -m pip install ./rust -e ".[core]"`，即可在编译引擎的同时安装 `reme-ai`。

### 启动 ReMe 服务

在第一个终端启动服务并保持运行。ReMe 默认监听 `127.0.0.1:2333`，将笔记保存在当前目录下的 `.reme/` 工作区。

ReMe 默认启用[上下文层](https://reme.agentscope.io/zh/start/quick_start_context)，监听 [Harness 的会话日志目录](https://reme.agentscope.io/zh/guide/connector)，并调用模型整理新增对话。启动前请[配置模型并确认授权范围](https://reme.agentscope.io/zh/guide/configuration)。

```bash
reme start

# 自定义端口和工作区，使用 SQLite 存储笔记
# reme start \
#   service.port=2444 \
#   workspace_dir=.reme-demo \
#   components.storage.sqlite.backend=sqlite \
#   components.file_system.default.storage=sqlite

# 纯文件服务
# reme start config=file_system
```

### 5 分钟 ReMe Demo

在第二个终端激活同一个 Python 环境。如果使用了上面的自定义端口，请在每条命令中加上 `port=2444`，例如 `reme health_check port=2444`。

**[`reme shell`](https://reme.agentscope.io/zh/guide/reference/jobs#shell) 写入并查找待办事项**

```bash
reme shell <<'SH'
mkdir -p remefs://project/mailer
for file in mon.md tue.md; do
  echo 'TODO trace mail 42' > "remefs://project/mailer/$file"
done
echo 'TODO test retries' >> remefs://project/mailer/tue.md
grep -rn '^TODO ' remefs://project/mailer | head -n 5
SH
```

**输出**

```text
remefs://project/mailer/mon.md:1:TODO trace mail 42
remefs://project/mailer/tue.md:1:TODO trace mail 42
remefs://project/mailer/tue.md:2:TODO test retries
```

**[`reme python`](https://reme.agentscope.io/zh/guide/reference/jobs#python) 打印去重后的两项任务**

```bash
reme python <<'PY'
root = "remefs://project/mailer"
mon = f"{root}/mon.md"
tue = f"{root}/tue.md"
hits = reme.grep("-h", "^TODO ", mon, tue)
tasks = set(hits.splitlines())
for task in sorted(tasks):
    print(task)
PY
```

**输出**

```text
TODO test retries
TODO trace mail 42
```

**[`reme list_context`](https://reme.agentscope.io/zh/guide/reference/jobs#list-context) 查询最近更新的会话摘要**

用 `reme start` 启动服务后，在已授权的 Harness 中完成一轮对话，等 ReMe 生成摘要后再查询。

```bash
reme list_context type=session limit=1
```

**会话条目示例**（`session.items[0]`）

```json
{
  "summary": "Trace mail 42 and test retries.",
  "path": "remefs://session/codex/mail-42",
  "harness": "codex",
  "session_id": "mail-42"
}
```

## 🤝 将 ReMe 接入你的 Agent

保持 ReMe 服务运行，给你的 Harness 安装 [`reme-cli` Skill](reme/builtin/skills/reme-cli_zh/SKILL.md)。Agent 就可以通过 Bash 等终端工具运行 ReMe CLI 命令，读写笔记、查询上下文。

| Harness（官方安装说明） | 如何安装 `reme-cli` |
| --- | --- |
| [Codex CLI](https://developers.openai.com/codex/skills/) | 保存到项目根目录下的 `.agents/skills/reme-cli/SKILL.md` |
| [Claude Code](https://code.claude.com/docs/zh-CN/skills) | 保存到项目根目录下的 `.claude/skills/reme-cli/SKILL.md` |
| [QwenPaw](https://qwenpaw.agentscope.io/docs/skills/?lang=zh) | 用 `qwenpaw skills install` 在目标 Agent 的工作区安装并启用 |

新开会话，让 Agent 使用 `reme-cli` 运行 [`reme health_check`](https://reme.agentscope.io/zh/guide/reference/jobs#health-check)。看到 `healthy` 后，试试让它查找刚才写入的笔记。

> 请用 ReMe 查看 `remefs://project/mailer/` 下的 `mon.md` 和 `tue.md`。哪项待办在两份笔记里都出现了？请给出原文、文件路径和行号。

你应该能在两份笔记的第 1 行看到 `TODO trace mail 42`。

[安装并验证 Skill](https://reme.agentscope.io/zh/start/quick_start_agent#skill) · [CLI](https://reme.agentscope.io/zh/guide/integration) · [MCP](https://reme.agentscope.io/zh/guide/mcp) · [HTTP API](https://reme.agentscope.io/zh/guide/http_api)

## 🧠 ReMe 如何工作？

排查 42 号邮件重复投递时，Agent 用 **ReMeFS** 查测试记录。换一个 Agent 接手时，它可以先读**统一上下文层**维护的摘要，了解上次查到了哪一步，再回到同一批文件核实依据。

### ReMe 文件系统（ReMeFS）

ReMe 把笔记保存为 Markdown 文件。Agent 可以[按关键词、标签或链接查找笔记](https://reme.agentscope.io/zh/guide/memory_search)，再用返回的 `remefs://` 路径读取原文，或用 `reme apply_patch` 修改内容。索引都能从文件重建。

| 要做什么 | `reme` 子命令 |
| --- | --- |
| 读取原文、批量处理笔记 | [`shell`](https://reme.agentscope.io/zh/guide/shell) · [`python`](https://reme.agentscope.io/zh/guide/python) |
| 搜索段落、查看标签、沿链接追溯 | [`search`](https://reme.agentscope.io/zh/guide/reference/jobs#search) · [`list_tags`](https://reme.agentscope.io/zh/guide/reference/jobs#list-tags) · [`traverse`](https://reme.agentscope.io/zh/guide/reference/jobs#traverse) |
| 修改正文、查看或更新文件头 | [`apply_patch`](https://reme.agentscope.io/zh/guide/reference/jobs#apply-patch) · [`list_frontmatter`](https://reme.agentscope.io/zh/guide/reference/jobs#list-frontmatter) · [`update_frontmatter`](https://reme.agentscope.io/zh/guide/reference/jobs#update-frontmatter) |
| 预览图片、上传或下载文件 | [`view_image`](https://reme.agentscope.io/zh/guide/reference/jobs#view-image) · [`upload`](https://reme.agentscope.io/zh/guide/reference/jobs#upload) · [`download`](https://reme.agentscope.io/zh/guide/reference/jobs#download) |

以前面 Demo 里的 `reme shell` 为例，[CLI](reme/reme.py) 把脚本发给 ReMe 服务，服务按 [`shell` 的配置](reme/builtin/config/file_system.yaml)调用 [`ShellStep`](reme/steps/file_system/execution.py)。命令和路径通过权限检查后，[虚拟 Shell](https://reme.agentscope.io/zh/principles/shell_engine) 执行管道。`grep` 逐行找出待办，`head` 取够 5 行就能让上游提前停止搜索。

### 统一上下文层（Context Layer）

昨天，Codex 用同一个消息 ID 重试，收件人只收到一封邮件。今天，重启服务后再测，收件人却收到了两封。Claude Code 接手时，怎么知道昨天的结论有个前提？

1. **采集原文。** [数据连接器](https://reme.agentscope.io/zh/guide/connector)把你授权的 Codex 和 Claude Code 会话中的新消息保存到 `remefs://resource/`。其他数据源可以通过[插件](https://reme.agentscope.io/zh/developers/plugins/)接入。
2. **更新结论。** [Context Agent](https://reme.agentscope.io/zh/principles/context_agent) 对照新消息和已有笔记，把结论修订为“同一进程内可以去重，重启后仍会重复投递”，按需更新 `SUMMARY.md` 和主题笔记，保留原文路径和行号。
3. **跨会话接手。** Claude Code 连接同一个 ReMe 工作区，用 [`reme list_context`](https://reme.agentscope.io/zh/guide/context) 读取有权查看的摘要。需要核实时，可以沿着笔记里的引用找到原文。

| 内置 Context Agent | 记忆范围 | 值得留下什么 |
| --- | --- | --- |
| `auto_memory` | 会话 | 已复现重启后重复投递，下一步检查去重记录。 |
| `auto-project` | [已绑定的项目](https://reme.agentscope.io/zh/guide/project_memory) | 团队决定在解决重复投递前，暂不增加重试次数。 |
| `auto-dream` | 全局 | 用户明确要求今后的测试报告都先写结论。 |

以前面 Demo 中的 `mail-42` 会话为例，先用 `harness` 和 `session_id` 查摘要，再把返回的 `path` 传给 `list_frontmatter` 查看相关笔记。实际使用时，换成你查到的会话信息和目录。

```bash
reme list_context harness=codex session_id=mail-42
reme list_frontmatter path=remefs://session/codex/mail-42
```

**查询已有摘要无需配置模型。** `summary` 是 `SUMMARY.md` 的非空正文。要自动整理新会话，先[配置模型并授权读取会话日志](https://reme.agentscope.io/zh/start/quick_start_context)。首次采集默认从日志末尾开始，请在服务启动后完成一轮新对话。

[查看整理进度](https://reme.agentscope.io/zh/guide/manage_agent#status) · [查询待处理提醒](https://reme.agentscope.io/zh/guide/reminder) · [排查采集问题](https://reme.agentscope.io/zh/guide/connector#check)

## 🤝 社区与贡献

欢迎一起扩展 ReMe，接入更多数据源和存储系统，让不同的 Agent 共享上下文。

| 贡献方向 | 你可以做什么 |
| --- | --- |
| [Context Agent](https://reme.agentscope.io/zh/developers/plugins/domain_context_agent) | 跟踪金融、科研等领域的变化，更新笔记，在关键结论改变时提醒用户。参考 [Auto Finance](https://reme.agentscope.io/zh/developers/plugins/auto-finance)。 |
| [Data Connector](https://reme.agentscope.io/zh/developers/plugins/harness_connector) | 接入更多 Agent Harness 的会话日志和[外部数据源](https://reme.agentscope.io/zh/developers/plugins/domain_context_agent#adapt)。 |
| [Storage Backend](https://reme.agentscope.io/zh/developers/plugins/storage_backend) | 为 ReMeFS 接入新的数据库、对象存储或企业文档系统。 |

也欢迎你开发 ReMe 核心功能、优化性能、补充测试或改进文档。

[提交 Issue](https://github.com/agentscope-ai/ReMe/issues/new/choose) · [开发者指南](https://reme.agentscope.io/zh/developers) · [贡献指南](CONTRIBUTING_ZH.md)

## 📊 评测与研究

| 方向 | 相关资料 |
| --- | --- |
| 导读 | [评测与论文总览](https://reme.agentscope.io/zh/research) |
| 研究论文 | [Remember Me, Refine Me](https://reme.agentscope.io/zh/research/papers/reme) · [ExpG](https://reme.agentscope.io/zh/research/papers/expg) · [HoMe](https://reme.agentscope.io/zh/research/papers/home) |
| 长期记忆与长对话 | [LongMemEval](https://reme.agentscope.io/zh/research/benchmarks/longmemeval) · [BEAM](https://reme.agentscope.io/zh/research/benchmarks/beam) |
| 多模态记忆 | [MemLens](https://reme.agentscope.io/zh/research/benchmarks/memlens) · [MobileMem-Omni](https://reme.agentscope.io/zh/research/benchmarks/mobilemem) |
| 主动助手 | [π-Bench](https://reme.agentscope.io/zh/research/benchmarks/pibench) |
| 文件系统性能 | [Shell 性能评测](https://reme.agentscope.io/zh/research/performance) · [复现实验](https://reme.agentscope.io/zh/research/performance#复现实验) |

## 📚 文档

| 栏目 | 常用文档 |
| --- | --- |
| 快速开始 | [安装与启动](https://reme.agentscope.io/zh/start/installation) · [体验记忆](https://reme.agentscope.io/zh/start/quick_start) · [接入你的 Agent](https://reme.agentscope.io/zh/start/quick_start_agent) · [体验上下文](https://reme.agentscope.io/zh/start/quick_start_context) |
| 工作原理 | [设计与架构](https://reme.agentscope.io/zh/principles/architecture) · [记忆文件系统](https://reme.agentscope.io/zh/principles/memory_fs) · [索引架构](https://reme.agentscope.io/zh/principles/indexes/overview) · [Context Agent](https://reme.agentscope.io/zh/principles/context_agent) |
| 使用手册 | [CLI](https://reme.agentscope.io/zh/guide/integration) · [MCP](https://reme.agentscope.io/zh/guide/mcp) · [HTTP API](https://reme.agentscope.io/zh/guide/http_api) · [Job API](https://reme.agentscope.io/zh/guide/reference/jobs) |
| 操作记忆 | [读写记忆文件](https://reme.agentscope.io/zh/guide/memory_files) · [Shell](https://reme.agentscope.io/zh/guide/shell) · [Python CodeAct](https://reme.agentscope.io/zh/guide/python) · [搜索记忆](https://reme.agentscope.io/zh/guide/memory_search) |
| 使用上下文 | [采集会话](https://reme.agentscope.io/zh/guide/connector) · [查询上下文](https://reme.agentscope.io/zh/guide/context) · [管理项目记忆](https://reme.agentscope.io/zh/guide/project_memory) · [主动提醒](https://reme.agentscope.io/zh/guide/reminder) |
| 配置与部署 | [配置文件](https://reme.agentscope.io/zh/guide/configuration) · [模型配置](https://reme.agentscope.io/zh/guide/model_config) · [部署服务](https://reme.agentscope.io/zh/guide/deployment) · [备份与恢复](https://reme.agentscope.io/zh/guide/backup) · [常见问题](https://reme.agentscope.io/zh/guide/troubleshooting) |
| 开发者 | [跑通第一个插件](https://reme.agentscope.io/zh/developers/plugins/) · [自定义 Job 与 Step](https://reme.agentscope.io/zh/developers/plugins/job_step) · [插件测试与打包](https://reme.agentscope.io/zh/developers/plugins/testing) |
| 提示词 | [Agent 模板](https://reme.agentscope.io/zh/prompts) · [内置 Skills](https://reme.agentscope.io/zh/prompts/skills) · [工具说明](https://reme.agentscope.io/zh/prompts#tool/shell) |
| 博客 | [ReMe 5：从记忆基础设施到上下文层](https://reme.agentscope.io/zh/blog/reme5) |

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

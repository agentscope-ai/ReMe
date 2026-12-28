<h1 align="center">
  <img src="docs/figure/reme_logo.svg" width="38%" alt="ReMe" style="margin-inline: auto">
</h1>

<p align="center" class="reme-badges">
  <a href="https://pypi.org/project/reme-ai/"><img src="https://img.shields.io/badge/python-3.11+-blue" alt="Python Version"></a>
  <a href="https://pypi.org/project/reme-ai/"><img src="https://img.shields.io/badge/PyPI-reme--ai-blue?logo=pypi" alt="reme-ai on PyPI"></a>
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
  <strong>ReMe: Memory Management Kit for Agents - Remember Me, Refine Me.</strong>
</p>

## 💡 ReMe 是什么？

如今的 AI 模型已经很聪明了，但在对话中，它们往往缺少**完整、及时更新的个人上下文**。有了良好的上下文管理，即使切换工具或开启新会话，你也不用反复交代个人偏好、项目进展和以往的工作。

**ReMe** 将聊天记忆扩展为**个人上下文层（Personal Context Layer）**。它为个人 AI 助手打下基础，也让团队和企业的 Agent 能长期积累和复用上下文。

- **管理什么（[统一上下文层](https://reme.agentscope.io/zh/principles/context_agent)）** — ReMe 汇集来自**不同 Agent Harness**（如 Codex、Claude Code、OpenClaw）的会话。可扩展的数据连接器还能接入**对话之外的信息**，包括会议记录、屏幕内容、新闻、日历和 GitHub 动态。ReMe 支持**多种模态**（文本、图像和视频转写稿）。
- **如何操作（[记忆基础设施 · ReMeFS](https://reme.agentscope.io/zh/principles/memory_fs)）** — ReMe 将记忆保存为 Markdown 文件（*Memory as File*）。Agent 可以用 **[Shell](https://reme.agentscope.io/zh/guide/shell)** 命令和 **[Python](https://reme.agentscope.io/zh/guide/python)** 代码，直接查看、分析和更新 `remefs://` 路径下的记忆文件。

<img src="docs/figure/reme-overview-animated.svg" width="100%" alt="ReMe 架构图。remefs:// 路径下的存储后端可以替换，Shell 和 Python 可操作记忆文件，索引可从文件重建。数据连接器接入多种来源，Context Agent 主动更新上下文，多个 AI Agent 共享访问。">

## ✨ 为什么用 ReMe？

| 维度 | 传统记忆框架 | ReMe |
| :--- | :--- | :--- |
| **操作接口** | 固定的增删改查接口 | 用 **Shell 和 Python** 操作 `remefs://` 下的文件 |
| **记忆载体** | 向量数据库或图数据库 | **Markdown 文件**，所有索引均可重建 |
| **上下文范围** | 单个 Agent 的对话 | **跨 Agent 会话**和外部数据 |
| **记忆更新** | 查询时才检索记忆 | **主动整理记忆**，注明来源并按需提醒 |
| **存储方式** | 绑定单一后端 | **本地优先**（文件、SQLite、SSH/SFTP、自定义后端） |

- **记忆即文件，文件即记忆。** 你可以直接编辑或移动 Agent 写的 [Markdown 笔记](https://reme.agentscope.io/zh/guide/memory_files)。把自己的笔记放进工作区，Agent 就能按[正文、标签或链接](https://reme.agentscope.io/zh/guide/memory_search)查找。所有索引都可以从文件重建。
- **像管理代码库一样管理上下文。** 用 [Shell](https://reme.agentscope.io/zh/guide/shell) 精确定位到原文的某一行，用 [Python CodeAct](https://reme.agentscope.io/zh/guide/python) 对多份笔记的内容去重或汇总。切换[存储后端](https://reme.agentscope.io/zh/developers/plugins/storage_backend)时，仍可使用相同的 `remefs://` 路径。
- **跨应用、跨会话共享上下文。** 切换工具或开启新会话时，Agent 可以[查看你的偏好和项目进展](https://reme.agentscope.io/zh/guide/context)，继续上次的工作。
- **面向特定领域的 Context Agent。** 通过[插件接入你关心的事件](https://reme.agentscope.io/zh/developers/plugins/domain_context_agent)，例如日程安排、新闻和 GitHub 动态。以金融领域的 [Auto Finance](https://reme.agentscope.io/zh/developers/plugins/auto-finance) 为例，它会跟踪市场行情、更新笔记，并[及时发送提醒](https://reme.agentscope.io/zh/guide/reminder)。

## 📰 最新动态

- **2026 年 12 月 · ReMe 5 正式发布** — [从记忆基础设施到上下文层](https://reme.agentscope.io/zh/blog/reme5)

## 🚀 快速开始

在 Linux 或 macOS 上准备 Python 3.11+，打开两个使用同一 Python 环境的终端。

### 1. 安装 ReMe

在**终端一**任选一种方式安装。切换启动模式时无需重新安装。

**从 PyPI 安装**

```bash
pip install "reme-ai[core]"
```

**从源码安装**

```bash
git clone https://github.com/agentscope-ai/ReMe.git
cd ReMe
pip install -e ".[core]"
```

### 2. 启动 ReMe

在**终端一**选择一种模式启动，保持服务运行。

**File System（文件服务）** 支持读写和搜索笔记，无需模型或 API 密钥。想体验下面的 Demo，选这个模式即可。

```bash
reme start config=file_system
```

**Context Agent（默认模式）** 加载 `default.yaml`，包含文件服务。默认情况下，ReMe 会把 Codex 和 Claude Code 的新对话发送给模型生成摘要。启动前请先[配置模型](https://reme.agentscope.io/zh/start/quick_start_context#model)，也可以[只采集一个客户端的对话](https://reme.agentscope.io/zh/start/quick_start_context#start)。

```bash
reme start
```

### 3. 验证服务

在**终端二**进入启动 ReMe 的目录，运行以下命令。

```bash
reme health_check
```

看到 `"ready": true` 后，就可以继续下面的 Demo。笔记默认保存在启动目录下的 `.reme` 中。更多选项见[安装指南](https://reme.agentscope.io/zh/start/installation)。

### 5 分钟 ReMe Demo

**同一封邮件，客户收到了两次。** 你和 Agent 排查了两天。周三换个 Agent 接手，它怎么知道还有哪些事要做？

在**终端二**依次运行下面三段命令，复制时包括末尾的 `SH` 和 `PY`。

**1. 周一和周二，记下两天的待办**

周一，你记下「查 42 号邮件的日志」。周二，日志还没查完，你把它抄到新笔记里，又加了一项「测试超时后的重试」。

```bash
reme shell <<'SH'
dir=remefs://session/demo/mail-42
mkdir -p "$dir"
set -C

check='Check the logs for mail 42'
retry='Test retries after a timeout'
test -f "$dir/mon.md" || echo "$check" > "$dir/mon.md"
test -f "$dir/tue.md" || printf '%s\n' "$check" "$retry" > "$dir/tue.md"
SH
```

**2. 周二下班前，留一份交接清单**

两份笔记里有三行待办。用 [`reme python`](https://reme.agentscope.io/zh/guide/python) 里的 `reme.sort("-u", ...)` 去重，再用 `reme.tee` 把两项任务写进会话摘要 `SUMMARY.md`。

```bash
reme python <<'PY'
root = "remefs://session/demo/mail-42"
tasks = reme.sort("-u", f"{root}/mon.md", f"{root}/tue.md")
if tasks.exit_code or tasks.truncated:
    raise RuntimeError("Incomplete notes")

summary = f"{root}/SUMMARY.md"
if reme.test("-e", summary).exit_code == 1:
    saved = reme.tee(summary, stdin=tasks)
    if saved.exit_code or summary not in saved.changed_paths:
        raise RuntimeError(saved.stderr)
PY
```

前两步成功时没有输出。重复运行会跳过已有的笔记和摘要。

**3. 周三，换个 Agent 接着做**

新 Agent 连接同一个 ReMe 服务后，用 [`reme list_context`](https://reme.agentscope.io/zh/guide/reference/jobs#list-context) 就能读到昨天留下的清单。

```bash
reme list_context
```

在新工作区里，`session.items` 会列出这次会话。如果列表暂时为空，等几秒再查一次。

```json
[
  {
    "harness": "demo",
    "session_id": "mail-42",
    "path": "remefs://session/demo/mail-42",
    "summary": "Check the logs for mail 42\nTest retries after a timeout"
  }
]
```

接手的 Agent 现在知道要查哪封邮件、测哪种情况。想继续排查？[用 Shell 和 Python 查出邮件为什么发了两次](https://reme.agentscope.io/zh/start/quick_start)。

如需自动整理新会话，先停止文件服务，再按指南[配置模型并选择允许读取的日志](https://reme.agentscope.io/zh/start/quick_start_context)。

## 🔌 将 ReMe 接入你的 Agent

保持 ReMe 服务运行，按[安装指南](https://reme.agentscope.io/zh/start/quick_start_agent#skill)给 Agent 安装 [`reme-cli` Skill](reme/builtin/skills/reme-cli_zh/SKILL.md)，即可通过 Bash 执行 `reme` 命令。

| Harness | Skill 安装位置 | Skill 安装文档（官方） |
| --- | --- | --- |
| Codex CLI | 项目根目录下的 `.agents/skills/reme-cli/SKILL.md` | [在项目中安装 Skill](https://developers.openai.com/codex/skills/) |
| Claude Code | 项目根目录下的 `.claude/skills/reme-cli/SKILL.md` | [选择 Skill 安装位置](https://code.claude.com/docs/zh-CN/skills) |
| QwenPaw | 目标 Agent 的工作区（用 `qwenpaw skills install` 安装） | [安装并启用 Skill](https://qwenpaw.agentscope.io/docs/skills/?lang=zh) |

## 🧠 ReMe 如何工作？

**ReMeFS 负责存储和访问记忆，统一上下文层负责持续整理和共享记忆。** 两层共用同一组 Markdown 文件，Agent 随时可以回到原文核实依据。

### ReMe 文件系统（ReMeFS）

Agent 通过 `remefs://` 路径读写笔记，也可以[按关键词、标签或链接查找原文](https://reme.agentscope.io/zh/guide/memory_search)，再用 `reme apply_patch` 修改内容。ReMe 可以从文件重建所有索引。

| 要做什么 | `reme` 子命令 |
| --- | --- |
| 读取原文、批量处理笔记 | [`shell`](https://reme.agentscope.io/zh/guide/shell) · [`python`](https://reme.agentscope.io/zh/guide/python) |
| 搜索段落、查看标签、沿链接追溯 | [`search`](https://reme.agentscope.io/zh/guide/reference/jobs#search) · [`list_tags`](https://reme.agentscope.io/zh/guide/reference/jobs#list-tags) · [`traverse`](https://reme.agentscope.io/zh/guide/reference/jobs#traverse) |
| 修改正文、查看或更新文件头 | [`apply_patch`](https://reme.agentscope.io/zh/guide/reference/jobs#apply-patch) · [`list_frontmatter`](https://reme.agentscope.io/zh/guide/reference/jobs#list-frontmatter) · [`update_frontmatter`](https://reme.agentscope.io/zh/guide/reference/jobs#update-frontmatter) |
| 预览图片、上传或下载文件 | [`view_image`](https://reme.agentscope.io/zh/guide/reference/jobs#view-image) · [`upload`](https://reme.agentscope.io/zh/guide/reference/jobs#upload) · [`download`](https://reme.agentscope.io/zh/guide/reference/jobs#download) |

### 统一上下文层（Context Layer）

周二，你用 Codex 测试邮件重试。用同一个消息 ID 重发邮件，服务重启前收件人只收到一封，重启后却收到两封。

1. **采集原文。** [数据连接器](https://reme.agentscope.io/zh/guide/connector)将授权的 Codex 会话中的新消息保存到 `remefs://resource/`。
2. **更新摘要。** [Context Agent](https://reme.agentscope.io/zh/principles/context_agent) 将“服务重启后去重失效”写入 `SUMMARY.md`，并在笔记中引用两次测试记录。
3. **跨会话接手。** Claude Code 用 [`reme list_context`](https://reme.agentscope.io/zh/guide/context) 读取摘要，核对原文，接着排查原因。

`reme start` 默认加载文件系统和三个整理助手，并通过依赖加载上下文、助手框架和会话采集。`reme plugin list` 列出已安装的插件，`reme config explain` 展示实际选择和对外开放的 Job。

| 数据连接器 | 采集内容 | 启用方式 |
| --- | --- | --- |
| [Harness watcher（JSONL）](https://reme.agentscope.io/zh/guide/connector#start) | Codex 和 Claude Code 的会话 | `default` 预设默认开启 |
| [Harness watcher（SQLite）](https://reme.agentscope.io/zh/guide/connector#sqlite) | OpenClaw 和 Hermes 的会话 | 默认关闭，可按来源单独开启 |
| [屏幕采集](reme/builtin/config/connector.yaml) | 画面变化时保存 PNG 截图 | `connector` 预设默认关闭 |
| [Auto Finance](https://reme.agentscope.io/zh/developers/plugins/auto-finance) | 财经新闻和经济数据发布日历 | 可选插件 |

获得录屏权限后，运行 `reme start config=connector jobs.connector-screenshot.capture_screen.enabled=true` 可每五分钟采集一次屏幕。画面发生变化时，ReMe 将截图保存到 `remefs://resource/screenshots/`。截图不会发送给 Context Agent，默认在最后一次采到该画面 3 天后清理。

| 内置 Context Agent | 记忆范围 | 值得留下什么 |
| --- | --- | --- |
| `auto_memory` | 会话 | 已复现重启后重复投递，下一步检查去重记录。 |
| `auto-project` | [已绑定的项目](https://reme.agentscope.io/zh/guide/project_memory) | 团队决定在解决重复投递前，暂不增加重试次数。 |
| `auto-dream` | 全局 | 用户明确要求今后的测试报告都先写结论。 |

[自动整理会话](https://reme.agentscope.io/zh/start/quick_start_context) · [查看整理进度](https://reme.agentscope.io/zh/guide/manage_agent#status) · [查询待处理提醒](https://reme.agentscope.io/zh/guide/reminder) · [排查采集问题](https://reme.agentscope.io/zh/guide/connector#check)

## 🤝 社区与贡献

使用文件系统和上下文层时，直接 `from reme import ReMe`。要开发有独立命令行、插件和访问凭据的应用，请用 `from reme.app import Application`，参考 [FlowLLM 开发指南](https://flowllm-ai.github.io/flowllm/zh/)。

欢迎为 ReMe 开发插件和核心功能、优化性能、补充测试或改进文档。

| 贡献方向 | 你可以做什么 |
| --- | --- |
| [Context Agent](https://reme.agentscope.io/zh/developers/plugins/domain_context_agent) | 开发面向特定领域的助手，例如 [Auto Finance](https://reme.agentscope.io/zh/developers/plugins/auto-finance)。 |
| [Data Connector](https://reme.agentscope.io/zh/developers/plugins/harness_connector) | 接入其他 Agent 的会话日志和[外部数据源](https://reme.agentscope.io/zh/developers/plugins/domain_context_agent#adapt)。 |
| [Storage Backend](https://reme.agentscope.io/zh/developers/plugins/storage_backend) | 为 ReMeFS 接入数据库、对象存储或企业文档系统。 |
| [Job & Step](https://reme.agentscope.io/zh/developers/plugins/job_step) | 为 CLI、HTTP 和 MCP 添加自定义命令，例如用 `mail_status` 查询邮件状态。 |

[提交 Issue](https://github.com/agentscope-ai/ReMe/issues/new/choose) · [开发者指南](https://reme.agentscope.io/zh/developers) · [贡献指南](CONTRIBUTING_ZH.md)

## 📑 研究论文

| 方法 | 研究方向 | 论文标题 | 参考代码 |
| --- | --- | --- | --- |
| [ReMe](https://reme.agentscope.io/zh/research/papers/reme) | 过程记忆 | [Remember Me, Refine Me: A Dynamic Procedural Memory Framework for Experience-Driven Agent Evolution](https://aclanthology.org/2026.findings-acl.829/) | [`20b37414`](https://github.com/agentscope-ai/ReMe/tree/20b37414cbb0e0dde9a38d08f2aa59edc5af0515/reme/memory/vector_based/procedural) |
| [ExpG](https://reme.agentscope.io/zh/research/papers/expg) | 工具使用 | [Towards Robust Tool Use in Agents via Experience-Driven Adaptive Guidance](https://arxiv.org/abs/2608.03403) | [`02256ff1`](https://github.com/agentscope-ai/ReMe/tree/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/toolmemory) |
| [HoMe](https://reme.agentscope.io/zh/research/papers/home) | 记忆系统优化 | [HoMe: Toward Practical Harness Optimization of Memory Systems for Personal Assistants](https://arxiv.org/abs/2611.34624) | [`02256ff1`](https://github.com/agentscope-ai/ReMe/tree/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/home) |

## 📊 评测结果

以下历史结果仅适用于所列代码版本和[评测设置](https://reme.agentscope.io/zh/research)。

| 评测 | 评测结果 | 代码 |
| --- | --- | --- |
| [LongMemEval](https://reme.agentscope.io/zh/research/benchmarks/longmemeval) | HoMe 将 `cleaned-s` 留出集（250 题）的准确率从 88.8% 提至 **91.6%**。 | [`02256ff1`](https://github.com/agentscope-ai/ReMe/tree/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/longmemeval) |
| [BEAM](https://reme.agentscope.io/zh/research/benchmarks/beam) | 100K token 组（400 题）的二元通过率为 **62.0%**，1M 组（700 题）为 **60.9%**。 | [`02256ff1`](https://github.com/agentscope-ai/ReMe/tree/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/beam) |
| [MemLens](https://reme.agentscope.io/zh/research/benchmarks/memlens) | Qwen3.8-Max 使用 ReMe Image 时准确率为 **72.49%**，使用完整历史时为 65.61%（256K，189 题）。 | [`02256ff1`](https://github.com/agentscope-ai/ReMe/tree/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/memlens) |
| [MobileMem-Omni](https://reme.agentscope.io/zh/research/benchmarks/mobilemem) | Qwen3.8-Max 使用 ReMe Image 时准确率为 **60.69%**，使用完整历史时为 46.81%（1,333 道视觉题）。 | [`02256ff1`](https://github.com/agentscope-ai/ReMe/tree/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/mobilemem) |
| [π-Bench](https://reme.agentscope.io/zh/research/benchmarks/pibench) | 在 5 种模拟用户场景下，ReMe 的主动性得分（PROC）为 **0.580**。 | [`02256ff1`](https://github.com/agentscope-ai/ReMe/tree/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/pibench) |
| [Shell](https://reme.agentscope.io/zh/research/performance) | Linux 上 `rg` 搜索（16 × 1 KiB）的耗时中位数为 Bash **3.78 ms**、Local **3.74 ms**、SQLite **3.34 ms**。 | [`402a032a`](https://github.com/agentscope-ai/ReMe/tree/402a032ae85ff3cb10d363b9488e7f17b1ceee13/reme) |

在 22 个测试用例中，Bash、Local 和 SQLite 的结果均一致。[复现 Shell 评测](https://reme.agentscope.io/zh/research/performance#复现实验)

## 📚 文档

| 栏目 | 常用文档 |
| --- | --- |
| 快速开始 | [安装与启动](https://reme.agentscope.io/zh/start/installation) · [体验记忆](https://reme.agentscope.io/zh/start/quick_start) · [接入你的 Agent](https://reme.agentscope.io/zh/start/quick_start_agent) · [体验上下文](https://reme.agentscope.io/zh/start/quick_start_context) |
| 工作原理 | [设计与架构](https://reme.agentscope.io/zh/principles/architecture) · [记忆文件系统](https://reme.agentscope.io/zh/principles/memory_fs) · [索引架构](https://reme.agentscope.io/zh/principles/indexes/overview) · [Context Agent](https://reme.agentscope.io/zh/principles/context_agent) |
| 接入与 API | [CLI](https://reme.agentscope.io/zh/guide/integration) · [MCP](https://reme.agentscope.io/zh/guide/mcp) · [HTTP API](https://reme.agentscope.io/zh/guide/http_api) · [Job API](https://reme.agentscope.io/zh/guide/reference/jobs) |
| 文件与记忆 | [工作区与存储](https://reme.agentscope.io/zh/guide/file_system) · [读写笔记](https://reme.agentscope.io/zh/guide/memory_files) · [搜索笔记](https://reme.agentscope.io/zh/guide/memory_search) · [Shell](https://reme.agentscope.io/zh/guide/shell) · [Python CodeAct](https://reme.agentscope.io/zh/guide/python) |
| 上下文管理 | [查询摘要](https://reme.agentscope.io/zh/guide/context) · [采集会话](https://reme.agentscope.io/zh/guide/connector) · [绑定项目目录](https://reme.agentscope.io/zh/guide/project_memory) · [管理后台助手](https://reme.agentscope.io/zh/guide/manage_agent) · [主动提醒](https://reme.agentscope.io/zh/guide/reminder) |
| 配置与部署 | [配置文件](https://reme.agentscope.io/zh/guide/configuration) · [模型配置](https://reme.agentscope.io/zh/guide/model_config) · [部署服务](https://reme.agentscope.io/zh/guide/deployment) · [常见问题](https://reme.agentscope.io/zh/guide/troubleshooting) |
| 开发者 | [跑通第一个插件](https://reme.agentscope.io/zh/developers/plugins/) · [自定义 Job 与 Step](https://reme.agentscope.io/zh/developers/plugins/job_step) · [插件测试与打包](https://reme.agentscope.io/zh/developers/plugins/testing) |
| 提示词 | [Agent 模板](https://reme.agentscope.io/zh/prompts) · [内置 Skills](https://reme.agentscope.io/zh/prompts/skills) · [工具说明](https://reme.agentscope.io/zh/prompts#tool/shell) |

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

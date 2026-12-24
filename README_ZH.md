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
  <strong>ReMe: Memory Management Kit for Agents - Remember Me, Refine Me.</strong>
</p>

## 💡 ReMe 是什么？

今天的 AI 模型已经足够聪明，但在对话中，它们往往缺少**完整且及时更新的个人上下文**。有了良好的上下文管理，每次换工具或开启新会话时，你就不用再从头交代自己的偏好、项目进展和过去做过的工作。

**ReMe 5** 在对话记忆的基础上构建了**个人上下文层（Personal Context Layer）**。它为个人 AI 助手提供基础，也让团队和企业中的 Agent 能够长期积累和复用上下文。这次升级主要体现在两个方面。

- **管理什么（[统一上下文层](https://reme.agentscope.io/zh/principles/context_agent)）** — ReMe 把分散在对话中的信息整理成持续更新的上下文。通过可扩展的数据连接器，它可以汇集**多个 Agent**（`Claude Code`、`Codex`、`OpenClaw` 等）的会话，接入**对话之外的信息**（会议、屏幕内容、新闻、日历和 GitHub 动态），并处理**多种形式的内容**（文本、图片和视频字幕）。
- **如何操作（[记忆基础设施 · ReMeFS](https://reme.agentscope.io/zh/principles/memory_fs)）** — ReMe 5 延续了 ReMe 4 的 *Memory as File* 理念，提供原生的可编程文件操作。借助模型的编程能力，Agent 可以通过 `remefs://` 路径，直接用 **[Shell](https://reme.agentscope.io/zh/guide/shell)** 命令和 **[Python](https://reme.agentscope.io/zh/guide/python)** 代码查看、分析和更新 Markdown 格式的记忆。

<img src="docs/figure/reme-overview-animated.svg" width="100%" alt="ReMe 架构图。remefs:// 路径下的存储后端可以替换，Shell 和 Python 可操作记忆文件，索引可从文件重建。数据连接器接入多种来源，Context Agent 主动更新上下文，多个 AI Agent 共享访问。">

## ✨ 为什么用 ReMe？

| 维度 | 传统记忆框架 | ReMe |
| :--- | :--- | :--- |
| **操作接口** | 固定的增删改查接口或 `search(top_k)` | 通过 `remefs://` 路径使用 **Shell 命令和 Python 代码** |
| **记忆以什么为准** | 难以直接查看的向量数据库或图数据库 | **Markdown 纯文本文件**，所有索引均可重建 |
| **上下文范围** | 单个 Agent 的聊天记录 | 通过数据连接器汇集**多个 Agent 的会话和外部数据** |
| **更新方式** | 查询时才检索已有记忆 | **主动整理**上下文，更新时注明来源，按需发送提醒 |
| **存储方式** | 绑定单一云服务或数据库 | **本地优先的虚拟文件系统**，支持本地文件、SQLite、SSH/SFTP 和自定义后端 |

- **Memory as File, File as Memory。** 你可以直接编辑、备份或迁移 Agent 写的 [Markdown 笔记](https://reme.agentscope.io/zh/guide/memory_files)。把自己的笔记放进工作区，Agent 就能按[正文、标签或链接](https://reme.agentscope.io/zh/guide/memory_search)查找。所有索引都可以从文件重建。
- **像操作代码库一样处理上下文。** 用 [Shell](https://reme.agentscope.io/zh/guide/shell) 精确定位原文所在的行，用 [Python CodeAct](https://reme.agentscope.io/zh/guide/python) 跨多份笔记汇总信息、去除重复项。切换[存储后端](https://reme.agentscope.io/zh/developers/plugins/storage_backend)时，仍可使用相同的 `remefs://` 路径。
- **跨应用、跨会话共享。** **Claude Code、Codex、OpenClaw** 等 Agent 可以共享上下文，切换工具时无需重复交代背景。一次会话中记录的偏好和项目进展，[下次会话可以接着用](https://reme.agentscope.io/zh/guide/context)。
- **面向特定领域的 Context Agent。** 通过[插件接入你关心的事件](https://reme.agentscope.io/zh/developers/plugins/domain_context_agent)，从日历变更、新闻到 GitHub 动态。金融领域的示例插件 [Auto Finance](https://reme.agentscope.io/zh/developers/plugins/auto-finance) 会跟踪市场行情、更新笔记，并在需要时[及时提醒你](https://reme.agentscope.io/zh/guide/reminder)。

## 📰 最新动态

- **2026 年 12 月 · ReMe 5 正式发布** — [从记忆基础设施到上下文层](https://reme.agentscope.io/zh/blog/reme5)

## 🚀 快速开始

### 安装

需要 Python 3.11+。

```bash
python -m pip install "reme-ai[core]"
```

<details>
<summary>从源码安装</summary>

可编辑安装会自动使用项目指定版本的 `reme-engine`，修改 Python 代码无需重新编译 Rust。

```bash
git clone https://github.com/agentscope-ai/ReMe.git
cd ReMe
python -m pip install -e ".[core]"
```

</details>

### 启动 ReMe 服务

体验下方 Demo 时，在终端一启动**文件服务**并保持运行。无需配置模型，即可读写笔记、运行 Shell 和 Python、查询已有摘要。

```bash
reme start config=file_system
```

如果还想自动生成新会话的摘要，请先[配置模型并授权读取会话日志](https://reme.agentscope.io/zh/start/quick_start_context)，再改用以下命令启动**完整服务**。

```bash
reme start
```

### 5 分钟 ReMe Demo

周一记下了“追踪 42 号邮件”。周二这件事还没做完，又多了一项“测试重试”。在**终端二**运行下面的命令，把两天的待办去重后写入一份模拟会话摘要。

**1. 用 [`reme shell`](https://reme.agentscope.io/zh/guide/reference/jobs#shell) 写两份笔记**

用管道 `|` 把第一项待办传给 `tee`，写入 `mon.md`，再用 `>` 把同一项写入 `tue.md`。用 `>>` 给周二追加一项。

```bash
reme shell <<'SH'
dir=remefs://session/demo/mail-42
if [ ! -d "$dir" ]; then
  mkdir -p "$dir"
  echo 'TODO trace mail 42' | tee "$dir/mon.md" > "$dir/tue.md"
  echo 'TODO test retries' >> "$dir/tue.md"
fi
SH
```

**2. 用 [`reme python`](https://reme.agentscope.io/zh/guide/reference/jobs#python) 去重并写入会话摘要**

`--create-only` 只新建 `SUMMARY.md`，重复运行时保留已有摘要。

```bash
reme python <<'PY'
root = "remefs://session/demo/mail-42"
notes = reme.cat(f"{root}/mon.md", f"{root}/tue.md")
tasks = sorted(set(notes.splitlines()))
summary = "\n".join(f"- {task}" for task in tasks)
reme.tee("--create-only", f"{root}/SUMMARY.md", stdin=summary)
PY
```

**3. 用 [`reme list_context`](https://reme.agentscope.io/zh/guide/reference/jobs#list-context) 读回摘要**

```bash
reme list_context
```

**返回的会话列表（`session.items`，以空工作区为例）**

```json
[
  {
    "harness": "demo",
    "session_id": "mail-42",
    "path": "remefs://session/demo/mail-42",
    "summary": "- TODO test retries\n- TODO trace mail 42"
  }
]
```

如果列表暂时为空，等索引刷新后再查一次。

## 🔌 将 ReMe 接入你的 Agent

保持 ReMe 服务运行，按[安装指南](https://reme.agentscope.io/zh/start/quick_start_agent#skill)给 Agent 安装 [`reme-cli` Skill](reme/builtin/skills/reme-cli_zh/SKILL.md)，即可通过 Bash 执行 `reme` 命令。

| Harness | Skill 安装文档（官方） |
| --- | --- |
| Codex CLI | [在项目中安装 Skill](https://developers.openai.com/codex/skills/) |
| Claude Code | [选择 Skill 安装位置](https://code.claude.com/docs/zh-CN/skills) |
| QwenPaw | [安装并启用 Skill](https://qwenpaw.agentscope.io/docs/skills/?lang=zh) |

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

| 内置 Context Agent | 记忆范围 | 值得留下什么 |
| --- | --- | --- |
| `auto_memory` | 会话 | 已复现重启后重复投递，下一步检查去重记录。 |
| `auto-project` | [已绑定的项目](https://reme.agentscope.io/zh/guide/project_memory) | 团队决定在解决重复投递前，暂不增加重试次数。 |
| `auto-dream` | 全局 | 用户明确要求今后的测试报告都先写结论。 |

[自动整理会话](https://reme.agentscope.io/zh/start/quick_start_context) · [查看整理进度](https://reme.agentscope.io/zh/guide/manage_agent#status) · [查询待处理提醒](https://reme.agentscope.io/zh/guide/reminder) · [排查采集问题](https://reme.agentscope.io/zh/guide/connector#check)

## 🤝 社区与贡献

欢迎为 ReMe 开发插件和核心功能、优化性能、补充测试或改进文档。

| 贡献方向 | 你可以做什么 |
| --- | --- |
| [Context Agent](https://reme.agentscope.io/zh/developers/plugins/domain_context_agent) | 开发面向特定领域的助手，例如 [Auto Finance](https://reme.agentscope.io/zh/developers/plugins/auto-finance)。 |
| [Data Connector](https://reme.agentscope.io/zh/developers/plugins/harness_connector) | 接入其他 Agent 的会话日志和[外部数据源](https://reme.agentscope.io/zh/developers/plugins/domain_context_agent#adapt)。 |
| [Storage Backend](https://reme.agentscope.io/zh/developers/plugins/storage_backend) | 为 ReMeFS 接入数据库、对象存储或企业文档系统。 |
| [Job & Step](https://reme.agentscope.io/zh/developers/plugins/job_step) | 为 CLI、HTTP 和 MCP 添加自定义命令，例如用 `mail_status` 查询邮件状态。 |

[提交 Issue](https://github.com/agentscope-ai/ReMe/issues/new/choose) · [开发者指南](https://reme.agentscope.io/zh/developers) · [贡献指南](CONTRIBUTING_ZH.md)

## 📊 评测与研究

[评测与论文总览](https://reme.agentscope.io/zh/research)收录了早期版本的五项记忆与上下文评测，以及 ReMe 5 的 Shell 性能测试。

| 方向 | 相关资料 | 参考代码 |
| --- | --- | --- |
| 研究论文 | [Remember Me, Refine Me](https://reme.agentscope.io/zh/research/papers/reme) | [`20b37414`](https://github.com/agentscope-ai/ReMe/tree/20b37414cbb0e0dde9a38d08f2aa59edc5af0515) |
| 研究论文 | [ExpG](https://reme.agentscope.io/zh/research/papers/expg) · [HoMe](https://reme.agentscope.io/zh/research/papers/home) | [`02256ff1`](https://github.com/agentscope-ai/ReMe/tree/02256ff185ab60c0c04fa9a37a33b758ff2ce606) |
| 长期记忆与长对话 | [LongMemEval](https://reme.agentscope.io/zh/research/benchmarks/longmemeval) · [BEAM](https://reme.agentscope.io/zh/research/benchmarks/beam) | [`02256ff1`](https://github.com/agentscope-ai/ReMe/tree/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark) |
| 多模态记忆 | [MemLens](https://reme.agentscope.io/zh/research/benchmarks/memlens) · [MobileMem-Omni](https://reme.agentscope.io/zh/research/benchmarks/mobilemem) | [`02256ff1`](https://github.com/agentscope-ai/ReMe/tree/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark) |
| 主动助手 | [π-Bench](https://reme.agentscope.io/zh/research/benchmarks/pibench) | [`02256ff1`](https://github.com/agentscope-ai/ReMe/tree/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/pibench) |
| 文件系统性能 | [Shell 性能评测](https://reme.agentscope.io/zh/research/performance) · [复现实验](https://reme.agentscope.io/zh/research/performance#复现实验) | [`402a032a`](https://github.com/agentscope-ai/ReMe/tree/402a032ae85ff3cb10d363b9488e7f17b1ceee13/reme) |

## 📚 文档

| 栏目 | 常用文档 |
| --- | --- |
| 快速开始 | [安装与启动](https://reme.agentscope.io/zh/start/installation) · [体验记忆](https://reme.agentscope.io/zh/start/quick_start) · [接入你的 Agent](https://reme.agentscope.io/zh/start/quick_start_agent) · [体验上下文](https://reme.agentscope.io/zh/start/quick_start_context) |
| 工作原理 | [设计与架构](https://reme.agentscope.io/zh/principles/architecture) · [记忆文件系统](https://reme.agentscope.io/zh/principles/memory_fs) · [索引架构](https://reme.agentscope.io/zh/principles/indexes/overview) · [Context Agent](https://reme.agentscope.io/zh/principles/context_agent) |
| 接入与 API | [CLI](https://reme.agentscope.io/zh/guide/integration) · [MCP](https://reme.agentscope.io/zh/guide/mcp) · [HTTP API](https://reme.agentscope.io/zh/guide/http_api) · [Job API](https://reme.agentscope.io/zh/guide/reference/jobs) |
| 文件与记忆 | [工作区与存储](https://reme.agentscope.io/zh/guide/file_system) · [读写记忆文件](https://reme.agentscope.io/zh/guide/memory_files) · [搜索记忆](https://reme.agentscope.io/zh/guide/memory_search) · [Shell](https://reme.agentscope.io/zh/guide/shell) · [Python CodeAct](https://reme.agentscope.io/zh/guide/python) |
| 上下文管理 | [查询上下文](https://reme.agentscope.io/zh/guide/context) · [采集会话](https://reme.agentscope.io/zh/guide/connector) · [管理项目记忆](https://reme.agentscope.io/zh/guide/project_memory) · [管理 Context Agent](https://reme.agentscope.io/zh/guide/manage_agent) · [主动提醒](https://reme.agentscope.io/zh/guide/reminder) |
| 配置与部署 | [配置文件](https://reme.agentscope.io/zh/guide/configuration) · [模型配置](https://reme.agentscope.io/zh/guide/model_config) · [部署服务](https://reme.agentscope.io/zh/guide/deployment) · [备份与恢复](https://reme.agentscope.io/zh/guide/backup) · [常见问题](https://reme.agentscope.io/zh/guide/troubleshooting) |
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

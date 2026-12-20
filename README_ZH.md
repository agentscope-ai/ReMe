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

ReMe 是面向 AI Agent 的开源记忆系统。**[ReMe 文件系统](https://reme.agentscope.io/zh/file_system)** 默认在本地用 Markdown 保存记忆。你可以直接编辑这些笔记，Agent 也能用 Shell 或 Python 检索、读写同一份文件。

开启 **[统一上下文层](https://reme.agentscope.io/zh/context)** 后，ReMe 会从你授权的会话中整理出会话进展、项目决策和长期偏好。你可以在 Codex 里开始排查问题，再让 Claude Code 查到下一步该做什么，并回到原文核实依据。

<img src="docs/figure/reme-overview-animated.svg" width="100%" alt="ReMe 采集会话日志，为共享上下文建立索引并发送提醒。Agent 通过 Shell 命令和 Python 读写记忆文件。">

## 为什么用 ReMe？

- **统一的集中式上下文层。** 不同 Agent 共享会话进展、项目决策和长期偏好，换个会话也能接着做。遇到需要你决策的重要变化时，ReMe 可以把提醒和依据写入统一收件箱，由个人助手通知你。→ [跨会话上下文](https://reme.agentscope.io/zh/context) · [主动提醒](https://reme.agentscope.io/zh/reminder)
- **Agent 熟悉的文件系统。** Agent 可以用 Linux 风格的 Shell 命令和管道定位原文，也能用 Python CodeAct 自定义处理逻辑，在一次沙箱调用中完成跨文件检索、去重和写回。→ [Shell](https://reme.agentscope.io/zh/shell) · [Python CodeAct](https://reme.agentscope.io/zh/python)
- **Memory as File, File as Memory。** Markdown 正文保存记忆，YAML frontmatter 记录摘要和标签。BM25 索引、标签索引和链接图都能从文件重建。搜索结果能定位到笔记原文，会话概览还能追溯到对应的会话片段。→ [记忆检索](https://reme.agentscope.io/zh/memory_search) · [会话采集](https://reme.agentscope.io/zh/connector)
- **面向不同领域的 Context Agent。** Context Agent 能结合已有知识理解新动态、更新长期记忆，并判断何时需要主动提醒。例如，[Finance Watch](https://reme.agentscope.io/zh/plugins/finance-watch) 持续跟踪金融新闻和市场行情。欢迎社区贡献更多领域的 Context Agent。→ [构建你的 Context Agent](https://reme.agentscope.io/zh/plugins/domain_context_agent)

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

要运行下面三个示例，请先[配置模型并选择授权的日志目录](https://reme.agentscope.io/zh/configuration)。ReMe 默认监听 Codex 和 Claude Code 会话中的新消息，并将选中的内容发送给模型。在第一个终端启动服务并保持运行。

```bash
reme start

# 自定义监听地址、端口和工作区
# reme start service.host=127.0.0.1 service.port=2444 workspace_dir=./.reme-demo
```

只想试用 Shell 和 Python，可以改用 `reme start config=file_system`，无需模型，也不会采集会话。详见[文件操作快速开始](https://reme.agentscope.io/zh/quick_start)。

### 5 分钟 ReMe Demo

在第二个终端激活同一个 Python 环境。ReMe CLI 默认连接 `127.0.0.1:2333`。使用上面的自定义配置时，给每条命令加上 `host=127.0.0.1 port=2444`。

**[`reme shell`](https://reme.agentscope.io/zh/reference/jobs#shell) 写入并查找待办事项**

```bash
reme shell <<'SH'
mkdir -p remefs://project/mailer
echo 'TODO trace mail 42' > remefs://project/mailer/mon.md
echo 'TODO trace mail 42' > remefs://project/mailer/tue.md
echo 'TODO test retries' >> remefs://project/mailer/tue.md
rg -n '^TODO ' remefs://project/mailer | head -n 5
SH
```

**输出**

```text
remefs://project/mailer/mon.md:1:TODO trace mail 42
remefs://project/mailer/tue.md:1:TODO trace mail 42
remefs://project/mailer/tue.md:2:TODO test retries
```

**[`reme python`](https://reme.agentscope.io/zh/reference/jobs#python) 打印去重后的两项任务**

```bash
reme python <<'PY'
notes = reme.iter_grep("^TODO ", "remefs://project/mailer", glob="*.md")
tasks = sorted({hit.text.strip() for hit in notes})
print("\n".join(tasks))
PY
```

**输出**

```text
TODO test retries
TODO trace mail 42
```

**[`reme list_context`](https://reme.agentscope.io/zh/reference/jobs#list-context) 查询最近一次会话**

```bash
reme list_context type=session limit=1
```

**会话条目示例**（`session.items[0]`）

```json
{
  "description": "Trace mail 42 and test retries with the same message ID.",
  "origin_path": "remefs://auto_memory/codex/mail-42/OVERVIEW.md",
  "harness": "codex",
  "session_id": "mail-42"
}
```

参见[用 `reme apply_patch` 创建笔记](https://reme.agentscope.io/zh/quick_start#notes)和[查询会话概览并核实依据](https://reme.agentscope.io/zh/context)。

<details>
<summary>切换存储后端，保留相同的 remefs:// 路径</summary>

默认把文件保存在本地目录。内置后端还支持 SSH、SFTP 和 SQLite。接入其他数据库需要自定义存储适配器。切换后端不会自动迁移已有文件。要试用 SQLite，先停止当前服务，再启动空工作区，重跑上面的 Shell 和 Python 示例。

```bash
reme start config=file_system workspace_dir=.reme-shell-demo/db \
  components.storage.notes.backend=sqlite \
  components.file_system.default.storage=notes
```

[存储后端与权限](https://reme.agentscope.io/zh/file_system) · [Docker 部署与备份](https://reme.agentscope.io/zh/deployment)

</details>

## 🤝 将 ReMe 接入你的 Agent

保持 ReMe 服务运行，把 [ReMe Skill](reme/builtin/skills/reme_zh/SKILL.md) 保存到 Agent 的技能目录下，路径为 `reme/SKILL.md`。在 Agent 的终端运行 [`reme health_check`](https://reme.agentscope.io/zh/reference/jobs#health-check)，返回 `healthy` 即可通过 CLI 使用 ReMe。

完成上面的演示后，在新会话中试试这句话。

> 用 ReMe 检查 `remefs://project/mailer/` 下的笔记。哪项任务同时出现在 `mon.md` 和 `tue.md` 中？请给出文件路径和行号。

[接入指南](https://reme.agentscope.io/zh/integration) · [HTTP 与 MCP](https://reme.agentscope.io/zh/integration#http-api) · [文件传输](https://reme.agentscope.io/zh/integration#file-transfers)

## 🧠 ReMe 如何工作？

### ReMe File System

Agent 通过 [Shell](https://reme.agentscope.io/zh/shell) 和 [Python CodeAct](https://reme.agentscope.io/zh/python) 读写同一个 `remefs://` 工作区。记忆以 Markdown 文件为准，ReMe 可以从文件重建[全文索引、标签索引和链接图](https://reme.agentscope.io/zh/memory_search)。

| 文件系统 CLI 命令 | 用途 |
| --- | --- |
| [`reme shell`](https://reme.agentscope.io/zh/reference/jobs#shell) | 浏览文件、用 `rg` 匹配原文，或通过管道组合命令。 |
| [`reme python`](https://reme.agentscope.io/zh/reference/jobs#python) | 在沙箱中运行 Python，一次调用即可处理多个文件并保存结果。 |
| [`reme apply_patch`](https://reme.agentscope.io/zh/reference/jobs#apply-patch) | 通过补丁创建、修改或删除文本文件。 |
| [`reme view_image`](https://reme.agentscope.io/zh/reference/jobs#view-image) | 预览工作区中的图片。 |
| [`reme search`](https://reme.agentscope.io/zh/reference/jobs#search) | 按关键词检索相关段落，按标签筛选笔记，或组合使用两种条件。 |
| [`reme list_tags`](https://reme.agentscope.io/zh/reference/jobs#list-tags) | 列出标签及使用每个标签的文件数。 |
| [`reme update_frontmatter`](https://reme.agentscope.io/zh/reference/jobs#update-frontmatter) | 更新 Markdown 笔记的描述或标签，保留正文。 |
| [`reme traverse`](https://reme.agentscope.io/zh/reference/jobs#traverse) | 沿链接查找相关笔记，或反查哪些笔记引用了当前文件。 |
| [`reme upload`](https://reme.agentscope.io/zh/reference/jobs#upload) | 将本地文件或目录上传到 `remefs://`。 |
| [`reme download`](https://reme.agentscope.io/zh/reference/jobs#download) | 将 `remefs://` 中的文件或目录下载到本地。 |

[设计与架构](https://reme.agentscope.io/zh/architecture) · [全部命令和参数](https://reme.agentscope.io/zh/reference/jobs)

### 统一上下文层

开启上下文层后，ReMe 会把你授权的会话整理成共享记忆。

- **采集。** [Harness Watcher](https://reme.agentscope.io/zh/connector) 将 Codex、Claude Code 和其他已接入的 Harness 的新增消息保存到 `resource/`。
- **整理。** 每轮对话结束后，[Context Agent](https://reme.agentscope.io/zh/context_agent) 根据收到的文件路径和行号读取会话片段，将决策、后续任务和证据链接写入 Markdown 概览。
- **回顾。** 用 [`reme list_context`](https://reme.agentscope.io/zh/reference/jobs#list-context) 查找概览。返回的 `origin_path` 有值时，打开对应文件核实依据，继续上次的工作。
- **提醒。** 遇到需要你关注的变化时，获授权的 Agent 可以把[提醒](https://reme.agentscope.io/zh/reminder)和相关依据发到个人助手的收件箱。

`default` 预设内置三个 Context Agent，分别负责[会话、项目和全局记忆](https://reme.agentscope.io/zh/memory)。

| Context Agent | 范围 | 职责 |
| --- | --- | --- |
| `auto_memory` | 会话 | 总结当前进展和下一步任务，方便其他 Agent 接手。 |
| `auto-project` | 项目 | 汇总已绑定工作目录下各次会话中的项目决策和待解决问题。 |
| `auto-dream` | 全局 | 将跨项目的长期偏好记录到 `global/`，并可发送提醒。 |

运行 [`reme manage_agent action=list`](https://reme.agentscope.io/zh/reference/jobs#manage-agent) 可查看当前能管理的 Agent 及其启用状态。

### 跨会话共享上下文

1. [选择授权的会话日志](https://reme.agentscope.io/zh/configuration)。用 `REME_CODEX_SESSIONS` 或 `REME_CLAUDE_PROJECTS` 指定监听目录。需要项目记忆时，再[绑定项目工作目录](https://reme.agentscope.io/zh/context)。
2. 修改配置后重启 ReMe。[首次采集默认从日志末尾开始](https://reme.agentscope.io/zh/connector)，请在启动后用 Codex 或 Claude Code 完成一轮新对话。
3. 运行 [`reme list_context type=session limit=1`](https://reme.agentscope.io/zh/reference/jobs#list-context)。如果没找到会话或概览，请[检查采集和处理进度](https://reme.agentscope.io/zh/troubleshooting)。

个人助手还可以用 [`reme manage_reminder action=list status=pending`](https://reme.agentscope.io/zh/reference/jobs#manage-reminder) 查询[待处理提醒](https://reme.agentscope.io/zh/reminder)。

## 🤝 社区与贡献

- **反馈问题或提出需求。** 先在 [GitHub Issues](https://github.com/agentscope-ai/ReMe/issues) 查找相关讨论。新建 Issue 时，请附上一个简单示例并说明预期行为。
- **开发 [Context Agent](https://reme.agentscope.io/zh/plugins/domain_context_agent)。** 根据你熟悉的领域，定义哪些事件值得记录、何时需要主动提醒。例如，可选插件 [Finance Watch](https://reme.agentscope.io/zh/plugins/finance-watch) 提供的 `finance_watch` 会跟踪财经新闻和行情变化，更新金融笔记，并在重要事件发生时发送提醒。
- **添加 [Harness Connector](https://reme.agentscope.io/zh/plugins/harness_connector)。** 将其他 Agent 的会话日志接入 ReMe，交给现有的 Context Agent 整理。
- **改进代码或文档。** 按照[贡献指南](https://reme.agentscope.io/zh/contributing)配置开发环境、运行检查并提交 Pull Request。

## 研究与评测

我们在一台 Linux 服务器上，对比了 Bash、ReMe Local 和 ReMe SQLite。服务器运行 Alibaba Group Enterprise Linux 7.2（内核 4.19.91），配备两颗 Intel Xeon Platinum 8369B（共 64 核、128 线程）、约 755 GiB 内存。三组数据都放在同一块本地磁盘的 ext4 文件系统上。

测试环境使用 glibc 2.35、Bash 4.2.46、ripgrep 14.1.1、Python 3.12.14 和 SQLite 3.53.4。ReMe 0.5.0 开发版搭配以 release 模式编译的 reme-engine 0.1.3。

### ReMe Shell 和 Linux Bash 的结果一致吗？

在相同的文件上执行 22 个固定脚本，比较标准输出、标准错误、退出码和执行后的文件内容。多文件搜索只统一路径前缀并忽略目录枚举顺序。

| 结果一致性 | Local ↔ Bash | SQLite ↔ Bash | Local ↔ SQLite |
| --- | ---: | ---: | ---: |
| 读取与检索 | 10/10 | 10/10 | 10/10 |
| 管道与控制流 | 7/7 | 7/7 | 7/7 |
| 写入与文件变化 | 5/5 | 5/5 | 5/5 |
| 合计 | 22/22 | 22/22 | 22/22 |

### Local 读小文件快了多少？

**同样读 16 KiB，文件越多，批量读取带来的收益越明显。** 读一个文件时，Local 从 0.98 毫秒降到 0.95 毫秒。分成 64 个文件时，从 27.65 毫秒降到 7.55 毫秒，提速 **3.66 倍**。Bash 读这 64 个文件用时 1.14 毫秒。

四组使用相同的 UTF-8 笔记，在同一组 4 个物理核上轮换执行。每项预热后各测 100 次，包含命令执行和输出传输。Local 提速按改前与改后的中位耗时之比计算，超过 1 表示更快。

| 小文件任务（中位数，毫秒） | Bash | Local 改前 | Local 改后 | SQLite | Local 提速 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 读 128 B | 0.59 | 0.81 | 0.77 | 0.78 | 1.05× |
| 读 1 KiB | 0.55 | 0.87 | 0.82 | 0.79 | 1.06× |
| 读 4 KiB | 0.56 | 0.87 | 0.85 | 0.83 | 1.02× |
| 读 32 KiB | 0.57 | 1.11 | 1.05 | 1.07 | 1.06× |
| 8 KiB 取前 5 行 | 0.60 | 1.29 | 1.31 | 1.38 | 0.99× |
| 8 KiB 取第 61–65 行 | 0.78 | 1.75 | 1.70 | 1.75 | 1.03× |
| 8 KiB 用 rg 搜索 | 1.54 | 2.17 | 1.78 | 1.71 | 1.22× |
| 读 1 × 16 KiB | 0.56 | 0.98 | 0.95 | 0.96 | 1.03× |
| 读 4 × 4 KiB | 0.61 | 2.82 | 1.61 | 1.45 | 1.75× |
| 读 16 × 1 KiB | 0.78 | 8.05 | 2.93 | 2.46 | 2.74× |
| 读 64 × 256 B | 1.14 | 27.65 | 7.55 | 6.30 | 3.66× |
| 用 rg 搜索 4 × 1 KiB | 3.80 | 5.25 | 2.76 | 2.54 | 1.90× |
| 用 rg 搜索 16 × 1 KiB | 3.88 | 13.93 | 4.03 | 3.42 | 3.46× |
| 用 rg 搜索 32 × 1 KiB | 4.06 | 25.10 | 5.46 | 4.58 | 4.60× |

搜索 4 篇笔记时，Local 耗时低于 Bash 加 ripgrep，搜索 16 篇时两者接近。取单篇笔记的前 5 行几乎没有变化。[全部 30 项测试、P95 和原始样本](benchmark/results/small.md)

### 更大的工作负载表现如何？

以下为独立实验。每批绑定 4 个物理核，三组轮换执行。每项测 2 批，每批 30 次。表中是预热后 60 次耗时的中位数和 P95，越低越好。Bash 包含启动外部命令的时间，ReMe 包含解析、权限检查和存储读写的时间。两边都不计常驻进程启动时间。

| 任务（中位数 / P95，毫秒） | Bash | ReMe Local | ReMe SQLite |
| --- | ---: | ---: | ---: |
| 从 4 MiB 日志提取 20 行 | 3.11 / 3.50 | 20.24 / 21.02 | 25.89 / 26.80 |
| 搜索 1,000 篇笔记 | 8.60 / 9.75 | 87.61 / 89.37 | 69.14 / 70.16 |
| 在 4 MiB 日志开头取前 5 条命中 | 2.31 / 2.86 | 3.34 / 3.60 | 5.45 / 6.05 |
| 合并 1,000 篇笔记的待办并去重 | 9.52 / 9.94 | 110.78 / 112.05 | 91.86 / 92.99 |
| 向 4 MiB 日志追加 1 字节 | 0.20 / 0.22 | 14.61 / 17.82 | 33.27 / 35.95 |

**搜索 1,000 篇笔记**时，Local 的中位耗时从 702.36 毫秒降到 87.61 毫秒，SQLite 从 625.06 毫秒降到 69.14 毫秒，分别提速 **8.0×** 和 **9.0×**。优化前每组测 12 次。优化后两者耗时仍是同批 Bash 配合 ripgrep 的 10.2 倍和 8.0 倍。

**每次新启 CLI** 读取 1 KiB 时，Bash、Local 和 SQLite 的中位耗时分别为 1.71、72.89 和 72.91 毫秒。ReMe 包含客户端启动和到本机常驻服务的 HTTP 请求。

[优化前后对照](benchmark/OPTIMIZATION.md) · [评测方法](benchmark/README.md) · [完整环境、命令行耗时和原始数据](benchmark/results/README.md)

## 📚 文档

| 任务 | 指南 |
| --- | --- |
| 快速上手 | [认识 ReMe](https://reme.agentscope.io/zh/introduction) · [快速开始](https://reme.agentscope.io/zh/quick_start) · [设计与架构](https://reme.agentscope.io/zh/architecture) · [配置与授权](https://reme.agentscope.io/zh/configuration) |
| 读写记忆文件 | [文件系统](https://reme.agentscope.io/zh/file_system) · [Shell](https://reme.agentscope.io/zh/shell) · [Python CodeAct](https://reme.agentscope.io/zh/python) · [记忆检索](https://reme.agentscope.io/zh/memory_search) |
| 共享上下文 | [会话采集](https://reme.agentscope.io/zh/connector) · [Context Agent](https://reme.agentscope.io/zh/context_agent) · [记忆范围](https://reme.agentscope.io/zh/memory) · [跨会话查询](https://reme.agentscope.io/zh/context) · [主动提醒](https://reme.agentscope.io/zh/reminder) |
| 接入与扩展 | [接入 Agent](https://reme.agentscope.io/zh/integration) · [插件开发](https://reme.agentscope.io/zh/plugins/) · [Finance Watch](https://reme.agentscope.io/zh/plugins/finance-watch) · [开源贡献](https://reme.agentscope.io/zh/contributing) |
| 查阅参考 | [命令与参数](https://reme.agentscope.io/zh/reference/jobs) · [内置 Skills](https://reme.agentscope.io/zh/reference/skills) · [HTTP 与 MCP](https://reme.agentscope.io/zh/integration#http-api) |
| 部署与维护 | [部署与恢复](https://reme.agentscope.io/zh/deployment) · [问题排查](https://reme.agentscope.io/zh/troubleshooting) |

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

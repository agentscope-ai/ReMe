---
title: 快速开始
description: 用 ReMe CLI 启动服务，通过 reme shell 和 reme apply_patch 读写笔记、搜索原文并核对改动。
---

# 快速开始

把一条发布计划写入工作区，再用 Shell 找到它、更新状态。这个示例无需模型或 API Key。

## 安装

在新的 Python 环境中安装 ReMe。

```bash
python -m pip install reme-ai
```

| 安装命令 | 包含的能力 |
| --- | --- |
| `pip install reme-ai` | `file_system` 预设、CLI、HTTP、MCP、文件操作、搜索、本地和 SQLite 存储，无需 AgentScope |
| `pip install "reme-ai[core]"` | 增加默认 Context Layer、AgentScope、Codex、Claude、SSH、SFTP、联网搜索和地理区域查询 |
| `pip install "reme-ai[core,dev]"` | 增加开发工具和测试依赖 |
| `pip install "reme-ai[core,studio]"` | 完整后端和 Studio 前端，可运行 `reme start config=studio` |

`studio` 单独提供前端资源，`dev` 单独提供开发和测试工具。

从源码运行时，准备好 Rust 工具链，在仓库根目录安装本地引擎和 Python 包。

```bash
python -m pip install ./rust -e .
```

## 启动

在一个终端启动服务并保持运行。默认地址是 `127.0.0.1:2333`。如果端口被占用，在启动命令后加上 `service.port=8181`。

```bash
reme start config=file_system workspace_dir=.reme-quickstart
```

需要自动整理本地会话时，请先查看[预设与模型配置](./configuration.md)，再使用 `reme start`。

在另一个终端使用相同的 Python 环境。CLI 默认通过 HTTP 连接服务，无需配置 MCP。

```bash
reme health_check
reme help
```

`reme help` 会显示当前可用的命令。可以在 [`service.cli_aliases`](./reference/cli.md#cli-aliases) 中配置短名。

## 写入和检索

`remefs://` 是 ReMe 文件系统的根目录。默认本地存储会把这条笔记保存到 `.reme-quickstart/daily/release.md`。补丁头使用相对路径。`Add File` 会覆盖同名文件，请用空工作区练习。

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Add File: daily/release.md
+TODO 发布文档
*** End Patch
PATCH
reme shell cmd="rg -n TODO remefs://daily"
```

Shell 直接搜索文件，返回路径、行号和原文。

```text
remefs://daily/release.md:1:TODO 发布文档
```

需要跨文件查找相关笔记时，用 [`reme search`](./memory_search.md)。给索引留一点更新时间。

```bash
reme search query="发布文档" path=remefs://daily
```

## 更新和核对

将待办标记为已完成，再读回第一行。

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Update File: daily/release.md
@@
-TODO 发布文档
+DONE 发布文档
*** End Patch
PATCH
reme shell cmd="sed -n '1p' remefs://daily/release.md"
```

第一行现在是 `DONE 发布文档`。多处内容相同时，在补丁中加上前后文，指定要改的位置。

## 让 Agent 使用 CLI

让 Agent 在同一环境中运行 `reme help`，再试着执行 `reme shell cmd="cat remefs://daily/release.md"`。可以把 [ReMe 中文 Skill](https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/skills/reme_zh/SKILL.md) 交给 Agent。更多示例见 [CLI 参考](./reference/cli.md)。

客户端只能调用工具时，可选用 [MCP](./services.md#mcp)。上面的读取命令对应 `reme_shell`，参数为 `{"cmd":"cat remefs://daily/release.md"}`。

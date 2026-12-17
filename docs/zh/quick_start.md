---
title: 快速开始
description: 启动 ReMe，用 CLI 写笔记、查原文和修改文件，再通过 HTTP 或 MCP 读取同一份内容。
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
| `pip install reme-ai` | 默认服务、CLI、HTTP、MCP、文件操作、搜索、本地和 SQLite 存储，无需 AgentScope |
| `pip install "reme-ai[core]"` | 增加 AgentScope、Codex、Claude、SSH、SFTP、联网搜索和地理区域查询 |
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
reme start config=default workspace_dir=.reme-quickstart
```

在另一个终端使用相同的 Python 环境。

```bash
reme health_check
reme help
```

`reme help` 会显示当前可用的命令。可以在 [`service.cli_aliases`](./reference/cli.md#cli-aliases) 中配置短名。

## 写入和检索

`remefs://` 是 ReMe 文件系统的根目录。默认本地存储会把这条笔记保存到 `.reme-quickstart/daily/release.md`。

```bash
reme write path=remefs://daily/release.md content="TODO 发布文档"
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
reme edit path=remefs://daily/release.md old=TODO new=DONE
reme read path=remefs://daily/release.md start_line=1 end_line=1
```

返回的 `content` 里能看到 `DONE 发布文档`。`reme write` 默认创建新文件，重复练习时可以换一个文件名。

## 通过 HTTP 或 MCP 读取

CLI 命令 `reme read` 调用的 Job 是 `read`。在默认端口上，可以直接请求同一个 Job。

```bash
curl -s http://127.0.0.1:2333/read \
  -H 'Content-Type: application/json' \
  -d '{"path":"remefs://daily/release.md"}'
```

把 Agent 的 MCP 客户端连接到 `http://127.0.0.1:2333/mcp`。调用 `reme_shell` 并传入 `{"cmd":"cat remefs://daily/release.md"}` 就能读到同一份笔记。修改文本用 [`reme_apply_patch`](./services.md#文件操作)。
要传输本机文件或目录，使用[本地 stdio 接入或 CLI](./services.md#file-transfers)。

更多示例见 [CLI 参考](./reference/cli.md)、[服务与部署](./services.md#mcp) 和[基础配置](./configuration.md)。

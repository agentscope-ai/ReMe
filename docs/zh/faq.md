---
title: 常见问题
description: ReMe 安装、服务、模型、检索、文件和插件问题的快速答案。
---

# 常见问题

## 基础文件操作需要模型 API Key 吗？

不需要。`write`、`read`、`list`、`stat`、BM25 搜索、wikilink 遍历和 `proactive_read` 可以在没有模型凭据时
运行。`auto_memory`、`auto_resource`、`auto_dream` 和 proactive refresh 需要 LLM。

## 关键词搜索需要 Embedding Key 吗？

`search` 用 Rust 为 Markdown 文件评分并找出命中位置，无需模型密钥。Embedding Key 用于调用向量存储的流程。详见[记忆检索](./memory_search.md)。

## 为什么 `reme reindex` 没有发现新文件？

运行 `reme reindex scope=bm25` 会在绑定的 FileSystem 上扫描来源目录。检查新文件的扩展名是否为 `.md`、是否在配置的 `source_dirs` 范围内，以及正文是否包含可检索的文字。

## 怎样使用另一个 workspace？

启动时传入稳定的绝对路径：

```bash
reme start workspace_dir=/absolute/path/to/memory
```

普通 CLI 调用会发现运行服务，不必重复 workspace 参数。

## 端口 2333 被占用怎么办？

不要停止未知监听者。选择另一个端口：

```bash
reme start service.port=8181
```

然后用 `reme find_reme` 确认发现结果。

## 为什么插件安装后仍然没有对应 Job？

安装只让 distribution 在当前 Python 环境中可见。还需要在应用配置中启用：

```bash
reme start plugins='["auto-fin"]'
```

修改安装或启用状态后需要重启已运行的服务。

## 可以直接编辑 workspace 中的 Markdown 吗？

可以。文件是事实源，watcher 会摄取修改。应保留有效 frontmatter、使用完整 workspace-relative wikilink，并避免同时由多个编辑器无条件覆盖同一文件。

## 可以把服务暴露到公网吗？

远程部署可使用 HTTPS，并配置 `REME_API_TOKEN` 或通过平台入口认证。Job 可修改工作区文件，使用 `service.jobs` 可以限制开放的操作。

## 怎样备份和迁移？

停止写入后备份整个 workspace。`session/`、`resource/`、`daily/` 和 `digest/` 是最重要的用户数据；`metadata/` 可以随同备份，也可以从源文件重建。详见[诊断、备份与恢复](./operations.md)。

## Studio 找不到怎么办？

基础 `reme-ai` 包不包含前端资源。安装 `reme-ai[web]` 或 `reme-ai[core]`，或通过 `service.web_static_dir` 指向构建产物。Studio 缺失不会影响 Job API。

## 当前服务到底开放了哪些能力？

运行：

```bash
reme help
reme app_config
```

静态文档描述默认配置；运行服务可能由自定义配置和插件改变。

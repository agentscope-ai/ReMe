---
title: CLI 参考
description: 启动 ReMe，使用命令行调用 Job，并通过 service.cli_aliases 配置短命令。
---

# CLI 参考

命令格式为 `reme ACTION key=value ...`。`ACTION` 可以是 Job 名，也可以是配置中的别名。

## 调用服务

在第一个终端启动服务并保持运行。

```bash
reme start config=file_system
```

在另一个终端写一条笔记，搜索原文，再读回文件。

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Add File: daily/plan.md
+TODO 发布文档
*** End Patch
PATCH
reme shell cmd="rg -n TODO remefs://daily"
reme shell cmd="cat remefs://daily/plan.md"
```

`reme help` 显示当前服务开放的 Job 及其 CLI 别名。`reme list` 返回当前连接的 HTTP 路由或 MCP 工具描述。`reme find_reme` 查看运行中的服务地址和进程号。

## 用标准输入传多行文本 {#stdin}

在 Bash 中，短内容可以继续写成 `cmd="..."`。如果正文有变量、引号或多行缩进，省略对应的参数，用带引号的 HereDoc、管道或文件重定向传入。CLI 根据最终的 Job 名填入一个参数。

| 命令 | 从标准输入读取 | 从本机文件读取的示例 |
| --- | --- | --- |
| `reme shell` | `cmd` | `reme shell < script.sh` |
| `reme python` | `code` | `reme python < script.py` |
| `reme apply_patch` | `patch` | `reme apply_patch < changes.patch` |

下面的例子新建一篇笔记，分别用 Shell 和 Python 查找待办，然后将它标为完成。起始标记加引号，如 `<<'EOF'`，让 `$note` 在 ReMe Shell 里展开。结束标记要单独顶格写。

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Add File: daily/steps.md
+# 计划
+TODO 发布文档
*** End Patch
PATCH

reme shell <<'EOF'
notes=remefs://daily
for note in "$notes"/*.md; do
    hits=$(grep -n '^TODO ' "$note" | head -n 5)
    if [ -n "$hits" ]; then
        printf '%s\n%s\n' "$note" "$hits"
    fi
done
EOF

reme python execution_timeout=10 <<'PY'
for line in reme.cat("remefs://daily/steps.md").text.splitlines():
    if "TODO" in line:
        print(line)
PY

reme apply_patch <<'PATCH'
*** Begin Patch
*** Update File: daily/steps.md
@@
-TODO 发布文档
+DONE 发布文档
*** End Patch
PATCH
reme shell cmd="cat remefs://daily/steps.md"
```

- 显式传入正文参数时，CLI 不读标准输入。`reme shell cmd="cat"` 不会把宿主机的管道转给 `cat`。只把可信命令和脚本交给 `shell` 和 `python`。
- CLI 按 UTF-8 读取输入并保留空白，空输入会报错。补丁的 `Add File` 会覆盖同名文件，每个 `+` 行都带换行。若要精确写入无尾换行的文本，用 `reme shell cmd="printf '%s' '原文' > remefs://daily/raw.txt"`。
- CLI 最多读取 32 MiB。服务端仍执行自己的限制。交互终端缺少正文时会立即提示用法。
- [CLI 别名](#cli-aliases)和 `reme start job=python < script.py` 等本地单次执行都支持标准输入。本地执行使用原始 Job 名。直接调用 MCP 或 HTTP 时，照常把正文放进相应的字符串字段。

## 在 Python 里组合文件命令 {#python-files}

接着上面的例子，把唯一一条已完成任务标成待复核。先取版本，再读正文。只有文件仍是这个版本时，才能写回。

```bash
reme python <<'PY'
path = "remefs://daily/steps.md"
version = reme.stat(path).version
if not version:
    raise ValueError("File version unavailable")
text = reme.cat(path).text
if text.count("DONE ") != 1:
    raise ValueError("Expected one completed task")
updated = reme.sed("s/DONE /REVIEW /", stdin=text).text
reme.tee(path, stdin=updated, expected_version=version)
print(reme.tail(path, n=1).text, end="")
PY
```

- `reme.head(path, n=3).text` 取前三行，`reme.sed("2,4p", path, quiet=True).text` 取第 2 到 4 行。`sed` 只输出结果，局部修改也可用 `reme.apply_patch(patch)`。
- `.text` 返回完整的 UTF-8 文本。命令失败或输出被截断时会报错。需要字节时使用 `.stdout` 并检查 `.truncated`。原始二进制文件用 `reme.read_bytes()` 和 `reme.write_bytes()`。
- `reme.tee(path, stdin=text)` 默认覆盖，`append=True` 追加。`create_only=True` 只新建，不能与追加或版本检查合用。ReMe Shell 对应 `tee`、`tee -a`、`tee --create-only` 和 `tee --expected-version VERSION`。版本冲突时重读并核对。回显截断时文件可能已经写完。
- 查看[如何限制脚本能调用的方法和目录](../configuration.md#python-files)。

## CLI 别名 {#cli-aliases}

CLI 和 HTTP 直接使用 Job 名。下表列出默认 MCP 工具名。使用宿主实际显示的名称。

| Job | CLI 命令 | HTTP 路径 | MCP 工具 |
| --- | --- | --- | --- |
| `apply_patch` | `reme apply_patch` | `/apply_patch` | `reme_apply_patch` |
| `view_image` | `reme view_image` | `/view_image` | `reme_view_image` |
| `shell` | `reme shell` | `/shell` | `reme_shell` |
| `python` | `reme python` | `/python` | `reme_python` |
| `upload` | `reme upload` | `/upload` | `reme_upload` |
| `download` | `reme download` | `/download` | `reme_download` |
| `search` | `reme search` | `/search` | `reme_search` |

CLI 默认使用 HTTP。用 `reme shell` 读写文本，用 `reme apply_patch` 创建、修改和删除文件。多步处理和按版本保存见 [Python 示例](#python-files)。

上传下载使用 `local_path` 和 `remefs_path`。CLI 可追加 `host=… port=…`。MCP 传文件时，在 Agent 本机启动 [`reme mcp`](../services.md#file-transfers)。

在 `custom.yaml` 中给搜索和 Python 各加一个短名。左边是命令，右边是 [Job 名](./jobs.md)。

```yaml
extends: file_system
service:
  cli_aliases:
    recall: search
    py: python
```

停止上一个服务，在第一个终端运行 `reme start config=custom.yaml`。另一个终端会发现运行中的配置。

```bash
reme recall query="发布文档" limit=5
reme py code='print(2 + 3)'
```

- 多个别名可以指向同一个 Job。相同的键会覆盖继承的映射，其他键保留。
- 别名须直接指向 Job，不能占用已有 Job 名或 `start`、`plugins`、`find_reme`、`mcp`、`list`、`upload`、`download` 等内置命令。文件传输使用 `reme upload` 和 `reme download`。
- `service.jobs` 白名单填写 Job 名，例如 `[shell, apply_patch]`。别名只影响 CLI，权限、参数和返回值都由目标 Job 决定。

## 参数与配置

启动时用点号覆盖嵌套配置。参数名可以带 `-` 或 `--`。数组和对象用 JSON。

```bash
reme start config=studio service.port=8181 service.cli_aliases.recall=search
```

`reme version backend=mcp` 默认连接此 HTTP 实例内嵌的 MCP，自动使用其端口和 `mcp_path`。独立 SSE 服务需指定 `transport=sse`。

在另一个终端调用 `studio` 提供的服务信息查询。

```bash
reme service_info fields='["workspace_dir","jobs"]'
```

CLI 优先使用发现的服务配置，找不到时读取本地配置。`backend`、`transport`、`host`、`port`、`timeout`、`command`、`args` 和 `show_metadata` 用于客户端。Shell 和 Python 的执行时限用 `execution_timeout`。

## 单次执行

`reme start job=<Job 名>` 在本地启动应用、执行指定 Job 后退出。命令直接使用已启用的 Job 名，跳过服务发现和端口监听。即使 Job 只允许本地运行，也可以这样调用。远程调用请用 `reme version` 等命令。

```bash
reme start config=file_system job=shell cmd="cat remefs://daily/plan.md"
```

## 插件管理

`reme plugins` 在本机管理插件。完整说明见[插件管理](../plugin_management.md)。

```bash
reme plugins list
reme plugins show auto-fin
reme plugins validate auto-fin
reme plugins install plugins/auto-fin
reme plugins uninstall auto-fin
```

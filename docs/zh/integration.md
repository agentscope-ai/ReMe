# 把 ReMe 接入已有 Agent

让普通会话读取[用户 Skill](./reference/skills.md)，并确认它能在自己的终端找到 `reme`。有终端权限时优先使用 CLI。只有工具调用能力时，选择 MCP。

将 [ReMe Skill](https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/skills/reme_zh/SKILL.md) 保存到客户端的技能目录下，路径为 `reme/SKILL.md`。在 Agent 使用的终端运行 `reme health_check`。完成[快速开始](./quick_start.md)后，在新会话中试试下面的要求。

> 检查 `remefs://project/mailer/` 下的两份笔记。哪项待办出现了两次？列出文件路径和行号。

预期能追溯到 `mon.md` 和 `tue.md` 中相同的 `trace message 42`。如果找不到文件，先确认 Agent 和你使用的是同一个服务地址及工作区。

## 本地运行与远程调用

```bash
reme start config=file_system job=version
reme health_check
reme shell cmd="cat remefs://project/mailer/tue.md"
```

第一条在独立工作区执行一次本地 Job 后退出。后两条需要[快速开始](./quick_start.md)的服务保持运行。连接其他地址时加 `host=… port=…`，令牌通过 `REME_API_TOKEN` 提供。

## 标准输入 {#stdin}

```bash
reme apply_patch < changes.patch
reme python < script.py
```

输入文件由宿主终端读取。请先准备补丁或脚本，避免在命令参数和标准输入中重复传正文。

## HTTP 与 MCP {#http-api}

![三种方式请求同一份上下文](../figure/reme5/hub.svg)

下面的请求用于无令牌的本机服务。配置令牌后需要相应认证。

```bash
curl -sS http://127.0.0.1:2333/shell -H 'Content-Type: application/json' \
  -d '{"cmd":"cat remefs://project/mailer/tue.md"}'
```

网络 MCP 地址为 `http://127.0.0.1:2333/mcp`，调用 `reme_shell`，使用与 HTTP 相同的参数。各接口能看到的 Job 受服务授权和传输方式限制。

## 文件传输 {#file-transfers}

```bash
mkdir -p "$PWD/transfers"
reme download remefs_path=remefs://project/mailer/tue.md local_path="$PWD/transfers/tue.md"
reme upload local_path="$PWD/transfers/tue.md" remefs_path=remefs://project/mailer/copy.md
```

`local_path` 指客户端绝对路径。若 MCP 客户端需要本机文件传输，将 `reme mcp transfer_dir=/绝对路径/transfers` 配作本地 stdio 启动命令，选用已存在的专用目录。网络 MCP 本身不暴露客户端文件传输工具。

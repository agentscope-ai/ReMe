# 采集会话

Codex 和 Claude Code 会把对话写进本机日志。ReMe 从你选定的目录读取新消息，等一轮对话结束后交给后台助手整理。采集本身无需安装 Skill。要让聊天助手主动查询笔记，再看[接入你的 Agent](./quick_start_agent.md)。

## 选好要读的目录 {#start}

先[配置整理对话的模型](./quick_start_context.md#model)。**所选目录里的会话内容可能发给这个模型。** 如果只想手写和查询笔记，启动 `reme start config=file_system` 就够了。

默认同时看下面两个目录。ReMe 要能从运行服务的机器上读到日志。客户端在远程开发机上运行时，先确认文件究竟写在哪台机器上。

| 客户端 | 默认目录 | 从这里往下找哪些文件 | 环境变量 |
| --- | --- | --- | --- |
| Codex | `~/.codex/sessions` | `*/*/*/rollout-*.jsonl` | `REME_CODEX_SESSIONS` |
| Claude Code | `~/.claude/projects` | `*/*.jsonl` | `REME_CLAUDE_PROJECTS` |

在[启动命令](./quick_start_context.md#start)里选一个或两个来源。**只改一个 `root`，另一个来源仍然启用。** 只采集 Codex 时加 `jobs.watch_claude.enabled=false`，只采集 Claude Code 时加 `jobs.watch_codex.enabled=false`。

例如，用 AgentScope 整理指定目录里的 Codex 对话。

```bash
reme start config=default_as jobs.watch_claude.enabled=false \
  components.connector.local_codex.root=/data/codex/sessions
```

如果日志在 `/data/codex/sessions/2026/06/01/rollout-demo.jsonl`，根目录填到 `sessions` 这一层。命令行参数优先于环境变量。更换来源时请使用新工作区，避免沿用旧目录的读取进度。

## 完成一轮对话，分三步检查 {#check}

等服务启动完成，再打开客户端聊一轮。例如，“42 号邮件已经送达，但客户端报了超时。帮我列出重试前需要核对的两件事。”等助手给出最终答复。默认每分钟检查一次新日志，整理和索引还需要时间。

在终端二依次执行。用 Claude Code 时，把第一条里的 `codex` 换成 `claude_code`。

```bash
reme shell cmd="ls remefs://resource/codex | head -n 5"
reme manage_agent action=list agent_name=auto_memory
reme list_context type=session limit=3
```

| 检查什么 | 怎么看结果 |
| --- | --- |
| 读到日志了吗？ | 第一条只抽看几个文件名，顺序不代表新旧。第一次没有目录时，核对上表的层级、读权限和客户端有没有写入新日志。 |
| 助手接手了吗？ | `has_pending` 表示有输入在等，`running` 表示正在处理。两项都是 `false` 也可能已经处理完了。 |
| 写出摘要了吗？ | 找到对应的 `harness` 和 `session_id`，读 `summary`。没找到时，按[来源筛选或翻页](./context.md#list-context)，再查[助手状态](./manage_agent.md#status)。 |

如果对话还停在工具执行、等待确认或中途提问，先等这一轮真正结束。看到采集文件只说明有内容落盘，助手还需要收到完整的一轮才能整理。

![采集器记录日志读到哪里，每个助手分别确认处理进度](../figure/reme5/pipeline.svg)

## 昨天的对话为什么没进来？ {#history}

第一次启动默认从已有日志末尾读起（`start_at=end`）。重启时，有效的读取位置会保留。想从头读一批获准处理的历史记录，建议用新工作区，单独准备允许读取的目录，保留上表里的子目录结构。

只导入一批 Codex 历史记录时，把下面的内容保存为 `history.yaml`，替换 `root`。先用少量会话试跑，历史越多，模型调用也可能越多。

```yaml
extends: default
components:
  connector:
    local_codex:
      root: /data/approved/sessions
      start_at: beginning
jobs:
  watch_claude:
    enabled: false
```

先停止占用同一端口的服务。要改为只导入 Claude Code，把 `local_codex` 换成 `local_claude`，`root` 改为获准读取的项目日志目录，同时把 `watch_claude` 换成 `watch_codex`。

```bash
reme start config=history.yaml workspace_dir=./history-workspace
```

<a id="retention"></a>

## 会话副本保留多久？

客户端的日志仍留在原处。ReMe 在 `remefs://resource/codex/` 或 `remefs://resource/claude_code/` 下保存处理过的 `<session_id>.jsonl`。旁边的 `.session.json` 用来核对引用版本，`.cursor.json` 记下读到了哪里。默认每条消息最多保留 1,000 个文本字符，过长时留首尾。脱敏可能漏掉敏感信息，启动前仍要确认目录范围。

[默认配置](../../reme/builtin/config/default.yaml)每天凌晨 3 点运行[清理任务](../../reme/steps/connector/cleanup_resource.py)。`resource/images/` 中的图片默认保留 7 天，会话副本默认保留 90 天。仍有待处理输入等情况时会暂缓清理。笔记单独保存，所以能查到摘要时，引用的原文也可能已经过期。

想看一轮对话怎么识别，见[数据采集](./data_collection.md)。要接入自己的日志格式，见 [Harness Connector](./plugins/harness_connector.md)。

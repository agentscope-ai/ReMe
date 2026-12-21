# 问题排查

先确认命令连到了哪个服务，再判断缺少的是文件、检索结果、会话概览还是提醒。它们各自有不同的来源。

## 客户端能连接 ReMe 吗？

```bash
reme find_reme
reme health_check
reme help
```

正常情况下会看到 `healthy` 和当前调用者可用的命令。若服务使用自定义端口，调用时也要传入对应的 `port=2444`。开启认证后，客户端应使用匹配的 `REME_API_TOKEN`。同一工作区只能由一个进程占用，切换预设前请停止原服务。

如果缺少 `list_context`，先检查[启动预设](./configuration.md)。`default` 提供这条命令，服务的 Job 授权列表也可能进一步限制它。

## 文件能读，为什么搜不到？

用演示笔记分别测试直接读取、原文匹配和排序检索。

```bash
reme shell cmd="cat remefs://project/mailer/mon.md"
reme shell cmd="grep -n timeout remefs://project/mailer/mon.md"
reme search query=timeout
```

| 现象 | 下一步 |
| --- | --- |
| 直接读取失败 | 核对服务工作区、路径拼写和读权限。客户端路径和服务端 URI 可能指向两台不同的机器。 |
| 能匹配到原文，但检索为空 | 检查文件是否在索引覆盖的 Markdown 目录内，等待一次刷新。若持续为空，查看服务日志。 |
| 写回时版本冲突 | 重新读取最新版本，合并后再试。重跑多文件脚本前，先确认哪些写入已经完成。 |
| 链接图缺少一条边 | 检查笔记里是否有指向可索引文件的相对 Markdown 链接。普通文本中的行号不会形成链接。 |

## 会话还没有概览

```bash
reme manage_agent action=list
reme list_context type=session harness=codex limit=5
reme manage_agent action=list_projects
```

1. **没有会话。** 核对[监听目录和文件名模式](./connector.md)。新建的 Watcher 默认从日志末尾开始，请在启动后完成一轮新对话。
2. **还没有概览路径。** 采集到活动后，摘要可能仍在整理。查看 `auto_memory` 的 `enabled`、`has_pending` 和 `running`。反复失败时检查模型设置和日志，避免公开会话正文或密钥。
3. **没有匹配项目。** 将日志里记录的工作目录与[项目根目录](./context.md)比较。多个路径命中时取最深的一项。项目已绑定也可能尚未生成概览。
4. **只有手写笔记。** 直接读文件或运行 `reme search`。会话列表来自采集到的活动和会话概览。

## 收件箱有提醒，为什么我没收到通知？

运行 `reme manage_reminder action=list status=pending`。有些事件只值得记录。检查发送方任务和收件人配置。如果提醒已在待处理列表中，继续检查[负责通知的个人助手](./reminder.md)。

仍未解决时，可到 [GitHub Issues](https://github.com/agentscope-ai/ReMe/issues) 提交 `reme version`、所用预设、脱敏后的复现步骤、预期和实际结果。

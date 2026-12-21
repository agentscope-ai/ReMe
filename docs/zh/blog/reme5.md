---
title: ReMe：从记忆文件系统到个人上下文中心
description: 从一封重复发送的邮件出发，看看 Shell、Python 和 Context Agent 怎样帮新会话接手一项未完成的工作。
sidebar: false
---

# ReMe：从记忆文件系统到个人上下文中心

[ReMe 博客](./index.md) · [English](/en/blog/reme5)

周一，用户报告同一封邮件收到了两次。客户端日志里只有一次超时。

周二，你和 Codex 查到了另一半事实。邮件服务在超时之前就接受了请求。客户端没等到确认，又发了一遍。你们决定先补一个测试，确认使用相同消息 ID 重试时，收件箱里最终有几封邮件。

周三，你打开 Claude Code，交给它一个看起来很清楚的任务。

> 帮我处理一下发信接口偶尔超时的问题。

它看了超时处理代码，建议多重试两次。

这个建议很容易理解。仓库里还没有那个测试，提交历史里也没有周二的讨论。**最重要的进展，恰好是一个决定暂时不做的改动。** 新会话去哪里找这件事？

我们用这个虚构的故障，走一遍 ReMe 的两层设计。下面的文件操作可以在本地复现，项目判断由示例情境给出。

## 01　给下一位 Agent 留下什么

如果只留下一句“处理发信超时”，下一位同事还得重跑调查。如果把三天的聊天记录全发过去，他又得从里面找出那一行关键证据。

接着排查之前，先弄清楚三个问题。

- **查到了什么？** 服务端先接受了 42 号邮件，客户端随后才超时。
- **这会改变哪个决定？** 先别增加重试次数，否则可能重复发送。
- **还有什么没验证？** 同一个消息 ID 提交两次，最终是否只投递一次？

Agent 可以直接整理项目笔记。启用上下文层后，Context Agent 还会根据授权会话维护各自的概览。

![文件系统向普通会话提供工具，Context Agent 通过同一工作区整理记忆](../../figure/reme5/layers.svg)

## 02　让 Agent 用熟悉的工具处理记忆

交给一个编码 Agent 两份笔记，它通常知道该怎么做。先查原文，再写一点代码合并重复项。ReMe 把这套操作放进了有权限边界的工作区。

完成[快速开始的写入步骤](../quick_start.md#notes)，运行下面这条命令。

```bash
reme shell cmd="grep -n TODO remefs://project/mailer/*.md"
```

```text
remefs://project/mailer/mon.md:2:TODO trace message 42
remefs://project/mailer/tue.md:2:TODO trace message 42
remefs://project/mailer/tue.md:3:TODO test retry with the same message ID
```

Python 可以统计不同的待办。保留两份笔记，随时可以回到上面的行号核实。

```bash
reme python <<'PY'
notes = reme.iter_grep("^TODO ", "remefs://project/mailer", glob="*.md")
print(len({hit.text.strip() for hit in notes}))
PY
```

**输出**

```text
2
```

![Shell 和受限的 Python 通过同一文件系统读写授权路径](../../figure/reme5/files.svg)

每次 Shell 调用从工作区根目录开始。Rust 引擎执行支持的命令，Python 在 WASI 沙箱里使用预置的 `reme` 对象。应用选择本地目录或 SQLite 等存储后端。这个例子只用 `file_system` 预设，不需要模型密钥。

## 03　从搜索结果回到证据

几周后，你可能只记得那次故障和超时有关。运行 `reme search query="timeout" limit=5` 可以找回周一的笔记。周二的笔记却写的是 `timed out`。一次关键词搜索很可能只覆盖故事的一半。

Shell 的匹配结果里还有周二的笔记。打开它，看看当时记录了什么。

```bash
reme shell cmd="cat remefs://project/mailer/tue.md"
```

第一行写着 `The server accepted mail 42 before the client timed out.` 这一句改变了排查方向。

![从关键词、标签和链接三条路径回到 Markdown 原文](../../figure/reme5/index.svg)

日常使用时，用 BM25 找关键词，用标签聚合同一个主题，用链接图沿着文件之间已有的关系继续查。索引可以从文件重建。哪条结论还有效，仍要回到证据判断。

## 04　谁来整理会话概览？

前面的 Python 脚本很擅长合并相同的文字。要从二十轮对话中判断哪条结论已经被推翻、哪项实验尚未运行，就需要读懂上下文。

切换到 `default` 预设后，ReMe 会增加一条处理路径。

![从原始会话、增量采集和待处理批次到记忆写回](../../figure/reme5/pipeline.svg)

以一段新完成的 Codex 会话为例。Connector 读取新增日志并保存进度。Inbox 把消息交给相应的 Context Agent。Agent 领取一批输入，在授权范围内阅读原文和已有记录，完成处理后确认这批消息。

任务说明和 Skill 会影响它留下什么。`record-skill` 指导它判断什么值得保存，`index-skill` 帮助维护标签和链接。如果一份 `OVERVIEW.md` 已经足够，就可以把结论和待验证的问题放在一起。

启用前先[选择允许采集的日志目录和模型](../configuration.md)。所选内容可能发送给模型服务。只想手动操作笔记时，继续用 `file_system` 即可。

## 05　哪些结论可以带到下一个项目？

![同一批经历可以由不同 Agent 按会话、项目和全局范围整理](../../figure/reme5/scopes.svg)

同一次排查，三个整理任务各自要回答的问题不同。

| 范围 | 这次排查值得记住什么 |
| --- | --- |
| 会话 · auto_memory | 42 号邮件的发送顺序、查过的日志、仍未运行的测试 |
| 项目 · auto-project | 在这个发信服务验证去重之前，暂缓扩大重试次数 |
| 全局 · auto-dream | 仅凭这一次排查，没有理由推断用户反对所有自动重试 |

这三个任务可以各自处理输入。项目归属取决于工作目录绑定。全局任务有时最好的处理结果，就是不写入任何新偏好。

## 06　让另一个会话接手

在同一个服务上，新会话可以先用 CLI 查看它有权读取的上下文。

![客户端使用同一个上下文查询入口](../../figure/reme5/hub.svg)

```bash
reme manage_agent action=list_projects
reme list_context type=project project_name=mailer
reme list_context type=session
```

这里假定你已[绑定 mailer 项目](../context.md)，而且相应的会话已被处理。前面的手写笔记不会自动变成会话日志。

![按返回的地址读取项目概览](../../figure/reme5/cover.svg)

如果会话概览中保存了周二的关键证据，周三的任务就可以从另一个问题开始。

> 先用同一个消息 ID 提交两次，模拟第一次已经入队但响应丢失。我们能写一个测试来核对最终投递次数吗？

有终端权限的 Agent 可以用 [Skill 和 CLI](../integration.md) 完成查询。工具型客户端可以使用 MCP。持续关注用户多项工作的 Personal Agent 还可以按需读取项目进展和提醒。

## 07　什么时候值得打断用户？

新收到一条消息，并不意味着人需要立刻知道。重复内容可以合并，背景信息可以保存在笔记里。只有当新证据改变了用户要做的决定，提醒才可能值得发出。

仓库里的 [Auto Finance](../plugins/auto-finance.md) 是一个具体例子。它定期读取财经快讯和 BTC 当日日线快照，按领域任务判断是否记录或提醒。发送方先对照待处理和近期已处理的提醒，跳过重复事件，接收方可以用 `reme manage_reminder action=list status=pending` 查看待处理事项。

![领域 Agent 判断变化后可记录笔记，也可生成一条待处理提醒](../../figure/reme5/reminders.svg)

收件箱中有一条提醒、客户端已经送达、用户已经读过，是三个不同的状态。桌面或聊天通知由接入的客户端负责。

## 08　两个值得贡献的地方

如果你常用的编码助手还没有接入，可以贡献一个 [Harness Connector](../plugins/harness_connector.md)。最有价值的测试是让新日志追加一轮、进程重启一次，确认没有漏收或重放。

如果你熟悉一个领域，可以贡献一个[领域 Context Agent](../plugins/domain_context_agent.md)。你可以定义什么算新证据、哪些结论需要更新、哪些变化值得提醒。

![两条贡献路径分别扩展会话来源和领域判断](../../figure/reme5/plugins.svg)

## 09　从一份可以被推翻的记录开始

如果周四的测试证明，服务端已经能按消息 ID 去重，周二那句“暂缓增加重试次数”就该更新了。留下旧证据，补上验证结果，把下一步交还给接手的人。

这也是为什么我们希望记忆有文件、有出处，也能被修改。下一次换一个 Agent，它既能知道上次为什么停在那里，也能判断今天是否该继续往前走。

[运行第一个例子](../quick_start.md) · [配置自动整理](../configuration.md) · [参与贡献](../../../CONTRIBUTING_ZH.md)

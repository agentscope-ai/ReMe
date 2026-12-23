# 查询上下文

“上次测到哪一步了？”先看会话摘要。“整个项目现在允许重试几次？”看项目摘要。“哪篇笔记提过 42 号邮件？”用[搜索记忆](./memory_search.md)。先想清楚要找的是进度、决定，还是一句原话。

## 先看最近的三次会话 {#recent}

`file_system` 和 `default` 服务都能查已有摘要，不需要为查询再调用模型。先运行第一条。想看某个项目或跨项目偏好时，再选后两条。

```bash
reme list_context type=session limit=3
reme list_context type=project project_name=mailer
reme list_context type=global
```

看第一条结果里的 `session.items`。排在最前的是**摘要最近更新**的会话，可能是今天刚整理完的旧对话。记下 `harness` 和 `session_id`，以后可以直接查这一条。

## 按场景选择参数 {#list-context}

CLI 和 MCP 的 `reme_list_context` 使用相同参数。不传参数时返回全局、会话、项目和插件四组，各自分页。每组只列出有权查看且 `SUMMARY.md` 正文非空的记忆。

| 想知道什么 | 参数 |
| --- | --- |
| 跨项目偏好 | `{"type":"global"}` |
| 最近更新的五份 Codex 会话摘要 | `{"type":"session","harness":"codex","limit":5}` |
| 指定会话的进展 | `{"harness":"codex","session_id":"mail-42"}` |
| 每个来源有多少份会话摘要 | `{"group_by":"harness"}` |
| mailer 项目决定 | `{"type":"project","project_name":"mailer"}` |
| 金融插件记录了哪些变化 | `{"type":"plugin","agent_name":"auto-finance"}` |

`harness`、`session_id` 或 `group_by` 会自动选择会话。`project_name` 只用于 `type=project`，`agent_name` 只用于 `type=plugin`。这些字段精确匹配。要查笔记正文里的词，请用 [search](./memory_search.md)。

<a id="evidence"></a>

## 从摘要找到依据

下面用 `mail-42` 举例。实际查询时，先从上一条结果复制会话编号，再把命令里的目录和文件名换成你查到的值。`mail-42` 是会话编号，和邮件系统里的消息 ID 没有必然关系。

`reme list_context harness=codex session_id=mail-42` 可能在 `session.items` 中返回

```json
{
  "harness": "codex",
  "session_id": "mail-42",
  "path": "remefs://session/codex/mail-42",
  "summary": "自动重试复用请求编号。同一进程内已验证去重，重启后还没测。详见 [[./retry-checks.md|重试验证]]。"
}
```

`summary` 是 `SUMMARY.md` 的正文，`path` 是它所在的目录。需要更多细节时，先查主题文件的描述和标签，再读相关正文。

```bash
reme list_frontmatter path=remefs://session/codex/mail-42
reme shell cmd="cat remefs://session/codex/mail-42/retry-checks.md"
```

要核实会话原文，可按笔记中的 `resource_path` 和 `ranges` 取出对应行，把 `generation` 作为 [Shell](./shell.md) 的 `expected_generation`。原文过期或无权读取时，只能依据留存的笔记判断。

例如，笔记引用了 `mail-42.jsonl` 的第 8 到 10 行，版本标识为 `g1`。把下面的路径、行号和版本一起换成笔记中给出的值。

```bash
reme shell expected_generation=g1 \
  cmd="sed -n '8,10p' remefs://resource/codex/mail-42.jsonl"
```

这里数的是 ReMe 采集副本的行号。每次只指定一个会话文件。遇到 `source_expired`，说明原引用已过期或内容变了。不要去掉版本检查，拿现在的第 8 行当作当时的证据。可以回到获准查看的原日志核实，或者明确说明只能看到笔记。

## 统计和翻页

`group_by=harness` 返回 `harness` 和 `session_count`，此时 `session.total` 是来源数。省略分组时，按摘要修改时间从新到旧列出会话。`limit` 默认 20，范围 1 到 20。`page` 从 1 开始，翻页时保留其余条件。每组的 `total_pages` 表示总页数，`range` 表示本页条目范围。

```bash
reme list_context group_by=harness
reme list_context harness=codex limit=5 page=2
```

比如 Codex 有 12 份摘要，Claude Code 有 3 份。按来源分组时，`session.total` 是 2。只看 Codex 且每页 5 份时，一共 3 页，第 2 页是第 6 到 10 份。

## 查不到时先看哪里？ {#empty}

| 现象 | 下一步 |
| --- | --- |
| 刚聊完就查不到 | [检查采集进度](./connector.md#check)，确认本轮已经结束。日志、笔记、摘要可能在不同时间出现。 |
| 能看到文件却查不到摘要 | 对照[目录层级](./indexes/context.md)，检查 `SUMMARY.md` 是否有正文、没有 YAML 文件头。只有主题笔记时可用 `reme search query=retry path=remefs://project/mailer`。 |
| 加了条件才查不到 | 先去掉过滤条件，从第 1 页查。复制实际返回的名字，例如 Claude Code 用 `claude_code`。再检查调用方的可见范围和[索引刷新](./memory_search.md#refresh)。 |

## 可选的项目目录绑定

只看会话不需要绑定项目。要把几个仓库里的决定汇总到一起，见[管理项目记忆](./project_memory.md)。绑定后没有摘要时，按[项目检查步骤](./project_memory.md#verify)定位。

参数见[查询实现](../../reme/steps/context/list_context.py)，引用如何校验见[会话版本检查](../../reme/components/connector/harness/sessions.py)和 [Shell 读取逻辑](../../reme/steps/file_system/execution.py)。

如果你只想核对刚才手写的决定，可以省去会话查询，直接[读取项目摘要](./quick_start.md#summary)。要看它引用了哪些笔记，接着查[文件之间的链接](./memory_search.md#links)。

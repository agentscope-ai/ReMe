# 绑定项目目录

<a id="管理项目记忆"></a>把前端和后端仓库都绑定到 `mailer`，两个仓库里的新对话就能为同一份项目摘要提供依据。绑定只决定对话归属。手动读写 `remefs://project/mailer` 下的笔记无需绑定。

## 三个目录分别填什么？ {#directories}

| 例子 | 它是什么 | 什么时候用 |
| --- | --- | --- |
| `~/.codex/sessions` | Codex 保存聊天日志的地方 | [采集会话](./connector.md#start)时告诉 ReMe 去哪儿读新消息 |
| `/work/mailer` | 你打开项目、和助手讨论问题时所在的目录 | 下方 `bind` 命令的 `paths` |
| `remefs://project/mailer` | ReMe 保存项目决定和依据的地方 | [读写笔记](./memory_files.md)或[在项目里搜索](./memory_search.md#search) |

三个地方可以在不同的机器上。绑定时只看第二行，名称相同的文件夹也要核对完整路径。

## 先绑一个目录 {#bind}

按[体验上下文](./quick_start_context.md#start)启动服务，在另一个终端执行下面的命令。把 `/work/mailer` 换成**会话记录的工作目录**。如果你在远程机器上写代码，就用会话记录里的远程绝对路径。

Codex、Claude Code 和[单独开启的 OpenClaw、Hermes](./connector.md#sqlite) 都按工作目录匹配项目。OpenClaw 从会话头读取 `cwd`，Hermes 从 `sessions.cwd` 读取。日志或数据库所在的目录只用于采集。如果会话没有记录有效的绝对路径，`auto-project` 会跳过这一轮。

```bash
reme manage_agent action=bind project_name=mailer paths='["/work/mailer"]'
reme manage_agent action=list_projects project_name=mailer
```

第二条命令会按目录列出绑定。看到下面这一项，就可以回到仓库里继续对话了。绑定只决定对话归到哪个项目，不会扫描仓库，也不会授予文件读取权限。

```json
[{"project_name":"mailer","path":"/work/mailer"}]
```

`paths` 至少要有一个绝对路径。外面的单引号让终端原样传入 JSON 数组。Windows 路径在 JSON 里写成 `["C:\\work\\mailer"]`。一组路径中只要有一个无效，整次修改都不生效。

::: tip 项目名怎么取
项目名会成为目录名，建议用 `mailer` 这样的短名称。用一个 Windows 也支持的目录名，UTF-8 编码最多 255 字节，避开 `CON`、`NUL.txt`、末尾的空格或句点。检查重名时会忽略大小写和 Unicode 规范化差异。第一次写了 `Mailer`，以后也要写 `Mailer`。
:::

## 两个仓库共用记忆，子目录单独管理

再用一次 `bind` 就能添加目录。重复添加同一路径只保留一份。假设管理后台有自己的发布计划，可以把它单独绑到 `admin`。

```bash
reme manage_agent action=bind project_name=mailer paths='["/work/mailer-ui"]'
reme manage_agent action=bind project_name=admin paths='["/work/mailer/admin"]'
reme manage_agent action=list_projects
```

同一个目录只能绑定一个项目。父目录和子目录都能匹配时，**离当前工作目录最近的那一层优先**。

| 对话时所在的目录 | 归属 | 原因 |
| --- | --- | --- |
| `/work/mailer/src` | `mailer` | 在后端目录里 |
| `/work/mailer-ui` | `mailer` | 前端也绑到同一项目 |
| `/work/mailer/admin/src` | `admin` | 更近的子目录有自己的绑定 |
| `/work/mailer-old` | 无 | 名字相似，但不在绑定目录下 |

## 怎么知道项目记忆更新了？ {#verify}

绑定后，回到已绑定的目录和助手完成一轮真实对话。比如告诉它“42 号邮件已经重复投递，先保留一次重试。等服务端去重测试通过再讨论增加次数。”然后分三步查。

```bash
reme list_context type=session limit=3
reme manage_agent action=list agent_name=auto-project
reme list_context type=project project_name=mailer
```

1. **新对话进来了吗？** 先看有没有对应的会话摘要。如果没有，先查[会话采集](./connector.md#check)。两个助手各自处理输入，项目助手不用等会话摘要写完。
2. **项目助手在等什么？** 默认同一项目攒够 5 条输入，或最早一条等满 1 小时，就可以开始整理。两边仓库的输入可以一起算。`has_pending` 是整个助手的状态，无法说明具体哪个项目在排队。
3. **项目有结论了吗？** 在 `project.items` 里读 `summary`，核对它有没有把“等测试通过再讨论”写成“已决定增加重试”。只有目录或零散笔记时，查询可能为空。可以直接执行 `reme shell cmd="ls remefs://project/mailer"` 查看文件。

先绑定，再开始需要归入项目的对话。助手处理时没匹配到项目的输入会被跳过，之后补绑不会自动重放。要补上以前的决定，可以在新对话里说明当时的依据和现在的结论。

## 仓库搬家或解绑 {#move}

先列出当前目录，保留一份结果。下面两种操作按需选择，执行后再查一次清单。

```bash
reme manage_agent action=list_projects project_name=mailer
```

**迁移后端仓库，保留前端。** `replace` 会替换这个项目的**全部**目录。下面把后端迁到 `/new/mailer`。有其他目录要保留时，一起写进 `paths`。

```bash
reme manage_agent action=replace project_name=mailer paths='["/new/mailer","/work/mailer-ui"]'
```

**只解绑前端仓库。** 使用 `unbind`，只列要移除的目录。

```bash
reme manage_agent action=unbind project_name=mailer paths='["/work/mailer-ui"]'
```

正在整理的一批沿用开始时的项目。每批开始前都会重新核对绑定。改绑或解绑的输入会留到下次选批，旧项目不会接收或确认这些输入。解绑最后一个目录也会保留项目笔记和[自定义整理规则](./manage_agent.md#task)。如果解绑了子项目，记得检查父目录是否仍会接收它的新对话。

受限权限下可以用 `list_projects` 查看可见的绑定。修改绑定需要完整工作区权限。参数见[管理命令](../../reme/steps/context_agent/manage.yaml)，目录归属见[项目助手](../../reme/components/context_agent/project.py)。

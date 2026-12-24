# 体验记忆

收件人收到了两封一模一样的邮件。现在把自动重试从一次加到三次，会不会让问题更严重？

这次我们用两份示例笔记查原因。先用 Shell 找原文，再用 Python 把重复的待办合并，最后写下项目决定。**不用配置模型，也不用提供自己的聊天记录。**

## 开始之前

按[安装与启动](./installation.md#start)在终端一启动 `file_system` 服务，使用独立的演示工作区。保持服务运行，下面的命令都在终端二执行。

无论选择 Local、SQLite、SSH 还是 SFTP，下面的 `remefs://` 路径和命令都一样。使用远程存储时，请确认示例目录为空。

```bash
reme health_check
```

看到 `healthy` 就可以开始。下面每个多行命令都要整段复制，包括最后单独一行的 `SH` 或 `PY`。

## 1. 写入两份项目笔记 {#notes}

这里沿用 README 中的邮件示例，在独立的演示工作区里补充两条排查线索。周一记下收到两封邮件，周二补上服务端的记录。

```bash
reme shell <<'SH'
dir=remefs://project/mailer
mkdir -p "$dir"
[ -f "$dir/mon.md" ] || printf '%s\n' \
  'Mail 42 arrived twice after a timeout.' \
  'TODO trace message 42' | tee --create-only "$dir/mon.md"
[ -f "$dir/tue.md" ] || printf '%s\n' \
  'The server accepted mail 42 before the client timed out.' \
  'TODO trace message 42' \
  'TODO test retry with the same message ID' | tee --create-only "$dir/tue.md"
SH
```

`[ -f ... ]` 检查文件是否存在。只有缺少的笔记才会写入，`tee --create-only` 会拒绝覆盖同名文件。重复运行时没有新输出也正常。想练习修改已有笔记，可以看[用 `reme apply_patch` 只改一行](./memory_files.md#patch)。

回读周二的笔记，确认第一行是服务端的观察，后面两行是待办。如果原文不同，换一个空的演示工作区再试，后面的行号和搜索结果都以这组笔记为准。

```bash
reme shell cmd="cat remefs://project/mailer/tue.md"
```

```text
The server accepted mail 42 before the client timed out.
TODO trace message 42
TODO test retry with the same message ID
```

`remefs://` 表示 ReMe 工作区的根目录。其他 Agent 只要连到同一服务并拥有读取权限，就可以用同一路径核对这份笔记。

## 2. 按关键词找到证据 {#search}

如果只记得服务端曾经“接收”了这封邮件，不记得具体日期，可以在整个项目里搜索 `accepted`。用 `path` 限定范围，`context_lines=0` 只展示命中行。

```bash
reme search query=accepted path=remefs://project/mailer context_lines=0
```

```text
remefs://project/mailer/tue.md
[1-1] The server accepted mail 42 before the client timed out.
```

结果里有两个重要信息。`tue.md` 告诉你证据来自哪篇笔记，`[1-1]` 表示片段从原文件第 1 行开始，到第 1 行结束。

**客户端超时时，服务端可能已经接收了邮件。** 如果直接增加重试次数，收件人可能收到更多副本。还要确认服务端能否识别重复请求。

`cat` 能看到刚写的内容，`search` 却搜不到？`cat` 直接打开文件，`search` 要等 ReMe 在后台更新好[全文索引](./indexes/full_text.md)。等一会儿再搜，或者先做下一步。

## 3. 用 Shell 找出所有待办

现在要查的是所有以 `TODO ` 开头的行。用 [Linux-style Shell](./shell.md) 扫描两份原文，同时保留出处。

<!-- home-demo -->

```bash
reme shell <<'SH'
dir=remefs://project/mailer
grep -n '^TODO ' "$dir"/*.md |
  sed "s|$dir/||" | sort
SH
```

**输出**

```text
mon.md:2:TODO trace message 42
tue.md:2:TODO trace message 42
tue.md:3:TODO test retry with the same message ID
```

`grep -n` 保留文件名和行号，`sed` 去掉公共目录前缀，`sort` 按文件名排序。第一行的 `mon.md:2` 就是周一笔记的第 2 行。

两天都提到了 `trace message 42`。直接对整行去重会把它算成两项，因为两条记录的文件名不同。

## 4. 用 Python 只按任务内容去重

周一和周二各写了一次“追查 42 号邮件”。如果连文件名和行号一起比较，它们就会被算成两项。所以这里只比较待办的文字。

[Python CodeAct](./python.md) 中的 `reme.grep("^TODO ", p)` 和 Shell 的 `grep '^TODO ' "$p"` 使用同一条命令。每次只搜一个文件，返回的字符串里就只有匹配的正文。用 `splitlines()` 分行，再放进集合去重。

<!-- home-demo -->

```bash
reme python <<'PY'
root = "remefs://project/mailer"
tasks = set()
for day in ("mon", "tue"):
    p = f"{root}/{day}.md"
    hits = reme.grep("^TODO ", p)
    for row in hits.splitlines():
        tasks.add(row.strip())
print(len(tasks))
PY
```

**输出**

```text
2
```

剩下两项任务，分别是追踪 42 号邮件，以及用同一个消息 ID 测试重试。`strip()` 去掉行首和行尾的空白，`set` 合并完全相同的文本。换一种说法写下的待办仍会分别计数。两份原始笔记都保持不变。

## 5. 回到原文，判断下一步

逐份取出第一条提到 42 号邮件的记录。`grep -i` 忽略大小写，`head -n 1` 让每份笔记只返回一行。每次调用 ReMe Shell 都会重新开始，因此这里再次定义 `dir`。

<!-- home-demo -->

```bash
reme shell <<'SH'
dir=remefs://project/mailer
for note in "$dir"/*.md; do
  grep -i 'mail 42' "$note" |
    head -n 1
done
SH
```

**输出**

```text
Mail 42 arrived twice after a timeout.
The server accepted mail 42 before the client timed out.
```

周一确认了重复投递，周二确认了服务端接收邮件的时间。两份笔记都没有给出复用消息 ID 后的测试结果。所以当前可以建议**先保留一次重试，验证去重后再决定是否增加次数**。

## 可选实验 · 把判断留给下一个 Agent {#summary}

先试着查询 `mailer` 的项目摘要。

```bash
reme list_context type=project project_name=mailer
```

如果只写入了上面两份笔记，`project.items` 会是空列表。`search` 能找出笔记里的证据，而 `list_context` 读取的是已经整理好的摘要。

把刚才的判断写进项目目录下的 `SUMMARY.md`，用相对链接指向周二的原文。`tee --create-only` 只创建新文件，如果已有摘要会拒绝覆盖。

```bash
reme shell <<'SH'
dir=remefs://project/mailer
echo 'Keep one retry until we test deduplication. See [evidence](tue.md).' |
  tee --create-only "$dir/SUMMARY.md"
SH
```

等待[索引刷新](./memory_search.md#refresh)后，再执行同一条查询。

```bash
reme list_context type=project project_name=mailer
```

在 `project.items` 中找到 `mailer`。`summary` 包含刚才写下的判断，`path` 指向 `remefs://project/mailer`。其他 Agent 可以先读结论，再沿链接核对证据。

## 怎么确认这次练习做对了？ {#check}

| 你想核对什么 | 应该看到什么 | 跟预期不一样时 |
| --- | --- | --- |
| 两份笔记有没有保存 | `mon.md` 和 `tue.md` 都能读到 | 先核对[服务使用的工作区](./file_system.md)。 |
| 为什么三条待办只算两项 | 两份笔记各有一行 `TODO trace message 42` | 如果多出几项，先看同一目录里是否还有其他练习文件。 |
| 其他助手能否查到决定 | 完成可选实验后，`summary` 提到暂时保留一次重试 | 先读 `SUMMARY.md`，再按[查询排查步骤](./context.md#empty)检查。 |

到这里，你已经把当时的判断写成了项目摘要。后续测试如果推翻它，文件服务不会自己改这段话。你可以[手动修改](./memory_files.md)，也可以让 ReMe 整理新的对话。

## 接下来

- **让编程助手试一次。** 保持服务运行，按[接入你的 Agent](./quick_start_agent.md)让它找出两份原始笔记中重复的任务。
- **让 ReMe 持续更新判断。** 在终端一按 Ctrl+C 停止文件服务，再按[体验上下文](./quick_start_context.md)配置模型。照常使用 Codex 或 Claude Code，查看自动更新的会话摘要。

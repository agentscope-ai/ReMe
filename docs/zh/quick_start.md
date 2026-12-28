# 体验记忆

42 号邮件发了两次。团队想把超时后的自动重试从一次加到三次，这样做安全吗？用两份项目笔记查明原因，把判断留给下一位接手的助手。**无需模型，也不用提供自己的聊天记录。**

## 开始之前

如果做过 [README 练习](../../README_ZH.md)，可以继续用原来的文件服务。那份待办保存在会话里，这次会另建 `mailer` 项目，记录判断和依据。

首次使用时，在空目录中[启动文件服务](./installation.md)，保持终端一运行。在终端二执行以下命令。多行命令请整段复制，包括最后单独一行的 `SH` 或 `PY`。

```bash
reme health_check
```

看到 `"ready": true` 就可以开始。Local、SQLite、SSH 和 SFTP 使用相同的 `remefs://` 路径。

## 1. 写入两份项目笔记 {#notes}

在 `mailer` 项目中，周一记下收件人的反馈，周二补上服务端记录。

```bash
reme shell <<'SH'
dir=remefs://project/mailer
mkdir -p "$dir" && set -C &&
if [ ! -f "$dir/mon.md" ]; then
  printf '%s\n' 'Mail 42 arrived twice after a timeout.' \
    'TODO trace message 42' > "$dir/mon.md"
fi &&
if [ ! -f "$dir/tue.md" ]; then
  printf '%s\n' 'The server accepted mail 42 before the client timed out.' \
    'TODO trace message 42' \
    'TODO test retry with the same message ID' > "$dir/tue.md"
fi
SH
```

已有的笔记会跳过。`set -C` 还能防止写入时覆盖别人刚建的文件。要用 `reme apply_patch` 修改已有笔记，见[用补丁只改一行](./memory_files.md#patch)。

读回周二的笔记。如果内容不同，请换一个空的演示工作区再试。

```bash
reme shell cmd="cat remefs://project/mailer/tue.md"
```

```text
The server accepted mail 42 before the client timed out.
TODO trace message 42
TODO test retry with the same message ID
```

使用默认的本地存储时，可以直接打开 `.reme/project/mailer/tue.md`。连接同一服务且有权读取它的助手，都可以用上面的 `remefs://` 路径。

## 2. 按关键词找到证据 {#search}

只记得服务端“接收”过这封邮件，可以在项目里搜 `accepted`。`cat` 直接读文件，`search` 依赖后台更新的[全文索引](./indexes/full_text.md)。**刚写完就搜不到时，稍等片刻再执行同一条命令。**

```bash
reme search query=accepted path=remefs://project/mailer context_lines=0
```

```text
remefs://project/mailer/tue.md
[1-1] The server accepted mail 42 before the client timed out.
```

`tue.md` 的第 1 行给出了关键证据。客户端超时时，服务端已经接收了邮件。再次发送可能导致重复投递。

## 3. 用 Shell 找出所有待办

两份笔记里有哪些待办？用 [Shell](./shell.md) 找出以 `TODO ` 开头的行，保留文件名和行号。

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

`mon.md:2` 和 `tue.md:2` 都提到 `trace message 42`。如果拿整行比较，文件名不同，同一项任务就会被算两次。

## 4. 用 Python 按任务内容去重

用 [Python CodeAct](./python.md) 逐份读取匹配的正文，去掉两端空白，再用 `set` 合并相同的文字。原笔记保持不变。

<!-- home-demo -->

```bash
reme python <<'PY'
root = "remefs://project/mailer"
tasks = set()
for day in ("mon", "tue"):
    p = f"{root}/{day}.md"
    hits = reme.grep("^TODO ", p)
    ok = hits.exit_code in (0, 1)
    if not ok or hits.truncated:
        raise RuntimeError(
            "Incomplete search"
        )
    for row in hits.splitlines():
        tasks.add(row.strip())
print(len(tasks))
PY
```

**输出**

```text
2
```

三条记录里有两项任务，分别是追查 42 号邮件、测试复用消息 ID 的重试。

## 5. 核对原文，作出判断

每次调用 ReMe Shell 都会重新开始，所以这里再次定义 `dir`。从每份笔记中取出第一条提到 42 号邮件的记录。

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

周一确认了重复投递，周二确认了服务端的接收时间。两份笔记都没有去重测试的结果。我们决定**暂时保留一次重试，先验证复用消息 ID 能否去重**。

## 6. 保存决定，再查回项目摘要 {#summary}

先查一次 `mailer` 的项目摘要。

```bash
reme list_context type=project project_name=mailer
```

如果只有上面两份笔记，`project.items` 会是空列表。`search` 找到了原始证据，`list_context` 要读的项目摘要还没写。

在项目目录中创建 `SUMMARY.md`，用相对链接指向周二的原文。如果已有摘要，这条命令会保留它。

```bash
reme shell <<'SH'
dir=remefs://project/mailer
if [ ! -f "$dir/SUMMARY.md" ]; then
  set -C && echo 'Keep one retry until we test deduplication. See [evidence](tue.md).' > "$dir/SUMMARY.md"
fi
SH
```

等[索引刷新](./memory_search.md#refresh)后，再执行同一条查询。若 `project.items` 仍为空，稍后重查即可。

```bash
reme list_context type=project project_name=mailer
```

在新工作区完成练习后，`project.items[0]` 应该是下面这条记录。

```json
{
  "project_name": "mailer",
  "path": "remefs://project/mailer",
  "summary": "Keep one retry until we test deduplication. See [evidence](tue.md)."
}
```

`summary` 是写下的决定。`path` 是所在目录，助手可以从这里沿 `tue.md` 的链接找到依据。若结果不同，先检查已有的 `SUMMARY.md`，再看[查询排查步骤](./context.md#empty)。

## 下一位助手怎么接手？ {#check}

- **换个助手读回决定。** 保持服务运行，[接入你的 Agent](./quick_start_agent.md#handoff)，让它引用周二的原文。
- **有了新证据时更新决定。** 文件服务会保留手写的判断。你可以[手动修改](./memory_files.md)，也可以[体验上下文](./quick_start_context.md)，观察模型如何根据新对话更新会话摘要。

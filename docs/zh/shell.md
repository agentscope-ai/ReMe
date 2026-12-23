# Shell

同事问“哪篇笔记说服务器收到了邮件？”你记得原文里有 `accepted`。用一条 Shell 命令就能拿到文件名、行号和原话，不用先把整本笔记发给助手。

先在终端一保持[文件服务](./file_system.md)运行，准备好[周一和周二的笔记](./quick_start.md#notes)。以下命令在终端二执行。只用最初的两份笔记时，行号和下面一致。

```bash
reme shell cmd="rg -n accepted remefs://project/mailer"
```

```text
remefs://project/mailer/tue.md:1:The server accepted mail 42 before the client timed out.
```

`-n` 让 `rg` 带上行号。这里的 `:1:` 表示周二笔记的第一行。如果想知道后面安排了什么，再读这一行的上下文。

## 查看和定位

```bash
reme shell cmd="ls remefs://project/mailer"
reme shell cmd="sed -n '1,3p' remefs://project/mailer/tue.md"
reme shell cmd="rg -n '^TODO ' remefs://project/mailer | sort"
```

第一条列目录，第二条只读第 1 到第 3 行。第三条用 [`rg`](../../reme/components/file_system/shell/commands.py) 找出所有以 `TODO ` 开头的行，再按文字排序。`|` 左边的命令把结果交给右边的命令。

```text
remefs://project/mailer/mon.md:2:TODO trace message 42
remefs://project/mailer/tue.md:2:TODO trace message 42
remefs://project/mailer/tue.md:3:TODO test retry with the same message ID
```

**三行结果，只有两件事。** 如果只要待办清单，去掉文件名和行号，再合并相同的文字。要保留每项任务的全部出处，用 [Python](./python.md) 更方便。

```bash
reme shell cmd="cat remefs://project/mailer/*.md | grep '^TODO ' | sort | uniq"
```

```text
TODO test retry with the same message ID
TODO trace message 42
```

`cat` 只传文件内容，所以 `grep` 不会带上文件名。`uniq` 只合并挨在一起的重复行，所以先用 `sort` 把相同的文字排到一起。

## 这些引号和符号是谁在处理？

`reme shell` 里的命令由服务端的 [ReMe Shell](./shell_engine.md) [执行](../../reme/components/file_system/shell/executor.py)。每次调用都重新从工作区根目录开始。上一次的变量和当前目录不会保留下来。

| 写法 | 会发生什么 |
| --- | --- |
| `reme shell cmd="echo hello" > out.txt` | 右引号外的 `>` 由本机终端处理，写到电脑上 |
| `reme shell cmd="echo hello > remefs://project/out.txt"` | 引号里的 `>` 由 ReMe 处理，写到工作区 |
| `reme shell < report.sh` | 本机读脚本，ReMe 执行里面的命令 |

`>` 会覆盖同名文件。只允许新建时用 `tee --create-only`。要在一段脚本里反复用同一个变量，像下面这样把整段一起传过去。

## 用多行脚本汇总待办

下面的脚本只读文件。它逐份搜索 Markdown 笔记，跳过没有待办的文件，每份最多显示三条待办和对应行号。在[快速开始](./quick_start.md#notes)的两份笔记上运行，可以得到下方结果。

```bash
reme shell <<'SH'
dir=remefs://project/mailer
for note in "$dir"/*.md; do
  test -f "$note" || continue
  hits=$(rg -n '^TODO ' < "$note" | head -n 3)
  if [ -n "$hits" ]; then
    cat <<EOF
$note
$hits
EOF
  fi
done
SH
```

```text
remefs://project/mailer/mon.md
2:TODO trace message 42
remefs://project/mailer/tue.md
2:TODO trace message 42
3:TODO test retry with the same message ID
```

外层 `<<'SH'` 让终端把脚本原样交给 ReMe。直接调用工具时，只把两行分隔符之间的脚本传给 `cmd`。ReMe 用 `<` 读取每份笔记，用管道和 `head` 限制输出，再通过 `$(...)` 把结果存到 `hits`。内层 `<<EOF` 会展开变量，结束标记 `EOF` 必须单独顶格写。

要保存汇总，可在有写权限时将最后的 `done` 改为 `done | tee --create-only remefs://project/mailer/todos.txt`。目标文件已存在时会拒绝覆盖。

## 提取匹配片段和处理 JSON

想知道每个消息编号提到了几次？`-o` 只留下匹配的那段文字。下面的 `<` 把两篇笔记分别送给 `rg`，最后统计每个编号出现了几次。

```bash
reme shell <<'SH'
for note in remefs://project/mailer/*.md; do
  rg -o 'message [0-9]+' < "$note"
done | sort | uniq -c
SH
```

应该看到 `message 42` 出现两次。这里数的是笔记里的提及次数，单凭它无法判断邮件实际发了几次。

如果拿到的是一行一条的 JSON 日志，可以先用两条示例数据试一下。`jq -s` 把两条记录放在一起，`length` 数出 `2`。

```bash
reme shell <<'SH'
cat <<'LOG' | jq -s 'length'
{"id":42,"event":"accepted"}
{"id":42,"event":"timeout"}
LOG
SH
```

## 查询当前时间

```bash
reme shell cmd="date +%FT%T%z"
reme shell cmd="date -u +%FT%TZ"
```

第一条使用 ReMe 配置的时区并显示与 UTC 的时差。第二条直接显示 UTC。核对两台机器的日志时，先把时间换成同一时区。

## 命令报错或只显示了一部分怎么办？

```bash
reme shell cmd="rg --help"
reme shell cmd="rg -n TODO remefs://project/mailer" cli_json=true
```

- **选项不支持。** 以 ReMe 的[命令帮助](../../reme/components/file_system/shell/help.py)为准。电脑上装了某个程序，不代表 ReMe 也能运行它。
- **输出不完整。** 在 `metadata.reme_shell` 里看 `truncated`，默认[显示上限](../../reme/schema/shell.py)是 64 KiB。只看几行可以加 `head`，统计全部结果用 Python 的 `iter_grep`。
- **脚本中途失败。** 先查 `exit_code`、`stderr` 和 `changed_paths`，再打开改过的文件。前面成功的写入可能还在，重跑前尤其要检查追加操作。

## 用补丁改一行

找到原文后，如果只想把一行待办改成已完成，按[修改草稿](./memory_files.md#patch)的例子做。补丁会先找旧文字，适合核对后再改。

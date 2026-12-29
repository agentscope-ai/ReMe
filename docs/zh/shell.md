# Shell

用 Shell 可以直接读文件、定位原文，再把几条命令连起来处理结果。比如，要核对服务端什么时候收到邮件，先在项目里找包含 `accepted` 的那一行。

先在终端一保持[文件服务](./file_system.md)运行，准备好[周一和周二的笔记](./quick_start.md#notes)。以下命令在终端二执行。只用最初的两份笔记时，行号和下面一致。

```bash
reme shell cmd="rg -n accepted remefs://project/mailer"
```

```text
remefs://project/mailer/tue.md:1:The server accepted mail 42 before the client timed out.
```

`-n` 让 `rg` 带上行号。这里的 `:1:` 表示周二笔记的第一行。如果想知道后面安排了什么，再读这一行的上下文。

## 与 Linux 的兼容原则 {#linux}

**ReMe Shell 的设计原则是对齐 Linux 命令的默认行为。** 在授权的 `remefs://` 路径内，已支持的命令应沿用 Linux 的参数含义，无需额外的 ReMe 专用选项就能完成默认操作。切换[存储后端](./file_system.md)也不应改变结果。

`remefs://` 是虚拟路径。访问真实文件时，ReMe 在已授权的路径和操作范围内使用本机服务账号或远端登录账号已有的权限。例如，向已有的 `run.sh` 追加一行后，它在系统终端里仍应能直接运行。详见[保存文件时的权限](./file_system.md#permissions)。

例如，`cp` 和 `mv` 默认覆盖已有的可写普通文件。`cp` 保留源文件，`mv` 移走源文件。目标是目录时，命令会把源文件放进该目录，覆盖其中的同名普通文件。目录和普通文件不能互相替换。

同一个文件可以有两个名字，称为硬链接。Local 和 SSH 能识别这种情况。如果源和最终目标指向同一个文件，`cp` 和 `mv` 会报错，两个名字都保留。内容相同的两个独立文件仍可正常复制或移动。SFTP 无法可靠识别硬链接。

即使能在目标目录中新建文件，`cp` 也要确认当前用户能写入已有的目标文件。若没有写权限，`cp` 会保留该文件的内容和权限。复制到目录和 `cp -r` 也按每个目标文件检查。`mv` 遵循后端的重命名权限规则。

路径末尾的 `/` 表示该路径必须是目录。例如，若 `approved.md` 是普通文件，`mv remefs://project/draft.md remefs://project/approved.md/` 会报错，两个文件都保持原样。若目标 `folder/` 不存在，只有源是目录时，`cp -r` 或 `mv` 才能创建它。

这条规则也适用于读取、删除和写入。`rm note.md/` 不会删除普通文件，`touch`、`tee`、`>` 和 `>>` 也不会把带有末尾 `/` 的路径当作普通文件来创建或修改。

`cp -r` 复制目录时保留目标中独有的文件。一次操作中，两个源文件指向同一目标时，默认的 `cp` 和 `mv` 保留第一次写入，第二次报错。`mv -n` 和 `mv --update=none` 跳过重名项，`mv --update=none-fail` 报告冲突。三种防覆盖写法都会继续处理其余文件。用 `reme shell cmd="mv --help"` 查看支持的选项。

常用选项的行为见下表。`-f` 不能绕过工作区授权，也不能让 `cp` 覆盖只读文件。

| 操作 | 结果 |
| --- | --- |
| `ls`、`ls -p`、`ls -T 4` | 默认每行一个名称。`-p` 给目录加 `/`。`-T` 接受制表宽度，单列输出通常看不到变化 |
| `du -b FILE`、`du --apparent-size FILE` | 前者按字节，后者默认按 1 KiB 向上取整。目录大小和已分配空间取决于存储后端 |
| `find DIR -name '*.md'` | 条件用单横线，名称模式单独传入并加引号。`-print0` 只输出执行到该动作的路径 |
| `head -n -1 FILE`、`tail -c +2 FILE` | 前者去掉最后一行，后者从第 2 个字节开始 |
| `diff A B`、`diff -u A B` | 分别使用普通和统一格式。内容相同返回 0，有差异返回 1 |
| `cp -f A B`、`mv -f A B` | 在授权范围内覆盖普通文件，仍然检查源和目标是否为同一文件 |
| `mv --update=none-fail A B` | 改名时不覆盖。目标已存在则报错并返回 1，后续 `&&` 命令不会执行 |
| `mv --update=none A B`、`mv -n A B` | 目标已存在则静默跳过，仍返回成功。`--no-clobber` 等同于 `-n`。`-f` 和 `-n` 同时出现时以最后一个为准 |

执行脚本前，ReMe 会先检查能确定的路径和所需权限。例如，`cp` 要求源文件可读、目标可写，`mv` 要求两端都可写。

假设 `MISSING` 不存在，`NOTE` 是已有文件。执行 `ls MISSING NOTE` 或 `find MISSING NOTE` 时，两者都会输出 `NOTE` 的路径，并在标准错误中报告缺失的路径。此时 `ls` 返回 2，`find` 返回 1。把普通文件误写成以 `/` 结尾的目录时也一样。

`cat`、`stat`、`rm` 和 `tee` 遇到这类错误也会继续处理其他路径，最后返回 1。例如，执行 `cp MISSING NOTE DIR` 时，即使第一个文件不存在，`NOTE` 仍可能复制到已有目录。重试前先检查标准错误和 `changed_paths`。用 `xargs -n 1 cat` 逐个读文件时，缺少一个文件也会继续处理后续批次，最后返回 123。

对于 `cat MISSING > FILE`，ReMe 会保留原文件。Bash 可能在开始读取前就清空它。在 `cat MISSING FILE | head -n 1 > OUT` 中，`head` 提前结束也会保留上游已经报告的错误和原来的 `OUT`。参见[离线单测](../../tests/unit/test_shell_linux.py)和 [GNU/Linux 实时对照](../../tests/linux/test_shell.py)。

## 查看和定位

```bash
reme shell cmd="ls remefs://project/mailer"
reme shell cmd="sed -n '1,3p' remefs://project/mailer/tue.md"
reme shell cmd="rg -n '^TODO ' remefs://project/mailer | sort"
```

第一条列目录，第二条只读第 1 到第 3 行。第三条用 [`rg`](../../reme/plugins/file_system/components/file_system/shell/commands.py) 找出所有以 `TODO ` 开头的行，再按文字排序。`|` 左边的命令把结果交给右边的命令。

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

用 `stat FILE` 查看属性，脚本里用 `stat -c '%s %Y %n' FILE` 逐行输出字节数、修改时间（Unix 秒）和文件名。`%F` 是文件类型，`%%` 是百分号。修改几行正文时优先用 [apply_patch](./memory_files.md#patch)。

## 这些引号和符号是谁在处理？

本机终端先处理引号，再把 `cmd` 的值交给服务端的 [ReMe Shell](./shell_engine.md)。每次[执行](../../reme/plugins/file_system/components/file_system/shell/executor.py)都从工作区根目录开始，变量只在这一次调用中有效。

| 写法 | 会发生什么 |
| --- | --- |
| `reme shell cmd="echo hello" > out.txt` | 右引号外的 `>` 由本机终端处理，写到电脑上 |
| `reme shell cmd="echo hello > remefs://project/out.txt"` | 引号里的 `>` 由 ReMe 处理，写到工作区 |
| `reme shell < report.sh` | 本机读脚本，ReMe 执行里面的命令 |

`>` 和 `tee FILE` 覆盖可写文件。`>>`、`tee -a FILE` 和 `tee --append FILE` 追加内容。没有文件参数时，`tee` 只把输入复制到标准输出。仅新建时用 `set -C && echo hello > "$p"`。`set -C` 只保护本次调用中的 `>`，不影响 `tee`、追加、`cp` 或 `mv`。`>|` 允许这一次覆盖，`set +C` 恢复默认行为。若目标已存在，`2>/dev/null > FILE` 会隐藏覆盖错误，`> FILE 2>/dev/null` 会显示错误。

要在一段脚本里反复用同一个变量，像下面这样把整段一起传过去。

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

要把整个循环的输出保存到可写目录，把最后一行改为 `done > "$dir/todos.txt"`。用 `done >> "$dir/todos.txt"` 可以追加。条件块也支持 `fi > 文件` 和 `fi >> 文件`。目标路径在执行循环或条件判断前确定，块内的普通变量赋值在块结束后仍然有效。

命令成功但输出为空时，普通 `>` 会清空目标。要保留已有目标，在循环前执行 `set -C`，结尾仍写 `done > "$dir/todos.txt"`。

## 只用 Shell 也能运行 Python

默认命令权限下，只要启用了 Python Job，`shell` 就能调用 `python` 和 `python3`。两个名字共用同一个 [Python 运行环境](./python.md)，预置了 `reme` 对象。这里假设已安装 WASI。未安装时 Python 默认关闭，若显式开启宿主执行，脚本会拥有服务账号的权限。用 `-c` 传入代码，管道数据会送进 `sys.stdin`。

```bash
reme shell <<'SH'
rg -n '^TODO ' remefs://project/mailer | python -c 'import sys; print(sum(1 for _ in sys.stdin))'
SH
```

如果脚本需要主动读文件，可以用带引号的结束标记把多行代码原样传入。下面的例子打印周一笔记里的待办数。

```bash
reme shell <<'SH'
python3 - <<'PY'
r = reme.grep("-c", "^TODO ", "remefs://project/mailer/mon.md")
print(int(r))
PY
SH
```

两段示例中的 `python` 和 `python3` 可以互换。脚本不能启动另一个 Python，也不能把管道数据或文件路径直接当成程序。可用命令和路径受[配置](./configuration.md#commands)限制。

如果 Python、`awk` 或 `xargs` 以非零状态退出，即使 `head` 提前停止读取，ReMe 也会保留退出码，阻止 `>`、`>>` 和下游的 `tee` 写入不完整的内容。之前已完成的写入会保留。只读管道的退出码取最后一条命令的退出码。

<a id="区分零匹配、文件缺失和读取错误"></a>

## 区分零匹配、文件缺失和读取错误 {#exit}

以 `grep -c` 为例，匹配行数和命令是否成功要分开看。在[原始笔记](./quick_start.md#notes)上逐条运行，后两条会返回非零退出码。

```bash
reme shell cmd="grep -c '^TODO ' remefs://project/mailer/mon.md"
reme shell cmd="grep -c '^DONE ' remefs://project/mailer/mon.md"
reme shell cmd="grep -c '^TODO ' remefs://project/mailer/missing.md" --json
```

第一条找到一行，打印 `1`，退出码为 `0`。第二条没匹配到，打印 `0`，退出码为 `1`。第三条加了 `--json`，Job 失败时 CLI 退出码是 `1`。查看响应可见 `metadata.reme_shell.exit_code` 为 `2`，`metadata.reme_shell.error.code` 为 `not_found`。去掉 `--json` 就能直接拿到 Shell 的退出码 `2`。

在脚本里用 `$?` 取上一条命令的退出码。`2>&1` 把标准错误送到标准输出当前指向的位置。使用 `> "$file" 2>&1` 时，两路输出按写入顺序进入文件，WASI Python 也遵循这条规则。使用 `2>&1 > "$file"` 时，只有标准输出写入文件。`2>/dev/null` 丢弃标准错误。见 [Python 示例](./python.md#counts)。

`od -c` 逐字节显示字符、换行和不可打印字节，左侧是八进制偏移量。连续重复的完整行会折叠成 `*`，加 `-v` 可以展开。检查行尾时可直接读取原始文件。

```bash
reme shell cmd="od -c remefs://project/mailer/mon.md"
```

## 提取匹配片段和处理 JSON

`rg --fixed-strings` 和 `grep -F` 都可按字面量搜索。加 `-x` 匹配整行，加 `--no-filename` 去掉文件名前缀。`cat -A` 会把制表符显示为 `^I`，在换行前标出 `$`。`sed` 的基本正则用 `\(...\)` 捕获分组，加 `-E` 后用 `(...)`。`jq` 支持字符串插值和顶层管道的 `as $变量` 绑定。

```bash
reme shell <<'SH'
echo 'mail:42' | sed 's/^\([a-z]*\):\([0-9]*\)$/\2 \1/'
echo '{"id":42,"event":"accepted"}' | jq -r '.id as $id | "\($id)=\(.event)"'
SH
```

想知道每个消息编号提到了几次？`rg -o` 和 `grep -o` 只留下匹配的那段文字。结合计数时，`rg -co` 统计匹配次数，`grep -co` 统计匹配行数。下面的 `<` 把两篇笔记分别送给 `rg`，最后统计每个编号出现了几次。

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
reme shell cmd="rg -n TODO remefs://project/mailer" --json
```

- **命令被拒绝。** 检查 Shell 和 Python 共用的[命令白名单](./configuration.md#commands)、当前步骤和目录权限。
- **选项不支持。** 以 ReMe 的[命令帮助](../../reme/plugins/file_system/components/file_system/shell/help.py)为准。电脑上装了某个程序，不代表 ReMe 也能运行它。
- **输出很长。** CLI 和直接 HTTP 调用默认最多返回 8 MiB，超限会报错。Agent 和 SDK 的[预览上限](../../reme/plugins/file_system/schema/file_system_config.py)默认为 64 KiB，截断时 `metadata.reme_shell.truncated` 为真。用 `head` 查看开头，或交给 [Python](./python.md) 汇总。
- **脚本中途失败。** 先查 `exit_code`、`stderr` 和 `changed_paths`，再打开改过的文件。前面成功的写入可能还在，重跑前尤其要检查追加操作。

## 从命令到文件操作

[执行流程](./shell_engine.md)解释管道何时停止读取、每个命令如何共享限额。要把找到的待办标记为完成，用[补丁](./memory_files.md#patch)匹配原文再替换。

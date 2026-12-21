# Shell

每次 `reme shell` 从工作区根目录开始。宿主终端解析引号和输入重定向，ReMe 只执行支持的命令与参数。别依赖上次调用的目录或变量。

## 查看和定位

```bash
reme shell cmd="ls remefs://project/mailer"
reme shell cmd="grep -n TODO remefs://project/mailer/*.md | head -n 3"
reme shell <<'SH'
for note in remefs://project/mailer/*.md; do
  echo "$note"
  sed -n '1,2p' "$note"
done
SH
```

带引号的 `'SH'` 让 Bash 原样传入变量。上例使用[快速开始](./quick_start.md)的两份笔记。

## 查询当前时间

`reme shell cmd="date +%FT%T%z"` 使用应用的 `timezone` 并输出 UTC 偏移量。用 `reme shell cmd="date -u +%FT%TZ"` 查询 UTC。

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

## 用补丁改一行

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Update File: remefs://project/mailer/mon.md
@@
-TODO trace message 42
+DONE trace message 42
*** End Patch
PATCH
reme shell cmd="cat remefs://project/mailer/mon.md"
```

第二次运行同一补丁时旧内容已变化，应先读回原文。涉及图片时，对已有文件使用 `reme view_image path=remefs://resource/trace.png`。完整命令范围见[用户 Skill](./reference/skills.md)。

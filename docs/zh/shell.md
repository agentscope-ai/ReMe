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

# Python CodeAct

用 Shell 找一行原文，用 Python 处理跨文件的逻辑。`reme python` 在独立 WASI 沙箱执行，预置的 `reme` 对象提供授权文件操作。不要依赖宿主机的 Python 包、网络和本地路径。

![Shell 和 Python 共用授权文件路径](../figure/reme5/files.svg)

## 统计项目待办

完成[笔记写入](./quick_start.md#notes)后，用 `iter_grep` 逐条读匹配。按整行去重，保留各行来源，直接打印到终端。

```bash
reme python <<'PY'
tasks = {}
for hit in reme.iter_grep("^TODO ", "remefs://project/mailer", glob="*.md"):
    tasks.setdefault(hit.text.strip(), []).append(f"{hit.path}:{hit.line}")
for task, sources in tasks.items():
    print(task, *sources)
PY
```

## 修改已有文件

下面的命令会给周一的示例笔记添加标题，正文行号会变化。

```bash
reme python <<'PY'
p = "remefs://project/mailer/mon.md"
v = reme.stat(p).version
body = reme.cat(p).text
if not body.startswith("# Monday"):
    reme.tee(p, stdin="# Monday\n\n" + body, expected_version=v)
PY
```

版本冲突表示读取期间有其他写入。请重新读取，确认差异后再提交。脚本中断时，之前的写入可能已生效，重试前先检查结果。

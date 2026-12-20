# Python CodeAct

用 Shell 找一行原文，用 Python 处理跨文件的逻辑。`reme python` 在独立 WASI 沙箱执行，预置的 `reme` 对象提供授权文件操作。不要依赖宿主机的 Python 包、网络和本地路径。

## 合并待办并保留来源

先完成[笔记写入](./quick_start.md#notes)。要是已有 `handoff.md`，在运行下面的代码前换一个输出名。

```bash
reme python <<'PY'
tasks = {}
for hit in reme.iter_grep("^TODO ", "remefs://project", glob="*.md"):
    tasks.setdefault(hit.text.strip(), []).append(f"{hit.path}#{hit.line}")
lines = [f"{task} ({', '.join(refs)})" for task, refs in tasks.items()]
reme.tee("remefs://project/handoff.md", stdin="\n".join(lines), create_only=True)
print(len(tasks))
PY
reme shell cmd="cat remefs://project/handoff.md"
```

`iter_grep` 逐项读取匹配，适合批量处理。这里按整行去重，措辞不同的事项仍会分开。输出大时只打印计数和文件路径。

## 修改已有文件

```bash
reme python <<'PY'
p = "remefs://project/handoff.md"
v = reme.stat(p).version
body = reme.cat(p).text
if not body.startswith("# Handoff"):
    reme.tee(p, stdin="# Handoff\n\n" + body, expected_version=v)
PY
```

版本冲突表示读取期间有其他写入。请重新读取，确认差异后再提交。脚本中断时，之前的写入可能已生效，重试前先检查结果。

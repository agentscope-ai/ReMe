# 十分钟完成一次交接

示例使用两份虚构的邮件故障记录。目标是找出重复的待办，保存一份带出处的交接文件。全程无需模型密钥。

## 启动文件服务

在 ReMe 源码根目录打开两个 Bash 终端，使用同一个 Python 3.11+ 虚拟环境，并准备 Rust 工具链。请使用新的工作区，避免覆盖同名笔记。第一个终端执行后保持运行。

```bash
python -m pip install ./rust -e .
reme start config=file_system workspace_dir=.reme-shell-demo/mailer
```

## 写入两份记录 {#notes}

第二个终端先执行 `reme health_check` 确认服务可用，然后运行以下命令。

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Add File: project/mon.md
+Mail 42 arrived twice after a timeout.
+TODO trace message 42
*** Add File: project/tue.md
+The server accepted mail 42 before the client timed out.
+TODO trace message 42
+TODO test retry with the same message ID
*** End Patch
PATCH
reme shell cmd="grep -n TODO remefs://project/*.md"
```

会看到三行，其中 `trace message 42` 出现两次。若要跟着[博客](./blog/reme5.md)体验，可在这里切换到文章继续。

## 合并并保留出处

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

输出的计数是 `2`。其中一项同时指向 `mon.md#2` 和 `tue.md#2`。脚本用 `#` 后的数字记录当时的行号。打开一个新终端，重复最后一条命令即可读取交接结果。

## 结束和重跑

在第一个终端按 Ctrl+C 停止服务。本地文件仍在 `.reme-shell-demo/mailer`。重启同一工作区即可继续阅读。`create_only=True` 会拒绝覆盖已有清单，重做实验请换工作区。下一步可以[接入 Agent](./integration.md)或[启用自动整理](./configuration.md)。

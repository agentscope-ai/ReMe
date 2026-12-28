# Shell 执行原理

<a id="linux-style-shell"></a>
验证[命令行为是否与 Linux 一致](./shell.md#linux)时，在 Linux 和 ReMe 的各存储后端上用相同的输入和参数运行命令，对比标准输出、退出码和文件变化。ReMe 始终检查工作区权限和资源限制。

在[示例笔记](./quick_start.md#notes)中只找第一条待办，`head` 取到一行就能让上游停止搜索。

```bash
reme shell cmd="rg -n '^TODO ' remefs://project/mailer | head -n 1"
```

一次调用只返回一条匹配及其文件路径和行号。例如 `remefs://project/mailer/mon.md:2:TODO trace message 42`。先出现哪份笔记取决于遍历顺序。

![Python 解析并预检脚本，Rust 处理匹配和截取。head 取得一行后可以关闭输入](../figure/reme5/shell.svg)

## 脚本在哪里执行

服务内置的虚拟 Shell 执行 `cmd`，每次调用从工作区根目录开始，变量只在本次有效。存储服务器无需安装 `rg`。[解析器](../../reme/plugins/file_system/components/file_system/shell/parser.py)先把脚本转成语法树。

```text
Pipeline
├─ Command   rg    -n  '^TODO '  remefs://project/mailer
└─ Command   head  -n  1
```

[预检](../../reme/plugins/file_system/components/file_system/shell/preflight.py)覆盖整个脚本，包括命令替换和不会执行的分支。先检查静态命令名、选项、已知路径和管道长度。变量和通配符展开后，再检查实际路径。见 [Shell 用法](./shell.md)。

## 重定向写到哪里？

对比下面两行。两者都可能覆盖已有文件。

```text
reme shell cmd="echo draft > remefs://project/mailer/check.txt"
reme shell cmd="echo draft" > check.txt
```

- **引号内**由服务[解析重定向](../../reme/plugins/file_system/components/file_system/shell/executor.py)。目标须唯一且可写。管道通过错误检查后，[文件操作层](../../reme/plugins/file_system/runtime/files.py)将暂存的输出写入工作区。`>` 替换，`>>` 追加。 同一次调用内，`set -C` 阻止 `>` 覆盖已有文件。`>|` 只强制覆盖一次，`set +C` 恢复默认行为。
- **引号外**由当前终端写入本地的 `check.txt`。服务只收到 `echo draft`。

在 `done` 或 `fi` 后使用 `>` 或 `>>`，整个块共用一次重定向和一份 `max_redirect_bytes` 额度。块内读文件失败且没有用 `||` 处理时，ReMe 丢弃暂存输出，保留目标文件原有内容。块内其他已完成的写入不会回滚。`grep -c` 没有匹配时仍会写出完整的计数 `0`。

## 为什么能提前停止

**命令内部**，Storage 提供已授权的内容。Rust 的 `RemeEngine.open()` 为一项计算创建 [`RemeStream`](../../rust/src/runtime/stream.rs)。驱动按实际消耗的字节推进输入，取回事件或输出。文件搜索保留每个文件的边界，Python 把匹配事件格式化为路径、行号和文本。

**命令之间**，[Pipe](../../reme/plugins/file_system/components/file_system/engine.py) 按块传递输出。在 `cat "$a" "$b" | head -n 1` 中，`head` 读到第一行就可以停止，`cat` 也可能不用读取 `b`。如果末尾接了 `> "$out"` 或 `| tee "$out"`，管道会丢弃多余输出，等待 `cat` 执行完毕。如果 `b` 不存在，`out` 保持原样。用 `2>&1` 送入管道的标准错误也遵循同一规则。

[小文件测试](../../tests/unit/test_shell_batching.py)在 Local 和 SQLite 各建 67 个文件，每个恰好命中一行。

| 操作 | 测试观察 |
| --- | --- |
| 完整搜索 | 后端分三组批读，分别请求 32、32、3 个文件 |
| 同一搜索接 `head -n 5` | 按需调用五次 `read_bytes`，未启用批读 |

这是后端读取接口的调用次数。命中都在末尾时，仍可能读完整个目录。下面的 `sort -u` 也要看完输入才能确定结果。对未修改的示例笔记，输出为 `2`。

```bash
reme shell cmd="cat remefs://project/mailer/*.md | grep '^TODO ' | sort -u | wc -l"
```

[默认限制](../../reme/plugins/file_system/schema/file_system_config.py)为每条管道最多 8 个命令，每次调用管道累计传输 8 MiB，CLI 和直接 HTTP 调用的输出上限为 8 MiB。Agent 和 SDK 的预览最多显示 64 KiB，显示不全时检查 `truncated`。管道中的 Python 也共用传输额度。见[引擎协议](../../rust/README_ZH.md)和[小文件实测](../../benchmark/performance/README_ZH.md)。

## 为什么脚本失败了，文件还在

在新的演示目录中试以下两个反例，确保 `check.txt` 和 `missing.md` 起初都不存在。每组第一条调用都会故意失败，随后单独运行第二条检查结果。

```bash
reme shell <<'SH'
echo draft > remefs://project/mailer/check.txt
if test -f remefs://project/mailer/missing.md; then
  no_such_command
fi
SH
reme shell cmd="test -f remefs://project/mailer/check.txt || echo absent"
```

即使分支条件不成立，预检也会拒绝未注册的命令。写入尚未发生，第二条命令输出 `absent`。

```bash
reme shell <<'SH'
echo draft > remefs://project/mailer/check.txt
cat remefs://project/mailer/missing.md
SH
reme shell cmd="cat remefs://project/mailer/check.txt"
```

这次运行到 `cat` 才发现文件缺失。先前写入仍然有效，回读得到 `draft`。重试前用 `--json` 查看 `changed_paths`。只读管道通常采用最后一级的退出状态，上游是否匹配还可以查看 `stages` 和 `stderr`。

要保留每条待办来自哪几份笔记，可以把分组和计数交给 [Python CodeAct](./python_engine.md)。

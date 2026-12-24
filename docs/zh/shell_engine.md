# Shell 执行原理

<a id="linux-style-shell"></a>
如果你只想知道第一条待办写在哪儿，没必要让助手先读完所有笔记。在[快速开始](./quick_start.md#notes)里写好两份笔记后，试试这条命令。

```bash
reme shell cmd="rg -n '^TODO ' remefs://project/mailer | head -n 1"
```

一次调用只返回一条匹配及其文件路径和行号。例如 `remefs://project/mailer/mon.md:2:TODO trace message 42`。先出现哪份笔记取决于遍历顺序。

![Python 解析并预检脚本，Rust 处理匹配和截取。head 取得一行后可以关闭输入](../figure/reme5/shell.svg)

## 脚本在哪里执行

你在终端里输入命令，终端把 `cmd="…"` 里那段文字交给 ReMe。真正执行 `rg` 和 `head` 的是 ReMe 自带的虚拟 Shell。它只支持一部分命令和参数，存文件的机器上不用安装 `rg`。

每次调用都会从工作区根目录重新开始。上次设置的变量，这次得重新设置。

[Python 解析器](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/file_system/shell/parser.py)把脚本组织成语法树。上例的简化结构如下。

```text
Pipeline
├─ Command   rg    -n  '^TODO '  remefs://project/mailer
└─ Command   head  -n  1
```

注册表区分选项和路径。[预检器](../../reme/components/file_system/shell/preflight.py)检查整段程序，包括命令替换和可能不会运行的分支。静态命令名、选项、已知路径和管道长度会被检查。变量和通配符展开后，文件系统仍会检查真实路径。多行脚本和引号示例见 [Shell 用法](./shell.md)。

## 重定向写到哪里？

同一个 `>` 放在引号内外，执行写入的程序就变了。下面只对照写法，两种形式都会写文件，目标已有内容时可能被覆盖。

```text
reme shell cmd="echo draft > remefs://project/mailer/check.txt"
reme shell cmd="echo draft" > check.txt
```

第一行由服务里的[执行器](../../reme/components/file_system/shell/executor.py)解析目标，变量展开后必须得到唯一的路径。它在启动管道前检查目标的写权限，暂存输出，管道通过错误检查后再交给[文件操作层](../../reme/components/file_system/runtime/operations.py)写入。`>` 替换内容，`>>` 追加内容。[记忆文件系统](./memory_fs.md)决定目标落在哪个存储后端。

第二行的 `>` 由你当前终端解释。服务只看见 `echo draft`，客户端输出保存在当前目录的 `check.txt`。排查写入位置时，先确认引号在哪里结束。

## 为什么能提前停止

**命令内部**，Storage 提供已授权的内容。Rust 的 `RemeEngine.open()` 为一项计算创建 [`RemeStream`](../../rust/src/runtime/stream.rs)。驱动按实际消耗的字节推进输入，取回事件或输出。文件搜索保留每个文件的边界，Python 把匹配事件格式化为路径、行号和文本。

**命令之间**，Python 的 [Pipe](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/file_system/runtime/engine.py) 按块传递输出。下游没处理完，上游就等待。下游取够一行可以关闭输入，上游就有机会少读后面的文件。普通 Shell 调用最后返回一份结果。

[小文件测试](https://github.com/agentscope-ai/ReMe/blob/main/tests/unit/test_shell_batching.py)在 Local 和 SQLite 各建 67 个文件，每个恰好命中一行。

| 操作 | 测试观察 |
| --- | --- |
| 完整搜索 | 后端分三组批读，分别请求 32、32、3 个文件 |
| 同一搜索接 `head -n 5` | 按需调用五次 `read_bytes`，未启用批读 |

这是后端读取接口的调用次数。命中都在末尾时，仍可能读完整个目录。下面的 `sort -u` 也要看完输入才能确定结果。对未修改的示例笔记，输出为 `2`。

```bash
reme shell cmd="cat remefs://project/mailer/*.md | grep '^TODO ' | sort -u | wc -l"
```

默认一条管道最多串起 8 个命令。一次调用里，管道累计最多传递 8 MiB 数据，最终最多显示 64 KiB。怀疑输出没显示完，可以看 `truncated`。

管道里的 Python 分块输出数据，也受这 8 MiB 的限制。如果后面的 `head` 已经拿够了行数，ReMe 就会关闭运行 Python 的隔离环境。详见[限制定义](https://github.com/agentscope-ai/ReMe/blob/main/reme/schema/shell.py)、[引擎协议](https://github.com/agentscope-ai/ReMe/blob/main/rust/README_ZH.md)和[小文件实测](../../benchmark/performance/README_ZH.md)。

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

这次运行到 `cat` 才发现文件缺失。先前写入仍然有效，回读得到 `draft`。重试前查看 CLI 的 `[Modified]` 或结构化结果里的 `changed_paths`。只读管道通常采用最后一级的退出状态，上游是否匹配还可以查看 `stages` 和 `stderr`。

要保留每条待办来自哪几份笔记，可以把分组和计数交给 [Python CodeAct](./python_engine.md)。

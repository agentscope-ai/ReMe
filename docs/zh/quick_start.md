# 用 Shell 和 Python 查项目笔记

在 `mailer` 项目中写两份示例笔记，找出重复待办，再回到原文核实邮件超时的原因。全程无需模型密钥。

## 启动文件服务

准备 Python 3.11 或更高版本，在同一个虚拟环境中打开两个终端。使用新的演示目录，避免覆盖同名笔记。终端一安装 ReMe 并保持服务运行。

```bash
python -m pip install "reme-ai[core]"
reme start config=file_system workspace_dir=.reme-shell-demo/mailer
```

从源码安装时，在仓库根目录用 `python -m pip install -e ".[core]"` 替换第一条命令。这里选择 `file_system`，只操作演示文件。单独运行 `reme start` 会启动包含会话采集的 [default 预设](./configuration.md)。

## 写入两份记录 {#notes}

终端二运行 `reme health_check`，看到 `healthy` 后写入两份笔记。工作区路径统一用 `remefs://`，补丁头也一样。

```bash
reme shell cmd="mkdir -p remefs://project/mailer"
reme apply_patch <<'PATCH'
*** Begin Patch
*** Add File: remefs://project/mailer/mon.md
+Mail 42 arrived twice after a timeout.
+TODO trace message 42
*** Add File: remefs://project/mailer/tue.md
+The server accepted mail 42 before the client timed out.
+TODO trace message 42
+TODO test retry with the same message ID
*** End Patch
PATCH
```

查找所有待办，保留文件路径和行号。

```bash
reme shell cmd="grep -n TODO remefs://project/mailer/*.md"
```

**输出**

```text
remefs://project/mailer/mon.md:2:TODO trace message 42
remefs://project/mailer/tue.md:2:TODO trace message 42
remefs://project/mailer/tue.md:3:TODO test retry with the same message ID
```

会看到三行，其中 `trace message 42` 出现两次。若要跟着[博客](./blog/reme5.md)体验，可在这里切换到文章继续。

## 统计不同的任务

```bash
reme python <<'PY'
notes = reme.iter_grep("^TODO ", "remefs://project/mailer", glob="*.md")
print(len({hit.text.strip() for hit in notes}))
PY
```

**输出**

```text
2
```

Python 对相同的待办行去重，只打印数量。两份笔记都保持原样。

## 核实周二的记录

```bash
reme shell cmd="head -n 1 remefs://project/mailer/tue.md"
```

**输出**

```text
The server accepted mail 42 before the client timed out.
```

服务端先收到了邮件，客户端随后才超时。下一步可以检查同一消息 ID 重试时是否会重复投递。

这里的 `mailer` 是示例目录名。启用自动整理时，还需要[映射项目工作目录](./context.md)。在终端一按 Ctrl+C 停止服务。用同一工作区重启可再次读取笔记，或继续[接入 Agent](./integration.md)。

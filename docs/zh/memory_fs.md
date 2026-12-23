# 记忆文件系统

你刚用 Shell 改完一份笔记，Python 怎么知道去哪儿读？**用同一个工作区里的同一条路径就行。** ReMe 先检查你有没有权限，再去对应的文件夹、数据库或远程服务器读写文件。

## 一份笔记，三种线索

假设邮件项目有一份 `remefs://project/mailer/retry.md`。下例展示它的内容，无需先创建文件。

```markdown
---
description: Retry policy for outbound email
memory_tags: [mail, retry]
---
Keep one retry until we verify deduplication.
See the [server record](./tue.md).
```

| 想知道什么 | 文件里有什么 | 对应机制 |
| --- | --- | --- |
| 目前决定是什么？ | 正文里写着先保留一次重试 | [全文索引](./indexes/full_text.md)查找相关片段 |
| 哪些笔记讨论重试？ | YAML 文件头里的 `memory_tags` | [标签索引](./indexes/tags.md)按 `retry` 筛选 |
| 依据在哪里？ | 指向同目录 `tue.md` 的相对链接 | [链接图索引](./indexes/links.md)记录引用关系 |

这三种线索来自同一个文件。[Markdown 解析器](../../reme/components/index/markdown.py)分离文件头和正文，[链接解析器](../../reme/components/index/resolver.py)根据当前笔记的位置解析相对路径。直接读文件可以立即核对已写入的内容，索引需要等变更处理完成。普通笔记也不会自动成为 `list_context` 的结果，后者读取[符合目录规则的摘要](./indexes/context.md)。

## 从逻辑路径到实际文件

在[体验记忆](./quick_start.md#notes)中写好两份笔记后，试着从周二的原文取出第一行。

```bash
reme shell cmd="head -n 1 remefs://project/mailer/tue.md"
```

```text
The server accepted mail 42 before the client timed out.
```

1. **解析路径。** [RemePath](../../reme/schema/file_path.py) 解析 `remefs://` 下的路径段。这里的 `project` 是工作区里的目录。服务从启动配置中确定工作区，客户端当前所在的目录不会改变这次读取的位置。
2. **检查权限。** [文件 Step](../../reme/steps/file_system/_base.py) 确定本次请求的访问范围。[ScopedFileOps](../../reme/components/file_system/runtime/files.py) 在访问存储前核对路径和操作。对某份笔记有读权限，也可能无权把结果重定向到同一目录。
3. **读取内容。** [FileSystem](../../reme/components/file_system/service.py) 使用配置的 Storage。以默认 Local 和教程的工作区为例，实际文件是服务启动目录下的 `.reme-shell-demo/mailer/project/mailer/tue.md`。

| 后端 | 相同路径的内容在哪里 | 读写方式 |
| --- | --- | --- |
| [Local](../../reme/components/storage/local.py) | 本地工作区的存储根目录下 | 通过操作系统文件接口访问，可直接用编辑器打开 |
| [SQLite](../../reme/components/storage/sqlite.py) | 数据库中 | 通过数据库操作读取文件内容和元数据 |
| [SSH](../../reme/components/storage/ssh.py) | 远端配置的目录下 | 通过 SSH 运行远端文件操作 |
| [SFTP](../../reme/components/storage/sftp.py) | 远端配置的目录下 | 通过 SFTP 子系统读写 |

从 Local 换到 SQLite 后，就算输入同一条路径，也不会自动看到以前的文件。换存储时，旧笔记还留在原来的地方。两个 Agent 想共享刚写入的记录，最简单的办法是连接同一服务，并给双方相应的访问权限。配置示例见[工作区与存储](./file_system.md)。

## Local 如何处理并发读写

假设两个 Agent 都读到了同一份重试方案。第一个刚保存了新结论，第二个还拿着旧版本。这里有两个不同的问题。

- **读者会看到只写了一半的文件吗？** Local 先在同一目录里写好临时文件，保存完整后再一次性替换原文件（原子替换）。遍历目录时分批返回条目，打开文件时避免跟随符号链接。读取完成后还会核对已打开文件和当前路径的版本，变化时报告 `file_conflict`。
- **第二个 Agent 会覆盖第一个的结论吗？** 有可能。一次换掉整个文件，只能保证文件写完了，不能保证第二个助手手里的版本是最新的。带上读取时的 `expected_version`，Local 会在写入前和发布前检查条件。版本冲突后应重新读取并合并修改。只允许新建时可用 `create_only`。

这种保护是按文件生效的。比如脚本要改三份笔记，改第三份时出错了，前两份可能已经保存。实现见 [LocalStorage](../../reme/components/storage/local.py) 的 `_read_small`、`_verify_read` 和 `write_bytes`，以及[文件写入逻辑](../../reme/components/file_system/runtime/operations.py)。

## 搜索小文件时，Rust 加速了哪一步？

对目录运行 `rg` 时，服务先找到允许访问的文件，再把内容交给 Rust。这里有两处可以分别观察的优化。

**小文件攒在一起读。** 搜整个目录时，[ReMe](../../reme/components/file_system/runtime/files.py) 逐个检查文件权限，再把小文件分组交给[存储后端](../../reme/components/storage/base.py)。每组最多 32 个文件，合计最多 64 KiB。这次还能读的数据量不够时，就少放几个。

这样可以少发几次读取请求。Local 仍会逐个打开文件，SQLite 也支持分组读取。文件太大，或者存储后端不支持批量读取时，[ReMe](../../reme/components/file_system/runtime/text.py) 可以边读边处理。

**让 Rust 流式匹配文本。** [Shell](../../reme/components/file_system/shell/compute.py) 选择搜索方式，[引擎驱动](../../reme/components/file_system/runtime/engine.py)把带文件边界的数据交给 [Rust 匹配器](../../rust/src/ops/search/matcher.rs)。匹配结果仍能指向各自的文件和行号。这里的 Rust 计算可供不同存储后端共用。

如果只需要第一条证据，提前停止往往比批读更有用。下一篇用[搜索管道接上 head](./shell_engine.md)，对照[小文件测试](../../tests/unit/test_shell_batching.py)看读取次数怎样变化。

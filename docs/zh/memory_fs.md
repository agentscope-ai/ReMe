# 记忆文件系统

Shell 刚写完一份笔记，Python 怎么找到它？两个工具共用 `remefs://` 路径。服务检查访问权限，再由存储后端读写实际文件。 配置工作区和访问范围见[文件服务](./file_system.md)，修改笔记见[编辑记忆文件](./memory_files.md#draft)。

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

[Markdown 解析器](../../reme/plugins/file_system/documents/markdown.py)把正文和文件头分开。正文可以[搜关键词](./indexes/full_text.md)，`memory_tags` 可以[按标签筛选](./indexes/tags.md)。[链接索引](./indexes/links.md)相对当前笔记解析 `./tue.md`，因而也能反查谁引用了它。

## 从逻辑路径到实际文件

在[体验记忆](./quick_start.md#notes)中写好两份笔记后，试着从周二的原文取出第一行。

```bash
reme shell cmd="head -n 1 remefs://project/mailer/tue.md"
```

```text
The server accepted mail 42 before the client timed out.
```

1. **解析路径。** [RemePath](../../reme/core/schema/file_path.py) 解析 `remefs://` 下的路径段。这里的 `project` 是工作区里的目录。服务从启动配置中确定工作区，客户端当前所在的目录不会改变这次读取的位置。
2. **检查权限。** [文件 Step](../../reme/plugins/file_system/steps/base.py) 确定本次请求的访问范围。[ScopedFileOps](../../reme/plugins/file_system/runtime/files.py) 在访问存储前核对路径和操作。对某份笔记有读权限，也可能无权把结果重定向到同一目录。
3. **读取内容。** [FileSystem](../../reme/plugins/file_system/components/file_system/service.py) 使用配置的 Storage。以默认 Local 和教程的工作区为例，实际文件是服务启动目录下的 `.reme/project/mailer/tue.md`。

| 后端 | 相同路径的内容在哪里 | 读写方式 |
| --- | --- | --- |
| [Local](../../reme/plugins/file_system/components/storage/local.py) | 本地工作区的存储根目录下 | 通过操作系统文件接口访问，可直接用编辑器打开 |
| [SQLite](../../reme/plugins/file_system/components/storage/sqlite.py) | 数据库中 | 通过数据库操作读取文件内容和元数据 |
| [SSH](../../reme/plugins/file_system/components/storage/ssh.py) | 远端配置的目录下 | 通过 SSH 运行远端文件操作 |
| [SFTP](../../reme/plugins/file_system/components/storage/sftp.py) | 远端配置的目录下 | 通过 SFTP 子系统读写 |

相同路径只有指向同一份存储时才共享数据。换后端不会搬迁旧笔记，见[工作区与存储](./file_system.md)。

## Local 如何处理并发读写

两个助手先后修改同一份笔记时，要区分两种风险。

- **读写完整性。** Local 在同一目录写完临时文件再原子替换。读取时核对打开的文件和当前路径，发现变动就报告 `file_conflict`。
- **避免误覆盖。** 用 `set -C` 和 `>` 独占创建。普通覆盖不检查你上次读到的内容。用补丁匹配原文，发生冲突时重读、合并。SFTP 的检查和提交之间仍可能有其他进程写入。

这种保护是按文件生效的。比如脚本要改三份笔记，改第三份时出错了，前两份可能已经保存。实现见 [LocalStorage](../../reme/plugins/file_system/components/storage/local.py) 的 `_read_small`、`_verify_read` 和 `write_bytes`，以及[文件写入逻辑](../../reme/plugins/file_system/components/file_system/operations.py)。

## 搜索小文件时，Rust 加速了哪一步？

**小文件攒在一起读。** 搜整个目录时，[ReMe](../../reme/plugins/file_system/runtime/files.py) 逐个检查文件权限，再把小文件分组交给[存储后端](../../reme/plugins/file_system/components/storage/base.py)。每组最多 32 个文件，合计最多 64 KiB。这次还能读的数据量不够时，就少放几个。

这样可以少发几次读取请求。Local 仍会逐个打开文件，SQLite 也支持分组读取。文件太大，或者存储后端不支持批量读取时，[ReMe](../../reme/plugins/file_system/runtime/text.py) 可以边读边处理。

**让 Rust 流式匹配文本。** [Shell](../../reme/plugins/file_system/components/file_system/shell/compute.py) 选择搜索方式，[引擎驱动](../../reme/plugins/file_system/components/file_system/engine.py)把带文件边界的数据交给 [Rust 匹配器](../../rust/src/ops/search/matcher.rs)。匹配结果仍能指向各自的文件和行号。这里的 Rust 计算可供不同存储后端共用。

如果只需要第一条证据，提前停止往往比批读更有用。下一篇用[搜索管道接上 head](./shell_engine.md)，对照[小文件测试](../../tests/unit/test_shell_batching.py)看读取次数怎样变化。

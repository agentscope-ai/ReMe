# 记忆文件系统

Shell 刚写完一份笔记，Python 怎么找到它？两个工具共用 `remefs://` 路径。服务检查访问权限，再由存储后端读写实际文件。配置工作区和访问范围见[文件服务](./file_system.md)，修改笔记见[编辑记忆文件](./memory_files.md#draft)。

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

即使 URI 相同，也要访问同一份存储才能看到同一份笔记。选用 SQLite 时，第三步改为读取数据库。路径解析和权限检查保持不变。各后端的读写条件见[存储选择](./file_system.md#storage)。

## Local 如何处理并发读写

两个助手先后修改同一份笔记时，要区分两种风险。

- **读写完整性。** Local 在同一目录写完临时文件再原子替换。读取时核对打开的文件和当前路径，发现变动就报告 `file_conflict`。
- **避免误覆盖。** 用 `set -C` 和 `>` 独占创建。普通覆盖不检查你上次读到的内容。用补丁匹配原文，发生冲突时重读、合并。SFTP 的检查和提交之间仍可能有其他进程写入。

这种保护是按文件生效的。比如脚本要改三份笔记，改第三份时出错了，前两份可能已经保存。实现见 [LocalStorage](../../reme/plugins/file_system/components/storage/local.py) 的 `_read_small`、`_verify_read` 和 `write_bytes`，以及[文件写入逻辑](../../reme/plugins/file_system/components/file_system/operations.py)。

## 搜索小文件时，Rust 加速了哪一步？

**小文件攒在一起读。** 搜整个目录时，[ReMe](../../reme/plugins/file_system/runtime/files.py) 逐个检查文件权限，再把小文件分组交给[存储后端](../../reme/plugins/file_system/components/storage/base.py)。每组最多 32 个文件，合计最多 64 KiB。这次还能读的数据量不够时，就少放几个。

这样可以少发几次读取请求。Local 仍会逐个打开文件，SQLite 也支持分组读取。文件太大，或者存储后端不支持批量读取时，[ReMe](../../reme/plugins/file_system/runtime/text.py) 可以边读边处理。

**让 Rust 流式匹配文本。** [Shell](../../reme/plugins/file_system/components/file_system/shell/compute.py) 选择搜索方式，[引擎驱动](../../reme/plugins/file_system/components/file_system/engine.py)把带文件边界的数据交给 [Rust 匹配器](../../engine/src/ops/search/matcher.rs)。匹配结果仍能指向各自的文件和行号。这里的 Rust 计算可供不同存储后端共用。

如果只需要第一条证据，提前停止往往比批读更有用。下一篇用[搜索管道接上 head](./shell_engine.md)，对照[小文件测试](../../tests/unit/test_shell_batching.py)看读取次数怎样变化。

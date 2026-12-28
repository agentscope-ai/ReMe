# 工作区与存储

**服务启动时选定工作区和存储方式。** 工作区保存笔记、项目绑定和整理进度。默认使用 Local 存储，笔记就是工作区里的 Markdown 文件。在调用 `reme` 的终端切换目录，不会改变服务正在读写的位置。

## 第一次运行，先用本机文件

[安装 ReMe](./installation.md) 后，在终端一进入存放笔记的目录，启动文件服务。如果服务已经运行，直接在终端二检查连接。

```bash
reme start config=file_system
```

默认工作区是启动目录下的 `.reme`。可以在启动时用 `workspace.root` 选择其他目录。

同一个工作区同时只能由一个实例使用。服务、嵌入 Python 的应用、`reme run` 和打开 Local 存储的独立 Task 都会申请同一把锁。服务运行时，可直接用 `reme shell`，也可以通过 HTTP 或 MCP 连接。需要独立运行另一个实例时，请指定不同的 `workspace.root`。请保留 `.reme.lock` 文件，实例退出后操作系统会自动释放锁。

在终端二检查服务并列出项目。新工作区的项目目录可能为空。

```bash
reme health_check
reme shell cmd="ls remefs://project"
```

<a id="同一份笔记有两个地址"></a>

## 同一份笔记有两个地址 {#paths}

以[快速开始](./quick_start.md#notes)里的周二笔记为例。用默认的 Local 存储，你可以从两个地方打开它。

| 从哪儿打开 | 用哪个地址 |
| --- | --- |
| ReMe 的 Shell、Python、MCP 或 HTTP | `remefs://project/mailer/tue.md` |
| 本机编辑器，从启动目录算起 | `.reme/project/mailer/tue.md` |

工作区换了位置，`remefs://` 路径仍然相同。文件名有空格时，ReMe 可能返回 `a%20b.md`。把[返回的路径](../../reme/core/schema/file_path.py)原样传给下一个工具，编辑器里看到的文件名是 `a b.md`。

## Shell 与 Python 如何共享文件

![两种工具使用同一文件系统](../figure/reme-filesystem-flow-animated.svg)

先建好[两份演示笔记](./quick_start.md#notes)。用 Shell 读周一的原文，再让 Python 数行数。两条命令读的是同一份文件，原始笔记有两行。

```bash
reme shell cmd="cat remefs://project/mailer/mon.md"
reme python code="print(len(reme.cat('remefs://project/mailer/mon.md').splitlines()))"
```

如果得到的数字更大，先看文件开头有没有 `---`。给笔记加过标签后，标签所在的文件头也占行数。

## 外部文件工具的目录权限

| 要保存什么 | 放在哪儿 | 能搜正文吗？ |
| --- | --- | --- |
| 团队决定、测试记录 | `project/mailer/` | 可以 |
| 一次对话的进度 | `session/codex/s42/` | 可以 |
| 跨项目的习惯 | `global/` | 可以 |
| 插件整理的资料 | `plugin/auto-finance/` | 可以 |
| 采集到的消息和图片 | `resource/` | 不参与笔记搜索 |

[内置配置](../../reme/builtin/config/file_system.yaml)里，`file_system` 和 `default` 都允许外部文件工具在这五类目录里读写。搜索只收录前四类目录中的 Markdown 笔记。手动建一个项目文件夹不会自动关联代码仓库，关联方式见[项目绑定](./project_memory.md)。

- 能看不一定能改。比如只读服务允许 `cat`，保存时会拒绝。每个工具还要遵守[服务与权限](./runtime.md)里的限制。要传电脑上的文件，见[上传和下载](./integration.md#file-transfers)。
- 请保留 `resource/` 下的会话记录和配套文件。手工改动可能使旧引用的行号失效。Shell 读取当前内容，整理 Agent 依据本批 Inbox 记录复核原文。

## 更换存储

| 如果你希望…… | 选什么 | 使用前要确认 |
| --- | --- | --- |
| 直接用编辑器打开笔记 | [Local](../../reme/plugins/file_system/components/storage/local.py) | 服务进程能读写工作区 |
| 把笔记存在本机数据库里 | [SQLite](../../reme/plugins/file_system/components/storage/sqlite.py) | 用 ReMe 读写数据库里的笔记 |
| 把笔记放到有远程命令行的服务器上 | [SSH](../../reme/plugins/file_system/components/storage/ssh.py) | 能登录，远端有 Shell 和常用 Unix 命令 |
| 远端只提供文件传输服务 | [SFTP](../../reme/plugins/file_system/components/storage/sftp.py) | SFTP 可用，目标目录可写 |

停止当前服务，按[安装页的存储示例](./installation.md#storage)选择启动命令。SSH 和 SFTP 需要 `core` 依赖和已有的可写远端目录。SQLite 示例中的 `notes` 实例把数据写到新工作区的 `storage/sqlite/notes.db`。

每个存储后端只访问配置指定的位置。少量文件可用[下载和上传](./integration.md#file-transfers)传输。

## 保存文件时的权限 {#permissions}

在支持 POSIX 权限的 Local、SSH 和 SFTP 上，ReMe 修改已有文件时保留普通的读、写、执行权限。例如，原本允许同组成员阅读的周报，改完标题后同组成员仍能读。新文件和临时文件默认只有当前账号能读写。SQLite 里的笔记没有单独的系统文件权限。

保存时，ReMe 用写好的文件替换原文件。只有新旧文件属主相同，才会恢复属主权限。所属组也相同时，才会恢复组和其他人的权限。ReMe 不复制特殊权限位。若内容已写入但权限恢复失败，请先检查 `changed_paths` 中的文件，避免重复追加。

用 `apply_patch`、`update_frontmatter` 或上传覆盖已有文件时，服务账号也必须能写入目标文件。

## 避免覆盖并发修改

新建文件用 `set -C && echo hello > FILE`。修改已有内容时，用 `apply_patch` 匹配原文。若发生冲突，请读回最新内容再合并。参见 [Python 编辑示例](./python.md#edits)。

使用 Local 时，如果保存途中有人移走了笔记所在的目录，即使在原位置新建同名目录，ReMe 也会停止这次保存并返回 `file_conflict`。请先确认笔记现在的位置，重新读取内容，再决定是否保存。

SFTP 的修改时间可能只精确到秒。远端没有可靠的变更标识时，ReMe 在完整读取后重新打开文件并核对内容摘要。若读取期间文件发生变化，核对失败会返回 `file_conflict`，复制和重定向会保留原目标。复读和条件写入的校验都计入 `max_total_read_bytes`。Local 在条件写入前需要读取文件核对内容时，也会扣除这部分预算。其他进程仍可能在最后一次检查与提交之间写入。

通过 SSH 或 SFTP 上传时，同一实例会拒绝移动正在保存的文件所在的目录及其上级目录，并返回 `file_conflict`。上传结束或取消并清理完成后，可以重试移动。其他目录仍可使用。

SFTP 在目标文件旁创建私有目录，先设置最终权限并关闭文件，再用重命名替换目标。远端账号需要有创建和删除这个临时目录的权限。

如果错误详情包含 `cleanup_failed=true`，远端可能还留有临时文件或目录。当前实例会继续隐藏它。重启前请让管理员核对远端目录，避免误删用户自己创建的同名前缀文件。

## 保存报错后如何确认结果

先查 `changed_paths`。追加完成后即使后续检查失败，已写入的路径也会保留。移动完成会列出新旧两个路径。重试前先读回文件，避免重复追加。

上传超时后，查看回执里的 `files_copied` 和 `bytes_copied`。例如，上传一个 9 字节的文件，写入前超时会显示 0 个文件、0 字节，写入已确认后超时会显示 1 个文件、9 字节。上传目录时逐个统计，跳过的文件另计。若客户端未收到服务端回执并显示 `outcome=unknown`，请先到目标位置核实。

## 接下来想做什么？

- <span id="用一份补丁修改多个文件"></span>[用补丁修改多个文件](./memory_files.md#multiple)
- <span id="list-frontmatter"></span>[查看描述和标签](./memory_files.md#list-frontmatter)
- <span id="frontmatter"></span>[修改文件头](./memory_files.md#frontmatter)

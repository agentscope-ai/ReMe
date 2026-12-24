# 工作区与存储

**服务启动时选定工作区和存储方式。** 工作区保存笔记、项目绑定和整理进度。默认使用 Local 存储，笔记就是工作区里的 Markdown 文件。在调用 `reme` 的终端切换目录，不会改变服务正在读写的位置。

## 第一次运行，先用本机文件

[安装好 ReMe](./installation.md) 后，在终端一进入准备放演示数据的目录。已有演示服务在运行时，直接去终端二。

```bash
pwd
reme start config=file_system workspace_dir=.reme-shell-demo/mailer
```

记住 `pwd` 打印的目录。这个例子把工作区放在它下面的 `.reme-shell-demo/mailer`。没传 `workspace_dir` 时，默认用启动目录下的 `.reme`。

在终端二激活同一个 Python 环境，确认服务在线，再列出项目。第一次用，项目目录可能是空的。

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
| 本机编辑器，从启动目录算起 | `.reme-shell-demo/mailer/project/mailer/tue.md` |

前一个 `mailer` 属于工作区名字，后一个是项目名。可以把工作区换个名字，项目里的路径照旧。文件名有空格时，ReMe 可能返回 `a%20b.md`。把[返回的路径](../../reme/schema/file_path.py)原样传给下一个工具，编辑器里看到的文件名是 `a b.md`。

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
- 请保留 `resource/` 下的会话记录和配套文件。手工改行号可能让旧引用指向另一句话。按引用核对时，把保存的 `generation` 作为 Shell 的 `expected_generation` 传入。遇到 `source_expired`，重新核对[来源](./data_collection.md)。

## 更换存储

| 如果你希望…… | 选什么 | 使用前要确认 |
| --- | --- | --- |
| 直接用编辑器打开笔记 | [Local](../../reme/components/storage/local.py) | 服务进程能读写工作区 |
| 把笔记存在本机数据库里 | [SQLite](../../reme/components/storage/sqlite.py) | 用 ReMe 读写数据库里的笔记 |
| 把笔记放到有远程命令行的服务器上 | [SSH](../../reme/components/storage/ssh.py) | 能登录，远端有 Shell 和常用 Unix 命令 |
| 远端只提供文件传输服务 | [SFTP](../../reme/components/storage/sftp.py) | SFTP 可用，目标目录可写 |

停止当前服务，按[安装页的存储示例](./installation.md#start)选择启动命令。SSH 和 SFTP 需要 [`core` 依赖](./installation.md#install)和已有的可写远端目录。SQLite 示例中的 `notes` 实例把数据写到新工作区的 `storage/sqlite/notes.db`。

**切换存储不会迁移笔记。** 要找回原有数据，按原配置和路径重启。少量笔记可[下载后重新上传](./integration.md#file-transfers)。要保留项目绑定和会话进度，先[备份工作区](./backup.md)。

## 避免覆盖并发修改

第一次保存，用 `tee --create-only` 防止覆盖同名文件。改已有笔记时，先取版本号，保存时带上它。具体写法见 [Python 的版本检查](./python.md#version)。

## 接下来想做什么？

- <span id="用一份补丁修改多个文件"></span>[用补丁修改多个文件](./memory_files.md#multiple)
- <span id="list-frontmatter"></span>[查看描述和标签](./memory_files.md#list-frontmatter)
- <span id="frontmatter"></span>[修改文件头](./memory_files.md#frontmatter)

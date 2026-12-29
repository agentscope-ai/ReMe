# 设计与架构

从 `reme shell` 跟进代码，会经过应用框架、ReMe 文件系统和 Rust 引擎。沿着同一条路径，可以判断命令在哪里注册、谁决定访问范围，以及数据能否从文件恢复。

![应用框架分派 Job，ReMe 检查路径和读取文件，Rust 处理字节](../figure/reme5/packages.svg)

## 一次调用经过哪里？ {#request}

在[文件服务](./installation.md#file-system)上试一次。第一条命令显示 Job 的公开参数，第二条只输出 `first`。

```bash
reme help name=shell
reme shell cmd="printf 'first\nsecond\n' | head -n 1"
```

1. **入口**　[CLI](../../reme/__main__.py) 通过 [HTTP](../../app/src/services/http.py) 请求 `POST /jobs/shell`。MCP、[应用路由](./routes.md)和[嵌入式调用](./embedding.md)也能进入同一 Job。框架根据[调用者身份](../../app/src/core/access.py)判断可见性。
2. **Job**　[文件系统清单](../../reme/plugins/file_system/plugin.yaml)的 `defaults.jobs.shell` 指定 `fs_shell_step`。[执行器](../../app/src/jobs/job.py)校验输入并按配置执行步骤。
3. **Step**　[文件步骤](../../reme/plugins/file_system/steps/base.py)用 `Ref(FileSystem)` 声明依赖。[组件图](../../app/src/core/dependencies.py)解析出 `components.file_system.default`。步骤取配置和本次授权的交集，限制路径和可执行命令。
4. **组件**　[虚拟 Shell](./shell_engine.md) 解析管道，[引擎](./native_engine.md)执行 `head`。换成文件输入时，[FileSystem](./memory_fs.md)核对路径，通过 `refs.storage` 指向的后端读取数据。[Python 脚本](./python_engine.md)也走这套文件权限。

## 两层分别由哪些插件提供？ {#layers}

[应用框架](../../app/src/core/application.py)可以独立运行，负责配置、依赖、Job、调度和服务。[ReMe](../../reme/core/application/host.py) 在此基础上管理工作区、绑定工具权限并选择预设。

| 插件 | 能力 | 何时启用 |
| --- | --- | --- |
| [`file-system`](../../reme/plugins/file_system/plugin.yaml) | 文件、索引、搜索、查询已保存的摘要 | `plugins=["file-system"]` 即可，无需模型 |
| [`context`](../../reme/plugins/context/plugin.yaml) | 采集、资源副本、收件箱、Skill、记忆助手、提醒 | 依赖 `file-system`。单独加载只注册实现。由[预设](./configuration.md)或自己的 YAML 创建实例并安排运行 |

## 一条记录的三个位置 {#locations}

| 要核对什么 | 默认位置举例 | 谁维护 |
| --- | --- | --- |
| 当时说过什么 | `resource/codex/` | 采集器保存有保留期限的会话副本 |
| 测试证据 | `project/mailer/tue.md` | 你或助手写入的普通笔记 |
| 当前决定 | `project/mailer/SUMMARY.md` | 手写或由项目助手更新的摘要 |

[全文索引](./indexes/full_text.md)读取正文，[标签索引](./indexes/tags.md)读取文件头，[链接图](./indexes/links.md)记录引用。[上下文索引](./indexes/context.md)只收录符合目录和格式约定的摘要。普通笔记可搜索，并不会因此自动生成摘要。

## 从会话到项目决定 {#flow}

[默认预设](../../reme/builtin/config/default.yaml)用 `refs.recipients` 把同一轮对话送给三个助手。下面只跟踪已[绑定项目目录](./project_memory.md#bind)的那一路。

<div class="reme-flow">

1. **[采集](./data_collection.md)** 保存会话副本
2. **[分发](./inbox_scheduling.md)** 引用进入收件箱
3. **[核对](./context_agent.md)** 读取本批证据
4. **[更新](./memory.md)** 决定是否改写摘要
5. **[刷新](./indexes/overview.md)** 按文件更新索引

</div>

`auto_project` 处理项目决定。`auto_memory` 独立维护会话摘要，`auto_dream` 整理跨项目记忆，必要时[发送提醒](./proactive.md)。一个助手处理完，并不代表其他助手已经更新。

## 哪些内容可以重建？ {#recovery}

原文是依据。[索引和快照](./indexes/overview.md)可以从现存文件重建。正文、手写摘要、项目绑定和已确认的处理进度需要保留。恢复工作区时先[核对存储位置](./troubleshooting.md#workspace)，再对照[文件和查询结果](./troubleshooting.md#search-check)。

# Workspace · SQLite 下的完整工作区

假设 `workspace_dir` 是 `.reme/`，文件存储选用 [`sqlite_default`](../../reme/builtin/config/file_system.yaml)。下面两棵树展示同一个工作区。

- **本机目录 `.reme/`** 存放 Agent 自己的会话和 SQLite 数据库。
- **虚拟目录 `remefs://`** 在这个数据库里，存放任务说明、开关、收件进度、对话原文、整理好的记忆和索引。

例如，`remefs://auto_memory/codex/abc/OVERVIEW.md` 的内容保存在 `.reme/storage/sqlite/sqlite_default.db` 里。磁盘上不会再生成一份 `.reme/auto_memory/codex/abc/OVERVIEW.md`。

<a id="local"></a>

## 1. 本机目录 · `workspace_dir`

本例用 AgentScope 执行整理任务。`reme_agents/` 保存会话。[内置技能](./skill.md)直接从安装包加载。

```text
.reme/                                      # workspace_dir
├── .reme.lock                              # 工作区锁
├── storage/
│   └── sqlite/
│       ├── sqlite_default.db               # 下方整棵 remefs:// 目录树
│       ├── sqlite_default.db-wal           # 运行时可能出现的写入日志
│       └── sqlite_default.db-shm           # 运行时可能出现的共享内存文件
└── reme_agents/
    └── .agentscope/{id}/                   # 整理任务自己的 AgentScope 会话
        ├── state.json
        └── history.jsonl
```

这里的 `{id}` 是执行整理任务的 Agent 会话 ID。用户在 Codex 或 Claude Code 里的对话由 [Watcher](./harness_watch.md#session) 读取，采集副本放在 `remefs://resource/`。

<a id="remefs"></a>

## 2. SQLite 里的虚拟目录 · `remefs://`

沿用[三个会话的例子](./overall.md#session-project)。下图展开数据库里的完整目录，标有「私有」的文件由 ReMe 内部维护。普通文件工具只能看到调用者获准访问的部分。

<a id="targets"></a>

```text
remefs://
├── resource/                               # 会话原文和附件
│   ├── codex/
│   │   ├── abc.jsonl                       # 对话原文，三条流程共用
│   │   ├── abc.cursor.json                 # 私有，原生日志读到哪里
│   │   └── abc.session.json                # 私有，原文代次、会话活动和解析进度
│   ├── claude_code/
│   │   ├── def.jsonl
│   │   ├── def.cursor.json                 # 私有
│   │   ├── def.session.json                # 私有
│   │   ├── xyz.jsonl
│   │   ├── xyz.cursor.json                 # 私有
│   │   └── xyz.session.json                # 私有
│   └── images/ab12.png                     # 对话中的图片，文件名已缩写
├── auto_memory/                            # 每个会话一份交接记录
│   ├── codex/abc/
│   │   ├── OVERVIEW.md                     # 内容多，正文只放同目录相对链接
│   │   ├── verification.md                 # 管道测试结果
│   │   └── reproduction.md                 # 重定向失败的复现条件
│   ├── claude_code/def/OVERVIEW.md         # 内容少，直接写完整记录
│   └── claude_code/xyz/OVERVIEW.md
├── dream_global/                           # 跨会话的长期偏好和个人信息
│   ├── OVERVIEW.md
│   ├── preferences.md
│   ├── profile.md
│   └── drafts.md                           # 尚未确认的观察
├── project/                                # 每个项目一份记录
│   ├── reme/
│   │   ├── OVERVIEW.md
│   │   ├── progress.md
│   │   └── testing.md
│   └── axon/OVERVIEW.md
├── daily/                                  # 日记
├── digest/                                 # 摘要
├── agents/                                 # 私有，每个流程一个目录
│   ├── auto_memory/
│   │   ├── TASK.md                         # 要做什么
│   │   ├── control.json                    # 是否开启，只有 enabled
│   │   └── inbox.json                      # 待处理和已处理的轮次
│   ├── dream_global/
│   │   ├── TASK.md
│   │   ├── control.json
│   │   └── inbox.json
│   ├── project_context_agent/
│   │   ├── TASK.md
│   │   ├── control.json
│   │   └── inbox.json
│   └── remy/inbox/n_007.json               # 一条个人提醒
└── indexes/                                # 私有，可从工作区重建
    ├── bm25/default/                       # 关键词
    ├── tag/default/                        # 标签
    ├── graph/default/                      # 文档链接
    └── context/default/                    # 会话、全局和项目概览
        ├── head.bin
        └── parts/
```

启动时，Context Agent 按应用语言从 [base.yaml](../../reme/components/context_agent/base.yaml) 读取对应的初始任务，补齐缺失的 `TASK.md`。切换语言并重启后，已有文件保持原样，每批执行说明会使用新语言。

首次切换开关才写 `control.json`，缺省为开启。首次收件后才有 [`inbox.json`](./inbox.md#storage)。

### 以 Auto Memory 整理会话 `abc` 为例

| 想看什么 | 去哪里找 |
| --- | --- |
| 这个 Agent 要做什么 | `remefs://agents/auto_memory/TASK.md` |
| 用户原话 | `remefs://resource/codex/abc.jsonl` |
| [Watcher 读到哪里](./harness_watch.md#cursor) | `remefs://resource/codex/abc.cursor.json`，只在该会话的读取位置变化时更新 |
| [Auto Memory 处理到哪里](./inbox.md#storage) | `remefs://agents/auto_memory/inbox.json`，每个实例单独保存 |
| 接手工作先读哪份文件 | `remefs://auto_memory/codex/abc/OVERVIEW.md` |

会话 `abc` 同时涉及 `reme` 和 `axon`，交接记录仍只有一份。项目归属由会话文件头的 `working_directories` 和[项目 Agent 的 `projects` 配置](./config.md#projects)决定，工作区不另存绑定表。

<a id="plugin-files"></a>

## 3. 启用工作日记插件后

[Auto Daily](./plugin.md#daily) 在同一个工作区中增加以下文件。最后一行需要单独授权截图采集。

| 用途 | SQLite 中的 `remefs://` 下 |
| --- | --- |
| 任务说明 | `agents/auto_daily/TASK.md` |
| 日记 | `daily/20240101.md` |
| 实例状态（私有） | `agents/auto_daily/control.json`、`agents/auto_daily/inbox.json` |
| 截图引用与进度（私有） | `resource/daily_screens/items/`、`connector_state/daily_screens/`、`agents/auto_daily/state.json` |

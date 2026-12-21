# ReMe 文件系统

工作区路径统一用 `remefs://`。把工具返回的路径原样复制到其他工具或补丁头，保留 `%20` 等编码。本地存储将 `remefs://project/a%20b.md` 映射到工作区下的 `project/a b.md`。

## Shell 与 Python 如何共享文件

![两种工具使用同一文件系统](../figure/reme-filesystem-flow-animated.svg)

按 `project/<项目名>/` 组织笔记。[快速开始](./quick_start.md)在 `mailer` 下创建两份笔记。下面用 Shell 读取周一的原文，再用 Python 统计同一文件的行数，预期为 `2`。

```bash
reme shell cmd="cat remefs://project/mailer/mon.md"
reme python code="print(len(reme.cat('remefs://project/mailer/mon.md').text.splitlines()))"
```

## 外部文件工具的目录权限

| 默认目录 | `file_system` | `default` |
| --- | --- | --- |
| `project/` | 读写 | 读写 |
| `resource/` | 读写 | 读写 |
| `auto_memory/`、`global/` | 未开放 | 读写 |

Shell、Python、补丁、元数据、图片和文件传输工具共用上表的目录范围。上传只写，下载、图片查看和 `list_notes` 只读，`update_frontmatter` 用于编辑已有 Markdown 文件的 YAML 文件头。具体操作仍受服务、Job、本次调用及存储权限限制。本机文件传输需要单独授权。[Context Agent](./context_agent.md) 仅能在本批目标目录维护笔记。

两个预设都会索引项目笔记，`default` 还索引会话和全局笔记。`resource/` 不进入笔记索引。上下文索引另读会话活动元数据。修改采集的会话 JSONL 或配套元数据可能使引用失效，并中断采集或待处理批次。核对某次会话引用时，在 Shell 调用中传入该引用的 `expected_generation`，失效时会返回 `source_expired`。直接操作文件时可省略此参数。

## 用一份补丁修改多个文件

以下示例使用[快速开始的原始笔记](./quick_start.md#notes)。它将周一笔记中的待办标为完成，并写入 `retry.md`。请在演示工作区运行。普通文件模式的 `Add File` 会覆盖同名文件。

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Update File: remefs://project/mailer/mon.md
@@
 Mail 42 arrived twice after a timeout.
-TODO trace message 42
+DONE trace message 42
*** Add File: remefs://project/mailer/retry.md
+# Retry
+TODO test retry with the same message ID
*** End Patch
PATCH
```

直接调用工具时，把从 `*** Begin Patch` 到 `*** End Patch` 的内容作为 `patch` 传入。保留行首的空格、`-` 和 `+`。移动文件时在 `*** Update File` 下一行写 `*** Move to: 目标路径`，后面至少写一个修改块。删除文件只写 `*** Delete File: 文件路径`。

[Context Agent](./context_agent.md) 使用补丁时只编辑 Markdown 正文，省略 YAML 文件头。补丁可以更新 `OVERVIEW.md` 的正文，新增或移动详情笔记时目标必须不存在。

补丁按顺序执行。后续修改失败时，之前成功的修改仍会保留。重试前先重读相关文件。

## 列出目录中的笔记 {#list-notes}

整理笔记前，先用 `list_notes` 看看哪些文件已经在记录同一主题，再按返回的 `path` 读取相关正文。它按块读取指定目录下可见的 `.md` 文件，读到文件头结束或确认没有文件头时就停止。清单包含 `OVERVIEW.md`，不进入子目录，也无需等待索引刷新。

以[快速开始](./quick_start.md#notes)的两份笔记为例。假设给 `mon.md` 加上下面的文件头，`tue.md` 保持原样。

```yaml
---
name: Mail delivery
description: Message 42 arrived twice after a timeout.
---
```

```bash
reme list_notes path=remefs://project/mailer
```

清单按路径排序。

```json
{
  "items": [
    {
      "path": "remefs://project/mailer/mon.md",
      "name": "Mail delivery",
      "description": "Message 42 arrived twice after a timeout."
    },
    {"path": "remefs://project/mailer/tue.md", "name": "tue.md", "description": ""}
  ]
}
```

`name` 和 `description` 取自 [YAML 文件头](#frontmatter)中的同名字符串。名称缺失时用文件名，摘要缺失时留空。没有笔记时 `items` 为空数组。结果不含正文和其他字段。

## 自定义 Markdown 文件头 {#frontmatter}

`update_frontmatter` 每次在已有的 `.md` 文件中新增或替换一个顶层字段。文件缺少 YAML 文件头时会自动创建，正文和其他字段保留。`key` 是你取的字段名，`value` 可以是任意 JSON 值。

下面两次调用使用同一个示例字段 `my_key`。第一次写入字符串，第二次用一个对象替换它。请按需要替换字段名和值。

```bash
reme update_frontmatter path=remefs://project/mailer/mon.md key=my_key value=my_value
reme update_frontmatter path=remefs://project/mailer/mon.md key=my_key 'value={"count":2,"done":true}'
```

- `key` 中的点号按字面保存。要改对象里的某一项，先读取原值，再提交完整对象。数组也会整体替换。
- CLI 中，`value=true` 写入布尔值，`'value="true"'` 写入字符串，`value=null` 保留字段并将值设为空。
- 返回结果中的 `changed` 表示是否写入，`version` 是当前文件版本。多人编辑时传入读取时的 `expected_version`，冲突后先重读再提交。
- 自定义字段可直接从文件读取。[标签索引](./indexes/tags.md)只读取配置的标签字段。系统概览的身份和来源字段受保护，概览摘要须为字符串。

## 更换存储

停止原服务，再用一个空工作区验证 SQLite。

```bash
reme start config=file_system workspace_dir=.reme-shell-demo/db \
  components.storage.notes.backend=sqlite components.file_system.default.storage=notes
```

可重复[快速开始](./quick_start.md#notes)的写入步骤。路径不变，已有本地数据不会随配置自动迁移。SSH 和 SFTP 后端还需远端目录、认证和可用的连接环境。例如，在 `components.storage.remote` 下配置 `backend: sftp`、`host: user@example.com` 和 `path: /srv/notes`，再把 `components.file_system.default.storage` 设为 `remote`。

## 避免覆盖并发修改

修改前先获取版本，写回时使用 `expected_version`。发生冲突应重新读取并合并变更。只创建新文件时使用 `create_only=True`。详见 [Python](./python.md)。

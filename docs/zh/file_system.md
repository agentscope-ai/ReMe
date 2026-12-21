# ReMe 文件系统

工作区路径统一用 `remefs://`。把工具返回的路径原样复制到其他工具或补丁头，保留 `%20` 等编码。本地存储将 `remefs://project/a%20b.md` 映射到工作区下的 `project/a b.md`。

## Shell 与 Python 如何共享文件

![两种工具使用同一文件系统](../figure/reme-filesystem-flow-animated.svg)

按 `project/<项目名>/` 组织笔记。[快速开始](./quick_start.md)在 `mailer` 下创建两份笔记。下面用 Shell 读取周一的原文，再用 Python 统计同一文件的行数，预期为 `2`。

```bash
reme shell cmd="cat remefs://project/mailer/mon.md"
reme python code="print(len(reme.cat('remefs://project/mailer/mon.md').text.splitlines()))"
```

## file_system 预设

| 目录 | Shell 与 Python | 用途 |
| --- | --- | --- |
| project | 读写 | 按项目分目录保存笔记，Markdown 默认进入索引 |
| resource | 只读 | 读取授权的来源材料。需要传入文件时使用上传接口 |

Job、服务和本次调用的授权共同限制操作范围。若读写失败，先检查当前预设与目标路径。不要通过其他入口绕过权限。

`default` 预设还会索引 `auto_memory/` 下的会话概览和 `global/` 下的长期偏好。普通 Agent 可以读取这些记录，由 Context Agent 维护。

## 更换存储

停止原服务，再用一个空工作区验证 SQLite。

```bash
reme start config=file_system workspace_dir=.reme-shell-demo/db \
  components.storage.notes.backend=sqlite components.file_system.default.storage=notes
```

可重复[快速开始](./quick_start.md#notes)的写入步骤。路径不变，已有本地数据不会随配置自动迁移。SSH 和 SFTP 后端还需远端目录、认证和可用的连接环境。例如，在 `components.storage.remote` 下配置 `backend: sftp`、`host: user@example.com` 和 `path: /srv/notes`，再把 `components.file_system.default.storage` 设为 `remote`。

## 避免覆盖并发修改

修改前先获取版本，写回时使用 `expected_version`。发生冲突应重新读取并合并变更。只创建新文件时使用 `create_only=True`。详见 [Python](./python.md)。

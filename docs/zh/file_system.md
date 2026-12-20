# 记忆文件系统

`remefs://project/mon.md` 指向服务工作区。默认本地存储把它映射为工作区下的 `project/mon.md`。远端客户端与服务端可以在不同机器上。

## Shell 与 Python 如何共享文件

![两种工具使用同一文件系统](../figure/reme-filesystem-flow-animated.svg)

## file_system 预设

| 目录 | Shell 与 Python | 用途 |
| --- | --- | --- |
| project | 读写 | 项目笔记和交接清单，Markdown 默认进入索引 |
| resource | 只读 | 读取授权的来源材料。需要传入文件时使用上传接口 |

Job、服务和本次调用的授权共同限制操作范围。若读写失败，先检查当前预设与目标路径。不要通过其他入口绕过权限。

`default` 预设还会索引 `auto_memory/` 下的会话交接记录和 `global/` 下的长期偏好。普通 Agent 可以读取这些记录，由 Context Agent 维护。

## 更换存储

停止原服务，再用一个空工作区验证 SQLite。

```bash
reme start config=file_system workspace_dir=.reme-shell-demo/db \
  components.storage.notes.backend=sqlite components.file_system.default.storage=notes
```

可重复[快速开始](./quick_start.md#notes)的写入步骤。路径不变，已有本地数据不会随配置自动迁移。SSH 和 SFTP 后端还需远端目录、认证和可用的连接环境，配置示例见 [file_system.yaml](https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/config/file_system.yaml)。

## 避免覆盖并发修改

修改前先获取版本，写回时使用 `expected_version`。发生冲突应重新读取并合并变更。只创建新文件时使用 `create_only=True`。详见 [Python](./python.md)。

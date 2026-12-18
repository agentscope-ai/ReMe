# 选择配置

| 预设 | 适用场景 | 数据来源 |
| --- | --- | --- |
| [file_system](https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/config/file_system.yaml) | 已有 Agent 通过 CLI 或 MCP 操作文件 | 主动写入或导入的内容 |
| [default](https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/config/default.yaml) | 跨会话交接、项目记忆和提醒 | 继承文件系统，增加会话采集和模型处理 |

`reme start` 默认选择 `default`。只需要文件操作时显式使用 `config=file_system`。

## 安全试用 Context Agent

默认会读取 `~/.codex/sessions` 和 `~/.claude/projects`，选中的内容会发送给配置的模型。先在本机设置 `LLM_API_KEY`、`LLM_BASE_URL` 和 `LLM_MODEL_NAME`，使用兼容 OpenAI 的服务。不要提交密钥。以下命令在仓库根目录启动，先把两个输入目录指向空目录。

```bash
python -m pip install ./rust -e ".[core]"
mkdir -p .reme-shell-demo/input/codex .reme-shell-demo/input/claude
export REME_CODEX_SESSIONS="$PWD/.reme-shell-demo/input/codex"
export REME_CLAUDE_PROJECTS="$PWD/.reme-shell-demo/input/claude"
reme start config=default workspace_dir=.reme-shell-demo/context
```

空目录不会产生记忆。要启用采集，请在启动前选择允许处理的日志目录，启动后在其中产生新会话。详见[会话与长期记忆](./connector.md)。

## 自定义配置

在工作目录创建 `mailer.yaml`。用 `extends: default` 继承内置配置，只写要调整的部分。映射可以局部覆盖，列表会整体替换。启动时可以传入 `workspace_dir=...`，也可以用点号覆盖嵌套设置。下面的例子让服务仅监听本机的 2444 端口。

```yaml
extends: default
service:
  host: 127.0.0.1
  port: 2444
```

停止原服务，在同一终端运行 `reme start config=mailer.yaml workspace_dir=.reme-shell-demo/context`。从第二个终端用 `reme health_check port=2444` 验证。下文命令均假定使用默认端口 2333。

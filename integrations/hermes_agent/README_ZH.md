# Hermes Agent 集成

[English](README.md)

Hermes 通过 HTTP 连接独立运行的 ReMe 服务。模型调用前，插件执行 `search` 召回相关记忆。每个完整回合结束后，后台队列调用 `auto_memory` 写入服务端的 workspace。

```text
Hermes 新回合
  └─ ReMe prefetch → search → 受保护 memory context → 模型调用

完整 user/assistant 回合
  └─ FIFO 写入队列 → auto_memory → workspace daily Markdown
```

与 DSH 适配器不同，这个 provider 不增加模型可见的搜索工具。Hermes 会在相关模型调用前自动执行 `prefetch()`，再把
ReMe 返回的证据加入受保护的 memory context。

## 环境要求

- Python 3.11 或更高版本；
- Hermes Agent 0.21 或更高版本；
- ReMe 配置包含 `health_check`、`search`、`auto_memory` Job；
- `auto_memory` 需要可用的 ReMe 模型配置；仅 BM25 召回不要求 Embedding 模型。

## 启动 ReMe 服务

ReMe 与 Hermes 应使用不同的虚拟环境。插件声明 `pip_dependencies: []`，HTTP 客户端只使用 Python 标准库，
不需要在 Hermes 环境安装 ReMe SDK。

创建并激活 ReMe 专用环境（Windows 使用 `.venv-reme\Scripts\Activate.ps1` 替代激活命令）：

```bash
python -m venv .venv-reme
source .venv-reme/bin/activate
python -m pip install "reme-ai[core]"
```

在这个环境启动服务和 workspace，保持终端运行；在另一个终端使用 Hermes 自己的环境启动 Hermes：

```bash
reme start config=default \
  workspace_dir="/absolute/path/to/reme-hermes-default" \
  service.backend=http \
  service.host=127.0.0.1 \
  service.port=3456
```

## 安装与配置

```bash
hermes plugins install agentscope-ai/ReMe/integrations/hermes_agent
hermes memory setup
```

在已经把 ReMe 收录进插件目录的 Hermes 版本中，也可以使用更短的
`hermes plugins install reme`。

本地同时开发 ReMe 和 Hermes 时，可以复制当前 checkout，也可以把它链接为 project-local plugin。软链接会让 Hermes 始终
运行当前正在编辑的 ReMe 源码：

```bash
mkdir -p "$HERMES_HOME/plugins/reme"
cp -R /path/to/ReMe/integrations/hermes_agent/. "$HERMES_HOME/plugins/reme/"
hermes plugins enable reme
hermes config set memory.provider reme
```

```bash
cd /path/to/hermes-agent
mkdir -p .hermes/plugins
ln -s /path/to/ReMe/integrations/hermes_agent .hermes/plugins/reme
export HERMES_ENABLE_PROJECT_PLUGINS=1
hermes config set memory.provider reme
```

Hermes 仓库会忽略 `.hermes/` 运行状态。不要提交这个链接、profile 配置、对话记录或生成的记忆文件。

启动对话前检查真实发现路径：

```bash
hermes plugins doctor /path/to/ReMe/integrations/hermes_agent --ci
hermes memory status
```

在 Hermes Dashboard 的 **Plugins → Runtime provider plugins → Memory provider → reme** 中设置服务地址、召回条数和超时。配置保存在 `$HERMES_HOME/reme/config.json`。

配置示例：

```json
{
  "endpoint": "http://127.0.0.1:3456"
}
```

设置向导会先调用 `health_check`，成功后才保存配置。ReMe 服务启用实例令牌时，请将 `endpoint` 指向可信代理，由代理向 ReMe 添加 `X-ReMe-API-Token`。

迁移进程内模式时，用原来的 `reme_config` 作为 `config`、原来的 `workspace_dir` 作为工作区启动服务，再运行 `hermes memory setup` 填入服务地址。手动配置时，在 `$HERMES_HOME/reme/config.json` 中将 `mode`、`workspace_dir` 和 `reme_config` 替换为 `endpoint`。若使用过 `$HERMES_HOME/reme.json`，请将要保留的设置移至新文件，并归档旧文件。

## 完整配置

```json
{
  "endpoint": "http://127.0.0.1:2333",
  "request_timeout": 600.0,
  "recall_timeout": 5.0,
  "health_timeout": 2.0,
  "health_retry_seconds": 30.0,
  "shutdown_timeout": 30.0,
  "recall_limit": 5
}
```

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `endpoint` | `http://127.0.0.1:2333` | HTTP(S) 绝对地址；拒绝 URL 凭据、query 和 fragment。 |
| `recall_limit` | `5` | 每次模型调用前请求的最大检索结果数。 |
| `recall_timeout` | `5` | 前台召回最长等待秒数。 |
| `request_timeout` | `600` | `auto_memory` 写入超时（秒）。 |
| `health_timeout` | `2` | 健康检查超时。 |
| `health_retry_seconds` | `30` | backend 不可用后的重试冷却时间。 |
| `shutdown_timeout` | `30` | 退出时等待写队列排空的秒数。 |

所有数值都必须是有限正数。

## Workspace 隔离

ReMe 搜索覆盖整个 workspace。多个 Hermes profile 指向同一个 workspace 时会共享召回结果；除非明确需要共享，否则为
每个 profile 配置不同 workspace。HTTP 模式通常也使用不同端口。

自动记忆需要可用的 LLM 配置；默认 BM25 搜索不需要 Embedding，除非选用的 ReMe 配置启用了依赖 Embedding 的向量检索。

## 生命周期和失败行为

- `prefetch` 只返回 ReMe answer，受保护的 memory context 包装由 Hermes 统一添加；
- 有召回内容时，Hermes UI 会显示 ReMe recall indicator 和可获得的结果数量；
- `sync_turn` 只提交最新完整回合，并用 profile 与 session 共同生成安全 ID；
- cron、flush 和 subagent context 不写入对话记忆；
- backend 健康、召回和写入使用独立 cooldown；错误只记录警告，不中断 Hermes 对话；
- 写队列目前位于内存，进程异常退出时尚未完成的写入可能丢失。

## 真实端到端验证

以下截图使用 Computer Use 从真实英文 Hermes 0.21.1 与 ReMe Studio 0.4.1.11 界面取得。开发期间还曾针对最低支持的
Hermes 0.21.0 与当时的 `main` 分支运行聚焦兼容性检查，使用真实 provider contract 和插件 loader，并针对该 `main`
运行插件 validator。这些检查不属于 ReMe CI。
模型通过 OpenAI-compatible 接口调用。HTTP 验证使用独立的临时 Hermes profile 和 ReMe workspace：第一个会话通过
`auto_memory` 写入合成事实，第二个全新会话通过自动 `prefetch` 召回。图片不包含 API Key、`.env` 内容、浏览器外框或
真实个人记忆。

### 复现验证

先让聚焦单测使用真实 Hermes 源码，再通过 Hermes 自身的 loader 验证插件发现和注册：

```bash
cd /path/to/ReMe
PYTHONPATH=/path/to/hermes-agent \
  pytest tests/unit/test_hermes_agent_integration.py -v

cd /path/to/hermes-agent
hermes plugins doctor /path/to/ReMe/integrations/hermes_agent --ci
hermes memory status
```

真实模型验证时，在 `3456` 启动 ReMe，把 provider endpoint 指向该服务，并使用两个全新的 Hermes 会话：第一个会话要求
记住一条虚构事实，第二个会话要求重新回答。如果现有 ReMe `.env` 使用 `LLM_*` 变量，只在验证进程环境中映射它们：

```bash
set -a
source /path/to/ReMe/.env
set +a
export OPENAI_API_KEY="$LLM_API_KEY"
export OPENAI_BASE_URL="$LLM_BASE_URL"

hermes --provider openai-api -m "$LLM_MODEL_NAME" -z \
  "Remember this synthetic fact for a later session: Project Juniper's weekly review is Thursday at 14:30 UTC."
hermes --provider openai-api -m "$LLM_MODEL_NAME" -z \
  "From long-term memory, when is Project Juniper's weekly review?"

unset OPENAI_API_KEY OPENAI_BASE_URL
```

第二条命令不要使用 `--resume`。随后确认所选 ReMe workspace 的 `daily/` 下出现新的 Markdown；不要把 ReMe 仓库自身的
`.reme/` 用作测试 workspace。不要打印这些变量，也不要把映射后的凭据保存到 Hermes 配置。

### 两个相互独立的 Hermes 会话

![Hermes 会话总览中的写入会话和全新召回会话](figures/hermes-http-sessions.png)

### HTTP 模式召回

![Hermes 新会话从 ReMe 召回 HTTP 模式验证事实](figures/hermes-http-recall.png)

### 文件原生的持久化结果

![英文 ReMe Studio 中生成的 Project Juniper Markdown](figures/hermes-reme-daily-note.png)

## 常见问题

### `hermes memory status` 仍显示 built-in only

```bash
hermes plugins enable reme
hermes config set memory.provider reme
```

配置变更只对新会话生效。

### HTTP 模式显示 backend unavailable

- 确认 `reme start` 仍在运行，端口与 `endpoint` 一致；
- 直接执行 `curl -s http://127.0.0.1:3456/health_check -X POST -H 'Content-Type: application/json' -d '{}'`；
- 容器或跨机器部署时，`127.0.0.1` 指向各自本机；
- 不要把无认证的 ReMe HTTP action 服务直接暴露到公网。

### 对话完成但 workspace 尚未出现新记录

写入由后台 FIFO 队列执行。正常退出会在 `shutdown_timeout` 内排空，但进程崩溃仍可能丢失尚未写入的回合。检查 Hermes
日志、ReMe 模型配置和 workspace 的 `daily/` 目录。

运行 `hermes memory status` 检查插件状态，然后启动新的 Hermes 会话。

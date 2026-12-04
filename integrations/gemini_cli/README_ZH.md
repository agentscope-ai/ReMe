# Gemini CLI 的 ReMe 扩展

[English](./README.md)

扩展在模型开始一轮对话前检索相关记忆，并记录已完成的用户提问和模型回复。长期记忆由 ReMe
保存为 Markdown 文件。扩展同时提供 ReMe 的 MCP 工具。

## 安装

本扩展已在 Gemini CLI 0.55.1 上验证安装。宿主需要支持[扩展 Hook](https://geminicli.com/docs/hooks/)，
并能通过 PATH 找到 Python 3.11+ 的 `python3`。在这个环境中安装 `fastmcp>=4.1.4,<5`，供 stdio 桥接使用。

ReMe 服务可以在独立的 Python 环境或另一台机器运行。按[快速开始](https://reme.agentscope.io/zh/quick_start)
安装 `reme-ai[core]`，并在服务端为 `auto_memory` 配置模型和提供商凭据。然后启动 HTTP 服务：

~~~bash
reme start workspace_dir=/absolute/path/to/workspace service.backend=http
~~~

在另一个终端从当前仓库安装扩展，然后重启 Gemini CLI：

~~~bash
gemini extensions install /absolute/path/to/ReMe/integrations/gemini_cli/reme
~~~

开发时可用 `gemini extensions link` 链接同一路径。用 `gemini extensions list` 确认安装，
并在 Gemini CLI 中通过 `/hooks panel` 查看 Hook。

## 配置和投递

将 [config.example.json](./reme/config.example.json) 复制为 `~/.gemini/reme/config.json`，
即可修改服务地址，或关闭 `auto_recall`、`auto_memory`。设置 `GEMINI_CLI_HOME` 时，
配置放在 `$GEMINI_CLI_HOME/.gemini/reme/`。默认 MCP 地址是 `http://127.0.0.1:2333/mcp`。
自定义 MCP 地址不以 `/mcp` 结尾时，需用 `api_url` 指定 HTTP Job API。修改地址后重启
Gemini CLI 以重连桥接。

`BeforeAgent` 返回长度受限的历史记忆。 `AfterAgent` 先把原始提问和最终回复写入本地重试队列，
随后启动后台投递，默认每五轮提交一次。会话开始时重试积压，会话结束时在有限时间内尽量提交。
请求失败后，内容留在队列中，供同一个 ReMe 服务重试。 `hooks.log` 记录状态和错误类型，
待提交的会话正文保存在 `queue/`。
如果服务已处理请求但客户端没有收到确认，后续会话可能再次提交同一批次。

## 验证记录与召回

在 Gemini CLI 调用 ReMe 的 `health_check` 和 `version`。将 `memory_interval` 设为 `1`，
在测试工作区完成一轮包含可辨认虚构事实的对话。确认 `hooks.log` 出现 `memory_saved`，
并在 `queue/` 下找到对应的 `.done` 回执。新开会话询问该事实，再核对召回结果的 Markdown 来源路径。

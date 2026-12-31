# MCP

## 通过 HTTP 连接

启动[文件服务](./installation.md#start)。在 MCP 客户端选择 Streamable HTTP，填入下面的地址。

```text
http://127.0.0.1:2333/mcp
```

`127.0.0.1` 指客户端所在的机器。在容器内可能要换地址。服务设置口令时，在 `Authorization: Bearer …` 中发送 `REME_TOKEN` 的值。不要把口令写到共享配置文件中。

## 验证工具

刷新工具列表，调用 `shell` 并传入 `{"cmd":"echo hello"}`。完成[记忆练习](./quick_start.md#notes)后，用助手读取笔记。

```json
{"cmd":"cat remefs://project/mailer/tue.md"}
```

[MCP 适配器](../../app/src/services/mcp.py)只列出已启用、对外公开且进入 MCP 工具映射的 Job。默认工具名和 Job 名相同。若启用 `service.mcp.prefix=reme_`，刷新客户端后调用 `reme_shell`，CLI 名称仍是 `shell`。`service.mcp.enabled=false` 会关闭端点。

## 本地文件 {#stdio}

`upload` 和 `download` 需要客户端选择本机路径，ReMe [不会将它们发布为 MCP 工具](../../reme/core/application/host.py)。用 [CLI](./integration.md#file-transfers) 或 [HTTP](./http_api.md#transfer) 传输文件，再让助手读取工作区里的 `remefs://` 路径。

## 对照两个客户端 {#compare}

```bash
reme shell cmd="cat remefs://project/mailer/tue.md"
reme help name=list_context
```

将第一条结果与助手的读取结果对照。再将第二条结果与 MCP 输入结构对照。结果缺失时先查服务地址、已加载插件和文件权限。

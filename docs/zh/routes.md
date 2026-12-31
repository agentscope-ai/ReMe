# HTTP 与 WebSocket 路由

标准客户端用 [`POST /jobs/{name}`](./http_api.md)，只接收进度用 [SSE](./http_api.md#stream)。如果探针要求固定的 GET 地址，或客户端要在同一连接里反复查询，可以在 `Application` 上声明自己的协议。两个入口都调用现有的 `health_check` Job。

## 声明入口 {#register}

在已安装 [`reme-app`](../../app/README_ZH.md) 的环境中，新建空目录，把下面的类保存为 `status_app.py`。示例使用独立的 `StatusApp`，默认端口为 `8080`。

```python
from starlette.responses import JSONResponse

from reme_app import Application
from reme_app.config import Routes


class StatusApp(Application):
    app_name = "status"

    @classmethod
    def register_routes(cls, routes: Routes):
        routes.http("GET", "/api/ready", cls.ready)
        routes.websocket("/api/status", cls.status_socket)

    async def ready(self, request):
        result = await self.call("health_check")
        ready = result.success and result.answer["ready"]
        return JSONResponse({"ready": ready}, status_code=200 if ready else 503)

    async def status_socket(self, socket):
        await socket.accept()
        async for _ in socket.iter_text():
            result = await self.call("health_check")
            await socket.send_json({"ready": result.success and result.answer["ready"]})
```

`register_routes` 是同步类方法，处理器是未绑定的异步实例方法。[配置编译器](../../app/src/config/routes.py)在启动前检查 `/api/` 下的固定路径。每段只允许英文字母、数字、`_` 和 `-`。GET 同时占用 HEAD，WebSocket 按路径单独判重。

## 验证两种协议 {#verify}

在终端一启动应用。

```bash
python -c 'from status_app import StatusApp; StatusApp.cli()' start
```

在终端二运行以下命令。未设置 `STATUS_TOKEN` 时，第一条应返回 `{"ready":true}`。第二条在一条连接里发两次查询，分别验证响应。

```bash
curl -fsS http://127.0.0.1:8080/api/ready
python - <<'PY'
import json
from websockets.sync.client import connect

with connect("ws://127.0.0.1:8080/api/status") as socket:
    for _ in range(2):
        socket.send("check")
        assert json.loads(socket.recv(timeout=5)) == {"ready": True}
PY
```

验证结束后，在终端一按 Ctrl+C。

## 保留请求身份 {#caller}

[路由中间件](../../app/src/services/routes.py)先认证，再把调用者绑定到当前应用，直到响应或连接结束。配置 `STATUS_TOKEN` 后，HTTP 请求和 WebSocket 握手都要发送 `Authorization: Bearer …`。错误令牌会得到 HTTP 401 或握手被拒。Studio 的 Basic 登录仅用于内置网页。

处理器只负责协议和参数转换，用 `self.call` 或 `self.stream` 调用允许的 Job。新增路由不会自动发布 MCP 工具。需要新业务操作时先[定义 Job 与 Step](./plugins/job_step.md)。

长任务要让读取循环能继续接收打断消息。检查浏览器来源，限制并发和消息大小，用有界队列交给单一写循环。断开时用 `contextlib.aclosing` 关闭流，取消并等待连接持有的任务。`cancel_on_disconnect` 决定是否同时停止 Job。参考[双向通信测试应用](../../app/tests/integration/route_app.py)。

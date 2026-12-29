# HTTP and WebSocket routes

Use [`POST /jobs/{name}`](./http_api.md) for a normal client and [SSE](./http_api.md#stream) for one-way progress. Define a protocol on `Application` when a probe requires a fixed GET path or a client needs repeated queries on one connection. Both endpoints below call the existing `health_check` Job.

## Register the endpoints {#register}

With [`reme-app`](../../app/README.md) installed, create an empty directory and save this class as `status_app.py`. This standalone `StatusApp` listens on port `8080` by default.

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

`register_routes` is a synchronous class method. Pass unbound async instance methods as handlers. The [plan compiler](../../app/src/config/routes.py) checks fixed paths under `/api/` before startup. Each segment allows ASCII letters, digits, `_` and `-`. GET also reserves HEAD. WebSocket paths have their own duplicate check.

## Verify both protocols {#verify}

Start the app in terminal 1.

```bash
python -c 'from status_app import StatusApp; StatusApp.cli()' start
```

Run these commands in terminal 2. With `STATUS_TOKEN` unset, expect `{"ready":true}` from the first. The second checks two replies on one connection.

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

Stop terminal 1 with Ctrl+C when finished.

## Preserve the caller {#caller}

[Route middleware](../../app/src/services/routes.py) authenticates the request and binds the caller to this application until the response or socket ends. If you configure `STATUS_TOKEN`, send `Authorization: Bearer …` on both the HTTP request and WebSocket handshake. Invalid credentials cause HTTP 401 or a rejected handshake. Studio Basic login applies only to built-in web pages.

Keep protocol and argument conversion in the handler. Use `self.call` or `self.stream` for allowed Jobs. Adding a route does not publish an MCP tool. For a new business operation, [define a Job and Step](./plugins/job_step.md) first.

For long Jobs, leave the read loop available for interrupts. Check browser origins, limit concurrency and frame size, and use one writer with a bounded queue. On disconnect, close the stream with `contextlib.aclosing`, then cancel and await connection-owned tasks. `cancel_on_disconnect` determines whether execution stops too. See the [duplex test app](../../app/tests/integration/route_app.py).

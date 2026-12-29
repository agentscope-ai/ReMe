# 嵌入 Python 应用

脚本或测试需要独立读写记忆时，在进程里创建 `ReMe`。同一工作区只能有一个运行中的 ReMe 实例。如果目标工作区已经由服务管理，请用 [HTTP API](./http_api.md)。

## 调用一个 Job {#call}

[安装 ReMe](./installation.md#install) 后，把代码保存为 `check_memory.py`，运行 `python check_memory.py`。临时目录在退出时自动清理，不会打开你的日常工作区。

```python
import asyncio
from tempfile import TemporaryDirectory

from reme import ReMe


async def main():
    with TemporaryDirectory() as root:
        async with ReMe(plugins=["file-system"], workspace={"root": root}) as app:
            version = await app.call("version")
            assert version.success, version.metadata
            print(version.answer)

            result = await app.call("list_context", type="project", project_name="mailer")
            if not result.success:
                raise RuntimeError(result.metadata["error"])
            print(result.answer["project"]["items"])


asyncio.run(main())
```

第一行是 ReMe 版本，第二行是 `[]`。查询成功了，空目录里还没有[项目摘要](./context.md)。需要保留数据时，改用应用独占的持久目录，让多个请求共用一个实例。

## 读取流式结果 {#stream}

将下面的函数放在 `main` 前，在 `async with` 内调用 `await check_stream(app)`。

```python
async def check_stream(app):
    async for chunk in app.stream("shell", cmd="echo ready"):
        if chunk.event == "data":
            print(chunk.data)
        elif chunk.event == "done":
            result = chunk.data
            assert result.success, result.metadata
            assert result.answer.strip() == "ready"
```

[JobChunk](../../app/src/schema/job.py) 的 `data` 事件表示进度。短命令可能只有一个 `done`，其 `data` 是完整的 `Response`。未知 Job 会得到 `success=False` 和 `metadata["error"]["code"] == "not_found"`。提前结束迭代时用 `contextlib.aclosing` 关闭流，是否同时停止执行由 [Job 配置](../../app/src/jobs/stream.py)决定。

## 谁负责启动和关闭？ {#lifecycle}

- 进入 `async with` 时启动依赖，退出时按逆序关闭组件并释放[工作区锁](../../reme/core/application/host.py)。启动失败或在启动前调用应用会抛出异常，和 Job 返回的失败结果分开处理。
- 这个例子不监听端口，也不运行定时任务。需要自动采集时，使用[托管服务](./configuration.md#framework-jobs)。
- 进程内调用默认使用受信任的 SDK 身份。对外提供接口时，在[应用路由](./routes.md)内调用固定 Job，保留请求身份。

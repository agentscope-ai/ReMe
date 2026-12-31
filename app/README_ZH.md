# reme-app

[English](README.md)

用 Python 编写应用，通过 CLI、HTTP、MCP 和 Python API 调用同一套业务逻辑。框架提供 Job、Step、Component、调度和后台 Task，可以独立运行，无需安装 Rust 引擎或记忆插件。

```bash
pip install reme-app
```

```python
import asyncio
from reme_app import Application


class Demo(Application):
    app_name = "demo"


async def main():
    async with Demo() as app:
        print((await app.call("version")).answer)


asyncio.run(main())
```

应用名决定环境变量 `DEMO_TOKEN`、`DEMO_URL`、工作目录 `.demo/` 和插件组 `demo.plugins`。在子类上设置应用自己的 `version` 和 `defaults`。需要 AgentScope、Claude Code 和 Codex 时安装 `reme-app[agents]`。

配置中的 `backend`、`refs` 和 `job_tools` 都写短名。两个插件声明同名 Job 会导致应用启动失败。不同类型的组件可以各有一个名为 `default` 的实例。

## 执行和扩展

导入 `Application` 或 `BaseTask` 时不会加载 Job 执行器和服务端依赖。独立 Task 可以读取部署配置，无需加载内置 Job 的 Step。本地 Job 直接调用应用。HTTP 服务只挂载配置中启用的 MCP、Web 静态资源和自定义路由。

`Application` 统一编译和恢复配置。宿主用 `select_preset`、`select_plugins` 选择默认值，用 `configure(merged, assembly)` 处理业务配置，最后通过 `validate_config` 校验。动态添加组件用 `assembly.add_component`。`app.loaded_component(kind, name)` 只查看已装配的对象，`await app.component(kind, name)` 可以启动它。

用配置定义 Job。`BaseStep.execute(ctx)` 可以将 `ctx` 标为 `JobContext[MyRequest]`，方便编辑器提示。运行时校验只读取 `input_model`。通过只读属性 `ctx.caller` 获取当前调用者，通过 `ctx.values` 共享数据，用 `await ctx.emit(data)` 发送进度。并行步骤后需要汇总结果时，显式追加一个汇总 Step。

`await app.call(name)` 返回 `Response`。`app.stream(name)` 逐个产生 `JobChunk`，最后一个 `done` 的 `data` 是同样的 `Response`。未知、禁用或不可见的 Job 只产生一个失败的 `done`，错误码为 `not_found`。应用未启动时抛出 `FlowError`。嵌套调用保留当前身份，只能在同一应用内执行。模型流使用独立的 `AgentChunk`。

`BaseTask.execute(ctx)` 同步运行。Step 通过 `await ctx.tasks.submit(name, args=...)` 提交顶层 Task，守护进程管理其工作进程。父 Task 在本进程用 `ctx.run_task(name, args=...)` 调用子 Task，每次调用有独立 ID 和目录。宿主根据注册类在 `task_inputs(cls, task, config, paths)` 中挑选所需输入。Task 只读 `ctx.inputs`，不获取应用或组件。

## 独立使用组件

`BaseComponent` 的四个参数都按名称传入，分别是 `name`、`backend`、`settings` 和 `refs`。`settings` 可传字典或组件声明的 `settings_model` 实例。

应用托管时，YAML 的 `refs` 填依赖的实例名。独立使用时，传入已启动的实例，由调用方负责关闭。下面的示例验证关闭 Wrapper 后服务仍在运行，全程无需调用模型。

```python
import asyncio
from reme_app.components.agent_wrapper.codex import CodexAgentWrapper
from reme_app.components.codex_app_server.sdk import SdkCodexAppServer


async def main():
    async with SdkCodexAppServer() as server:
        async with CodexAgentWrapper(
            settings={"base_system_prompt": "Answer in one sentence."},
            refs={"app_server": server},
        ) as agent:
            assert agent.app_server is server
        assert server.is_started


asyncio.run(main())
```

在 `_init(self)` 中用校验后的配置初始化属性。父类有初始化逻辑时，先调用 `super()._init()`。等到 `_start(self)` 时再使用依赖、打开资源，在 `_close(self)` 中释放资源。

## 定制 Job 工具

在 Wrapper 上配置 `job_tools`。框架每轮为每个启用的 Job 创建一个 `BoundTool`，默认沿用 Job 的说明、输入格式和执行逻辑。应用可以覆写 `bind_agent_tool`，在 SDK 收到工具前定制它。

```python
from dataclasses import replace

from reme_app import Application
from reme_app.core import BoundTool


class Demo(Application):
    app_name = "demo"

    def bind_agent_tool(self, tool: BoundTool) -> BoundTool:
        if tool.name == "version":
            return replace(tool, description="Show the running application version.")
        return tool
```

需要定制执行逻辑时，返回 `replace(tool, handler=handle)`。异步函数 `handle(call, arguments)` 收到的参数已通过工具授权检查，并包含框架注入的值。先取出应用私有参数，再用 `await call(**arguments)` 执行原始 Job。框架会在此时再次核对授权。即使恢复同一个会话，每轮也会重新绑定工具。

## 本地开发

使用 Python 3.11 或更新版本，在[仓库的 `app/` 目录](https://github.com/agentscope-ai/ReMe/tree/main/app)运行以下命令。

```bash
python -m pip install build --config-settings editable_mode=strict -e ".[agents,test]"
python -P -m pytest tests -q --durations=20
python -m build
```

构建时会将 `src/` 映射为 Python 包 `reme_app`。代码统一使用 `import reme_app`。严格可编辑安装可以让其他项目的 Pyright 找到这个包。新增或删除模块后，重新执行安装命令。

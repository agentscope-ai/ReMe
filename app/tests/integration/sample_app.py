import os
import sys
from typing import Literal

from pydantic import Field
from reme_app import Application, BaseComponent, BaseStep, BaseTask, Request, RuntimeConfig, register

__all__ = ["Counter", "Probe", "ReadSetting", "SubmitCounter", "Twice"]


class SampleConfig(RuntimeConfig):
    check_resources: bool = False


@register("probe")
class Probe(BaseComponent):
    component_type = "probe"
    marker = None

    async def _close(self):
        if self.marker is not None:
            self.marker.write_text("closed")


class Count(Request):
    steps: int = 300
    mode: Literal["count", "exception", "too_large", "invalid", "block"] = "count"


@register("counter")
class Counter(BaseTask):
    env = ("SAMPLE_DATA_TOKEN", "SAMPLE_SERVICE_TOKEN")
    direct = True
    input_model = Count

    def execute(self, ctx):
        import time

        args = ctx.request
        assert "SAMPLE_TOKEN" not in os.environ
        assert "SAMPLE_SERVICE_TOKEN" not in os.environ
        assert ctx.task_dir.name == ctx.task_id
        if ctx.inputs["check_resources"]:
            assert os.environ.get("SAMPLE_DATA_TOKEN") == "data-only"
            assert "SAMPLE_OTHER_TOKEN" not in os.environ
            assert not any(hasattr(ctx, key) for key in ("config", "registry", "app", "graph", "component"))
            (ctx.task_dir / "inputs").write_text("verified")
        if ctx.schedule_name:
            (ctx.task_dir / "timer").write_text(ctx.schedule_name)
        if args.mode == "exception":
            raise ValueError("private sample error")
        if args.mode == "too_large":
            return "x" * (2 * 1024 * 1024)
        if args.mode == "invalid":
            return object()
        if args.mode == "block":
            import subprocess

            # The task ignores cancellation. Its child belongs to the same process group.
            sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(90)"])
            ctx.report(descendant=sleeper.pid)
            time.sleep(90)
            sleeper.wait()
        print("@flow: ordinary log text", flush=True)
        os.write(1, b"native output without a newline")
        for i in range(args.steps):
            ctx.check_cancelled()
            ctx.report(step=i)
            time.sleep(0.1)
        return {"done": True}


class Submission(Request):
    batches: list[dict] = Field(default_factory=lambda: [{"steps": 30}])


@register("submit_counter")
class SubmitCounter(BaseStep):
    requires_daemon = True
    input_model = Submission

    async def execute(self, ctx):
        for args in ctx.request.batches:
            task_id = await ctx.tasks.submit("counter", args=args)
            assert isinstance(task_id, str)


@register("read_setting")
class ReadSetting(BaseStep):
    async def execute(self, ctx):
        return os.environ.get("SAMPLE_SETTING", "missing")


class Sample(Application):
    app_name = "sample"
    launch_env = ("SAMPLE_SETTING",)
    version = "1.0"
    config_model = SampleConfig
    backends = (sys.modules[__name__],)

    @classmethod
    def task_inputs(cls, task, config, paths):
        return {"check_resources": config.check_resources}


@register("twice")
class Twice(BaseTask):
    direct = True
    input_model = Count

    def execute(self, ctx):
        return [ctx.run_task("counter", args=ctx.request.model_dump()) for _ in range(2)]

import asyncio
import logging
import sys

import pytest

from reme.app import Application, BaseComponent, BaseStep, FlowError, Ref, Request, Settings, register

__all__ = ["Echo", "Node"]


class NodeSettings(Settings):
    fail: bool = False


class NodeBase(BaseComponent):
    component_type = "node"


@register("node")
class Node(NodeBase):
    component_type = "node"

    settings_model = NodeSettings
    parent = Ref(NodeBase, optional=True)

    async def _start(self):
        assert isinstance(self.app, Sample)
        self.app.trace.append("+" + self.name)
        if self.settings.fail:
            raise RuntimeError("failed")

    async def _close(self):
        assert isinstance(self.app, Sample)
        self.app.trace.append("-" + self.name)


class Message(Request):
    count: int = 1


@register("echo")
class Echo(BaseStep):
    input_model = Message
    node = Ref(Node)

    async def execute(self, ctx):
        assert self.node.is_started
        assert not hasattr(self, "invoked")
        self.invoked = True
        if ctx.queue:
            for i in range(ctx.request.count):
                await ctx.emit(i)
        return self.node.name


class Sample(Application):
    app_name = "demo"
    version = "1"
    backends = (sys.modules[__name__],)

    def __init__(self, *, nodes=None, **kw):
        self.trace = []
        super().__init__(
            components={
                "node": nodes or {"child": {"backend": "node", "refs": {"parent": "root"}}, "root": {"backend": "node"}}
            },
            jobs={
                "say": {"steps": [{"backend": "echo", "refs": {"node": "child"}}]},
                "stream": {"steps": [{"backend": "echo", "refs": {"node": "child"}}]},
            },
            **kw,
        )


async def test_start_close_and_bounded_history():
    host = logging.getLogger("host")
    before = list(host.handlers)
    async with Sample(logger=host, job_history_limit=2) as app:
        assert app.logger is host
        assert app.trace == ["+root", "+child"]
        for _ in range(4):
            assert (await app.call("say")).answer == "child"
        assert len(app.job_manager.history.finished["say"]) == 2
        assert (await app.call("say", other=1)).metadata["error"]["code"] == "invalid_request"
    assert app.trace[-2:] == ["-child", "-root"]
    assert host.handlers == before


async def test_failed_start_rolls_back_and_cycles_are_rejected():
    app = Sample(
        nodes={
            "child": {"backend": "node", "refs": {"parent": "root"}, "settings": {"fail": True}},
            "root": {"backend": "node"},
        }
    )
    with pytest.raises(RuntimeError):
        await app.start()
    assert app.trace == ["+root", "+child", "-child", "-root"]
    with pytest.raises(ValueError, match="cycle"):
        Sample(nodes={"child": {"backend": "node", "refs": {"parent": "child"}}})


async def test_start_rejects_a_borrowed_node_closed_by_its_owner():
    async with Sample() as host:
        root = host.graph.items["node", "root"]
        app = Sample(borrowed={"node": {"root": root}})
        await root.close()
        with pytest.raises(FlowError, match=r"borrowed node\.root"):
            await app.start()
        assert not root.is_started


async def test_lazy_lookup_borrows_running_nodes_without_owning_them():
    async with Sample() as host:
        node = host.graph.items["node", "root"]
        borrowed = {"node": {"root": node, "extra": host.graph.items["node", "child"]}}
        async with Sample(lazy_components=True, borrowed=borrowed) as app:
            assert app.graph.names("node") == ("child", "root", "extra")
            assert await app.graph.get("node", "root") is node
            assert not app.trace
            child = await app.graph.get("node", "child")
            assert child.parent is node
            assert await app.graph.get("node", "child") is child
            assert app.trace == ["+child"]
        assert node.is_started
        assert app.trace == ["+child", "-child"]
        await node.close()
        async with app:
            with pytest.raises(FlowError, match=r"borrowed node\.root"):
                await app.graph.get("node", "child")


async def test_concurrent_lazy_start_can_call_a_job_with_another_dependency(monkeypatch):
    original = Node._start

    async def start(node):
        if node.name == "other":
            response = await node.app.call("say")
            assert response.answer == "child"
        await asyncio.sleep(0)
        await original(node)

    monkeypatch.setattr(Node, "_start", start)
    nodes = {
        "other": {"backend": "node"},
        "child": {"backend": "node", "refs": {"parent": "root"}},
        "root": {"backend": "node"},
    }
    async with Sample(lazy_components=True, nodes=nodes) as app:
        async with asyncio.timeout(2):
            await asyncio.gather(app.graph.get("node", "other"), app.graph.get("node", "other"))
        assert app.trace == ["+root", "+child", "+other"]
    assert app.trace[-3:] == ["-other", "-child", "-root"]


async def test_stream_backpressure_and_disconnect():
    async with Sample() as app:
        items = [item async for item in app.stream("stream", count=40)]
        assert [x.data for x in items[:-1]] == list(range(40))
        assert items[-1].event == "done"
        stream = app.stream("stream", count=999)
        await anext(stream)
        await asyncio.wait_for(stream.aclose(), timeout=1)
        assert not app.job_manager.handles
        assert app.job_manager.history.stats("stream")["cancelled"] == 1


@pytest.mark.parametrize("backend", ["app.node", "${CHOSEN_BACKEND:-node}"])
def test_redeclaring_the_same_backend_preserves_the_binding(tmp_path, monkeypatch, backend):
    monkeypatch.delenv("CHOSEN_BACKEND", raising=False)
    path = tmp_path / "application.yaml"
    path.write_text(
        "components:\n  node:\n    root:\n      backend: node\n    child:\n      backend: node\n"
        "      refs: {parent: root}\n      settings: {fail: true}\n"
    )
    plan = Sample.plan({"config": str(path), "components": {"node": {"child": {"backend": backend}}}})
    binding = plan.config.components["node"]["child"]
    assert binding.backend == "app.node"
    assert binding.refs == {"parent": "root"}
    assert binding.settings == {"fail": True}

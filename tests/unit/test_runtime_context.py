"""Tests for RuntimeContext."""

# pylint: disable=protected-access,missing-function-docstring

import asyncio

import pytest

from reme.core.context import RuntimeContext
from reme.enumeration import ChunkEnum

# -- dict-like access ---------------------------------------------------------


def test_dict_like_access():
    ctx = RuntimeContext(foo="bar")
    assert ctx["foo"] == "bar"
    assert "foo" in ctx
    assert "missing" not in ctx
    ctx["baz"] = 42
    assert ctx["baz"] == 42
    assert ctx.get("foo") == "bar"
    assert ctx.get("missing", "fallback") == "fallback"
    assert ctx.get("missing") is None
    assert ctx.update({"b": 2, "c": 3}) is ctx
    assert ctx["b"] == 2 and ctx["c"] == 3
    del ctx["foo"]
    assert "foo" not in ctx


def test_getitem_missing_raises():
    ctx = RuntimeContext()
    with pytest.raises(KeyError):
        _ = ctx["nope"]


# -- from_context -------------------------------------------------------------


def test_from_context_creates_and_reuses_context():
    original = RuntimeContext.from_context(None, x=10)
    assert original["x"] == 10
    reused = RuntimeContext.from_context(original, b=2)
    assert reused is original
    assert reused["x"] == 10 and reused["b"] == 2


# -- apply_mapping ------------------------------------------------------------


def test_apply_mapping_copies_values_and_ignores_missing_sources():
    ctx = RuntimeContext(src="hello")
    assert ctx.apply_mapping({"src": "dst"}) is ctx
    assert ctx["dst"] == "hello" and ctx["src"] == "hello"
    ctx.apply_mapping({"missing_key": "target"})
    assert "target" not in ctx
    assert ctx.apply_mapping({}) is ctx
    assert ctx["dst"] == "hello" and ctx["src"] == "hello"


# -- streaming ----------------------------------------------------------------


def test_stream_property():
    ctx_no_queue = RuntimeContext()
    assert ctx_no_queue.stream is False

    ctx_with_queue = RuntimeContext(stream_queue=asyncio.Queue())
    assert ctx_with_queue.stream is True


def test_enqueue_raises_without_queue():
    async def run():
        ctx = RuntimeContext()
        with pytest.raises(RuntimeError, match="Stream queue not initialized"):
            await ctx._enqueue(None)

    asyncio.run(run())


def test_add_stream_string():
    async def run():
        q = asyncio.Queue()
        ctx = RuntimeContext(stream_queue=q)
        result = await ctx.add_stream_string("hello", ChunkEnum.CONTENT)
        assert result is ctx

        chunk = q.get_nowait()
        assert chunk.chunk == "hello"
        assert chunk.chunk_type == ChunkEnum.CONTENT
        assert chunk.done is False

    asyncio.run(run())


def test_add_stream_done():
    async def run():
        q = asyncio.Queue()
        ctx = RuntimeContext(stream_queue=q)
        result = await ctx.add_stream_done()
        assert result is ctx

        chunk = q.get_nowait()
        assert chunk.chunk_type == ChunkEnum.DONE
        assert chunk.done is True

    asyncio.run(run())


# -- response -----------------------------------------------------------------


def test_response_defaults_and_explicit_response():
    from reme.schema import Response

    ctx = RuntimeContext()
    assert ctx.response.success is True
    assert ctx.response.answer == ""
    response = Response(answer="ok", success=False)
    custom = RuntimeContext(response=response)
    assert custom.response is response
    assert custom.response.success is False

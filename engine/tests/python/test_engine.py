"""Check the installed distribution and the streaming engine API."""

import ast
import asyncio
import hashlib
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata, resources
from threading import Event

import pytest
import reme_engine as engine
from reme_engine import RemeEngine, RemeEngineError


def test_engine_distribution_includes_typing():
    reme_distribution = metadata.distribution("reme-engine")
    assert metadata.packages_distributions()["reme_engine"] == [reme_distribution.metadata["Name"]]
    assert reme_distribution.version == engine.__version__
    for reme_name in ["__init__.pyi", "py.typed"]:
        assert resources.files("reme_engine").joinpath(reme_name).is_file()


def test_installed_stub_matches_public_exports():
    stub = resources.files("reme_engine").joinpath("__init__.pyi").read_text(encoding="utf-8")
    names = set()
    for item in ast.parse(stub).body:
        if isinstance(item, (ast.ClassDef, ast.FunctionDef)):
            names.add(item.name)
        elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            names.add(item.target.id)
    public = {name for name in names if not name.startswith("_") or name == "__version__"}
    assert public == set(engine.__all__)
    assert all(hasattr(engine, name) for name in public)


def compute(reme_engine, operation, configuration, input_bytes=b"", chunk=37, operation_limits=None):
    reme_output = bytearray()
    reme_events = []
    with reme_engine.open(operation, configuration, operation_limits) as reme_stream:

        def collect(reme_batch):
            while True:
                reme_output.extend(reme_batch.output)
                reme_events.extend(reme_batch.events)
                if not reme_batch.busy:
                    return reme_batch
                reme_batch = reme_stream.drain()

        reme_batch = collect(reme_stream.drain())
        reme_offset = 0
        while reme_offset < len(input_bytes) and not reme_batch.done:
            reme_batch = reme_stream.feed(input_bytes[reme_offset : reme_offset + chunk])
            assert reme_batch.consumed > 0 or reme_batch.busy or reme_batch.done
            reme_offset += reme_batch.consumed
            reme_batch = collect(reme_batch)
        reme_batch = collect(reme_stream.finish())
        assert reme_batch.done and reme_batch.stop_scope == "operation"
        return bytes(reme_output), tuple(reme_events), reme_batch.status


def test_handshake_semantic_names_and_read_only_results():
    reme_info = engine.engine_info()
    assert reme_info.package_version == engine.__version__
    assert isinstance(reme_info.supported_operations, tuple)
    assert len(set(reme_info.supported_operations)) == 21
    assert reme_info.supported_features == (
        "file_computation",
        "resolved_limits",
        "full_text_index",
        "file_watching",
        "search_only_matching",
        "jq_slurp",
    )
    with pytest.raises(AttributeError):
        reme_info.package_version = "changed"
    with engine.RemeEngine() as reme_engine:
        with reme_engine.open(operation="wc", configuration={}) as reme_stream:
            assert reme_stream.operation == "wc"
            reme_stream.feed(input_bytes=b"hello\nworld")
            reme_batch = reme_stream.finish()
            assert isinstance(reme_batch, engine.RemeBatch)
            assert isinstance(reme_batch.events[0], engine.RemeCountsEvent)
            assert (reme_batch.events[0].lines, reme_batch.events[0].words, reme_batch.events[0].bytes) == (1, 2, 11)
            assert reme_batch.output is reme_batch.output
            with pytest.raises(AttributeError):
                reme_batch.consumed = 9
            with pytest.raises(AttributeError):
                reme_batch.events[0].words = 99
        assert reme_engine.active_streams == reme_engine.allocated_bytes == 0


def test_resolve_limits():
    engine, ops = RemeEngine.resolve_limits({"input_chunk_bytes": 5}, {"max_record_bytes": 12})
    assert engine["input_chunk_bytes"] == 5
    assert ops["max_record_bytes"] == 12
    with RemeEngine(engine) as native:
        native.validate("head", {}, ops)
    _, capped = RemeEngine.resolve_limits({}, {"max_state_bytes": 1 << 28})
    assert capped["max_state_bytes"] == engine["max_state_bytes"]
    for override in ({"max_sort_bytes": 0}, {"unknown": 1}):
        with pytest.raises(RemeEngineError):
            RemeEngine.resolve_limits({}, override)


@pytest.mark.parametrize("count_only", [False, True])
def test_search_only_matching_counts_utf8_byte_positions(count_only):
    config = {"pattern": "a*", "only_matching": True, "count_only": count_only}
    with engine.RemeEngine() as instance:
        _, events, status = compute(instance, "search", config, "中文\n🍀".encode(), chunk=1)
    assert status == 0
    *matches, summary = events
    assert isinstance(summary, engine.RemeSearchFileEvent)
    assert (summary.selected_lines, summary.matched_parts) == (2, 11)
    expected = [] if count_only else [(1, "")] * 7 + [(2, "")] * 4
    assert [(event.line_number, event.text) for event in matches] == expected


def test_inverted_search_resumes_each_context_match_across_batches():
    config = {"pattern": "x", "only_matching": True, "invert": True, "context_before": 1, "context_after": 1}
    with engine.RemeEngine({"work_per_step": 2, "output_chunk_bytes": 64}) as instance:
        _, events, status = compute(instance, "search", config, b"xxxx\nhello\nxxx")
    assert status == 0
    *lines, summary = events
    assert [(event.line_number, event.text) for event in lines] == [(1, "x")] * 4 + [(2, "hello")] + [(3, "x")] * 3
    assert (summary.selected_lines, summary.matched_parts) == (1, 1)


def test_batch_validates_all_windows_before_consuming_and_empty_is_not_eof():
    with engine.RemeEngine({"input_chunk_bytes": 16}) as instance, instance.open("paste") as stream:
        for chunks in [(b"x",), (b"x", b"y" * 17)]:
            with pytest.raises(engine.RemeEngineError):
                stream.feed_inputs(chunks)
            assert stream.wants() == 0
        consumed, batch = stream.feed_inputs((b"", b"unused"))
        assert consumed == [0, 0] and not batch.busy and stream.wants() == 0
        consumed, batch = stream.feed_inputs((b"a\nb\n", b"c\nd\n"))
        assert consumed == [4, 4] and batch.output == b"a\tc\nb\td\n"


@pytest.mark.parametrize(
    "operation,configuration,limits,code",
    [
        ("unknown", {}, {}, "UNSUPPORTED_KIND"),
        ("wc", {"unexpected": True}, {}, "INVALID_CONFIG"),
        ("head", {}, {"max_output_bytes": True}, "INVALID_CONFIG"),
        ("head", {}, {"max_vm_stack": 9999}, "INVALID_CONFIG"),
        ("format", {"format": "%999999d"}, {}, "LIMIT_EXCEEDED"),
    ],
)
def test_typed_errors_and_failed_open_release_slots(operation, configuration, limits, code):
    with engine.RemeEngine() as reme_engine:
        with pytest.raises(engine.RemeEngineError) as reme_error:
            reme_engine.open(operation, configuration, limits)
        assert reme_error.value.code == code
        assert isinstance(reme_error.value.message, str)
        assert isinstance(reme_error.value.details, dict)
        assert reme_engine.allocated_bytes == reme_engine.active_streams == 0


def test_conversion_rejects_custom_values_cycles_and_nonfinite_numbers():
    class Unsupported:
        def __str__(self):
            raise AssertionError("must not invoke custom conversion")

    with engine.RemeEngine() as reme_engine:
        for reme_value in [Unsupported(), float("nan"), float("inf"), 1 << 100, "\ud800"]:
            with pytest.raises(engine.RemeEngineError):
                reme_engine.open("format", {"format": "%s", "arguments": [reme_value]})
        reme_cyclic = []
        reme_cyclic.append(reme_cyclic)
        with pytest.raises(engine.RemeEngineError):
            reme_engine.open("format", {"format": "%s", "arguments": reme_cyclic})
        with pytest.raises(TypeError):
            with reme_engine.open("digest", {}) as reme_stream:
                reme_stream.feed(bytearray(b"mutable"))
        assert reme_engine.allocated_bytes == 0


def test_byte_configuration_and_context_manager_cleanup_on_exception():
    with engine.RemeEngine() as reme_engine:
        assert compute(reme_engine, "tr", {"set1": b"a-z", "set2": b"A-Z"}, b"reme\n")[0] == b"REME\n"
        with pytest.raises(ValueError):
            with reme_engine.open("sort", {}) as reme_stream:
                reme_stream.feed(b"data\n")
                raise ValueError("host cancelled request")
        assert reme_engine.allocated_bytes == reme_engine.active_streams == 0


def test_independent_streams_share_engine_safely_across_threads():
    with engine.RemeEngine() as reme_engine:

        def calculate(reme_index):
            reme_input = f"ReMe:{reme_index}".encode() * 1000
            return (
                compute(reme_engine, "digest", {"algorithm": "sha256"}, reme_input)[0],
                hashlib.sha256(reme_input).hexdigest().encode(),
            )

        with ThreadPoolExecutor(max_workers=4) as reme_workers:
            for reme_output, reme_expected in reme_workers.map(calculate, range(16)):
                assert reme_output == reme_expected
        assert reme_engine.allocated_bytes == reme_engine.active_streams == 0


def test_real_extension_can_run_in_worker_while_event_loop_progresses():
    async def scenario():
        reme_started = Event()
        with engine.RemeEngine(engine_limits={"work_per_step": 2000000}) as reme_engine:

            def calculate():
                with reme_engine.open(
                    "awk", {"program": "BEGIN {for(i=0;i<50000;i++) sum+=i}"}, {"max_vm_steps": 2000000}
                ) as reme_stream:
                    reme_started.set()
                    reme_batch = reme_stream.drain()
                    while reme_batch.busy:
                        reme_batch = reme_stream.drain()
                    reme_stream.finish()

            reme_task = asyncio.create_task(asyncio.to_thread(calculate))
            reme_ticks = 0
            while not reme_task.done():
                await asyncio.sleep(0.001)
                if reme_started.is_set() and not reme_task.done():
                    reme_ticks += 1
            await reme_task
            assert reme_ticks > 0
            assert reme_engine.allocated_bytes == 0

    asyncio.run(scenario())

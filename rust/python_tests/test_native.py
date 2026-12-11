"""Exercise the installed extension, never a mock or a source-text substitute."""

import asyncio
import base64
import hashlib
from importlib import metadata, resources
import json
import random
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
import reme_engine as reme_native


def test_engine_distribution_includes_typing():
    reme_distribution = metadata.distribution("reme-engine")
    assert metadata.packages_distributions()["reme_engine"] == [reme_distribution.metadata["Name"]]
    assert reme_distribution.version == reme_native.__version__
    for reme_name in ["__init__.pyi", "py.typed"]:
        assert resources.files("reme_engine").joinpath(reme_name).is_file()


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
    reme_info = reme_native.engine_info()
    assert reme_info.protocol_version == 1
    assert reme_info.package_version == reme_native.__version__
    assert isinstance(reme_info.supported_operations, tuple)
    assert len(set(reme_info.supported_operations)) == 21
    assert reme_info.supported_features == ("file_computation", "full_text_index")
    with pytest.raises(AttributeError):
        reme_info.protocol_version = 2
    with reme_native.RemeEngine() as reme_engine:
        with reme_engine.open(operation="wc", configuration={}) as reme_stream:
            assert reme_stream.operation == "wc"
            reme_stream.feed(input_bytes=b"hello\nworld")
            reme_batch = reme_stream.finish()
            assert isinstance(reme_batch, reme_native.RemeBatch)
            assert isinstance(reme_batch.events[0], reme_native.RemeCountsEvent)
            assert (reme_batch.events[0].lines, reme_batch.events[0].words, reme_batch.events[0].bytes) == (1, 2, 11)
            assert reme_batch.output is reme_batch.output
            with pytest.raises(AttributeError):
                reme_batch.consumed = 9
            with pytest.raises(AttributeError):
                reme_batch.events[0].words = 99
        assert reme_engine.active_streams == reme_engine.allocated_bytes == 0


@pytest.mark.parametrize("seed", range(6))
def test_arbitrary_binary_chunks_match_standard_algorithms(seed):
    reme_random = random.Random(seed)
    reme_input = reme_random.randbytes(1001 + seed * 97)
    with reme_native.RemeEngine(engine_limits={"work_per_step": 31, "output_chunk_bytes": 41}) as reme_engine:
        for reme_chunk in [1, 17, 65536]:
            for reme_algorithm in ["md5", "sha256"]:
                reme_output, _, reme_status = compute(
                    reme_engine, "digest", {"algorithm": reme_algorithm}, reme_input, reme_chunk
                )
                assert reme_output == hashlib.new(reme_algorithm, reme_input).hexdigest().encode()
                assert reme_status == 0
            reme_encoded, _, _ = compute(reme_engine, "base64", {"wrap_columns": 0}, reme_input, reme_chunk)
            assert reme_encoded == base64.b64encode(reme_input)
            reme_decoded, _, _ = compute(reme_engine, "base64", {"decode": True}, reme_encoded, reme_chunk)
            assert reme_decoded == reme_input
            reme_tail, _, _ = compute(reme_engine, "tail", {"count": 113, "unit": "bytes"}, reme_input, reme_chunk)
            assert reme_tail == reme_input[-113:]
        assert reme_engine.allocated_bytes == reme_engine.active_streams == 0


def test_structured_file_events_and_labels_are_data():
    with reme_native.RemeEngine() as reme_engine:
        with reme_engine.open("search", {"pattern": "ReMe", "fixed": True}) as reme_stream:
            reme_stream.begin_file(logical_path="../../label-only")
            reme_batch = reme_stream.feed("Hi ReMe\n".encode())
            reme_event = reme_batch.events[0]
            assert isinstance(reme_event, reme_native.RemeMatchEvent)
            assert (reme_event.path, reme_event.line_number, reme_event.text) == ("../../label-only", 1, "Hi ReMe")
            reme_stream.end_file()
            reme_stream.finish()
            # Native results remain valid after stream close.
        assert reme_event.text == "Hi ReMe"
        assert reme_engine.allocated_bytes == 0


@pytest.mark.parametrize(
    "operation,configuration,input_bytes,expected",
    [
        ("sed", {"scripts": ["s/ReMe/native/g"]}, b"ReMe ReMe\n", b"native native\n"),
        ("awk", {"program": '{sum += $2} END {printf "%04d\\n", sum}'}, b"a 2\nb 3", b"0005\n"),
        ("awk", {"program": r'BEGIN {printf "C:\\temp\\file:%d", 7}'}, b"", b"C:\\temp\\file:7"),
        (
            "jq",
            {"program": "[.[] | select(.ok) | .name]", "compact": True},
            b'[{"ok":true,"name":"ReMe"},{"ok":false,"name":"skip"}]',
            b'["ReMe"]\n',
        ),
        ("format", {"format": "%03d:%s\\n", "arguments": [7, "ReMe"]}, b"", b"007:ReMe\n"),
        (
            "sequence",
            {"start": "9007199254740992", "end": "9007199254740994"},
            b"",
            b"9007199254740992\n9007199254740993\n9007199254740994\n",
        ),
    ],
)
def test_programs_and_generators(operation, configuration, input_bytes, expected):
    with reme_native.RemeEngine() as reme_engine:
        assert compute(reme_engine, operation, configuration, input_bytes, chunk=1)[0] == expected


@pytest.mark.parametrize(
    "operation,configuration,sources,expected,status",
    [
        ("paste", {"input_count": 2}, [b"a\nb\n", b"1\n"], b"a\t1\nb\t\n", 0),
        (
            "diff",
            {},
            [b"a\rb\r", b"a\rc\r"],
            b"--- left\n+++ right\n@@ -1 +1 @@\n-a\rb\r\n\\ No newline at end of file\n"
            b"+a\rc\r\n\\ No newline at end of file\n",
            1,
        ),
    ],
)
def test_multi_input_demand_and_strict_protocol(operation, configuration, sources, expected, status):
    with reme_native.RemeEngine(engine_limits={"output_chunk_bytes": 2}) as reme_engine:
        with reme_engine.open(operation, configuration) as reme_stream:
            reme_offsets = [0, 0]
            reme_output = bytearray()

            def collect(batch):
                while True:
                    reme_output.extend(batch.output)
                    assert batch.done == (batch.stop_scope is not None)
                    if not batch.busy:
                        return batch
                    batch = reme_stream.drain()

            while (reme_index := reme_stream.wants()) is not None:
                reme_source = sources[reme_index]
                reme_offset = reme_offsets[reme_index]
                if reme_offset < len(reme_source):
                    reme_batch = reme_stream.feed_input(reme_index, reme_source[reme_offset:])
                    reme_offsets[reme_index] += reme_batch.consumed
                else:
                    reme_batch = reme_stream.end_input(reme_index)
                collect(reme_batch)
            assert collect(reme_stream.finish()).status == status
            assert reme_output == expected
        assert reme_engine.allocated_bytes == 0


@pytest.mark.parametrize(
    "operation,config,sources,expected",
    [
        ("paste", {"input_count": 3}, [b"a\nb\nc", b"1\n2", b""], b"a\t1\t\nb\t2\t\nc\t\t\n"),
        ("paste", {"serial": True}, [b"a\nb", b""], b"a\tb\n\n"),
        ("comm", {}, [b"a\nb\nd", b"b\nc\nd\n"], b"a\n\t\tb\n\tc\n\t\td\n"),
    ],
)
def test_batched_inputs_preserve_offsets_backpressure_and_eof(operation, config, sources, expected):
    limits = {"work_per_step": 3, "output_chunk_bytes": 2, "input_chunk_bytes": 4}
    with reme_native.RemeEngine(limits) as engine, engine.open(operation, config) as stream:
        offsets = [0] * len(sources)
        output = bytearray()
        while (i := stream.wants()) is not None:
            if offsets[i] == len(sources[i]):
                batch = stream.end_input(i)
            else:
                windows = tuple(data[pos : pos + 4] for data, pos in zip(sources, offsets))
                consumed, batch = stream.feed_inputs(windows)
                assert 0 < sum(consumed) == batch.consumed <= 3
                assert all(n <= len(buf) for n, buf in zip(consumed, windows, strict=True))
                offsets = [pos + n for pos, n in zip(offsets, consumed, strict=True)]
            output.extend(batch.output)
            while batch.busy:
                assert stream.wants() is None
                batch = stream.drain()
                output.extend(batch.output)
        assert stream.finish().status == 0
        assert offsets == list(map(len, sources))
        assert output == expected


def test_batch_validates_all_windows_before_consuming_and_empty_is_not_eof():
    with reme_native.RemeEngine({"input_chunk_bytes": 16}) as engine, engine.open("paste") as stream:
        for chunks in [(b"x",), (b"x", b"y" * 17)]:
            with pytest.raises(reme_native.RemeEngineError):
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
        ("search", {"pattern": "["}, {}, "INVALID_CONFIG"),
        ("awk", {"program": 'BEGIN {system("bad")}'}, {}, "INVALID_CONFIG"),
        ("jq", {"program": "$ENV"}, {}, "INVALID_CONFIG"),
        ("sed", {"scripts": ["w bad"]}, {}, "INVALID_CONFIG"),
        ("sed", {"extended": True}, {}, "INVALID_CONFIG"),
        ("head", {}, {"max_output_bytes": True}, "INVALID_CONFIG"),
        ("head", {}, {"max_vm_stack": 9999}, "INVALID_CONFIG"),
        ("format", {"format": "%999999d"}, {}, "LIMIT_EXCEEDED"),
    ],
)
def test_typed_errors_and_failed_open_release_slots(operation, configuration, limits, code):
    with reme_native.RemeEngine() as reme_engine:
        with pytest.raises(reme_native.RemeEngineError) as reme_error:
            reme_engine.open(operation, configuration, limits)
        assert reme_error.value.code == code
        assert isinstance(reme_error.value.message, str)
        assert isinstance(reme_error.value.details, dict)
        assert reme_engine.allocated_bytes == reme_engine.active_streams == 0


def test_conversion_rejects_custom_values_cycles_and_nonfinite_numbers():
    class Unsupported:
        def __str__(self):
            raise AssertionError("must not invoke custom conversion")

    with reme_native.RemeEngine() as reme_engine:
        for reme_value in [Unsupported(), float("nan"), float("inf"), 1 << 100, "\ud800"]:
            with pytest.raises(reme_native.RemeEngineError):
                reme_engine.open("format", {"format": "%s", "arguments": [reme_value]})
        reme_cyclic = []
        reme_cyclic.append(reme_cyclic)
        with pytest.raises(reme_native.RemeEngineError):
            reme_engine.open("format", {"format": "%s", "arguments": reme_cyclic})
        with pytest.raises(TypeError):
            with reme_engine.open("digest", {}) as reme_stream:
                reme_stream.feed(bytearray(b"mutable"))
        assert reme_engine.allocated_bytes == 0


def test_byte_configuration_and_context_manager_cleanup_on_exception():
    with reme_native.RemeEngine() as reme_engine:
        assert compute(reme_engine, "tr", {"set1": b"a-z", "set2": b"A-Z"}, b"reme\n")[0] == b"REME\n"
        with pytest.raises(ValueError):
            with reme_engine.open("sort", {}) as reme_stream:
                reme_stream.feed(b"data\n")
                raise ValueError("host cancelled request")
        assert reme_engine.allocated_bytes == reme_engine.active_streams == 0


def test_independent_streams_share_engine_safely_across_threads():
    with reme_native.RemeEngine() as reme_engine:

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
        with reme_native.RemeEngine(engine_limits={"work_per_step": 2000000}) as reme_engine:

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


def test_intermediate_json_values_have_size_and_depth_limits():
    with reme_native.RemeEngine() as reme_engine:
        for reme_program, reme_limits in [
            ("[.,.,.,.,.,.,.,.]", {"max_json_value_bytes": 10}),
            ("[[[[.]]]]", {"max_value_depth": 3}),
        ]:
            with pytest.raises(reme_native.RemeEngineError) as reme_error:
                compute(reme_engine, "jq", {"program": reme_program}, b"1", operation_limits=reme_limits)
            assert reme_error.value.code == "LIMIT_EXCEEDED"
        assert reme_engine.allocated_bytes == 0


@pytest.mark.parametrize("length", [12000, 262143])
def test_search_returns_complete_long_line_events(length):
    with reme_native.RemeEngine() as reme_engine:
        output, events, status = compute(reme_engine, "search", {"pattern": "x"}, b"x" * length + b"\n", 65536)
        assert output == b"" and status == 0
        assert events[0].text == "x" * length
        assert events[1].selected_lines == 1
        assert reme_engine.allocated_bytes == 0


@pytest.mark.parametrize(
    "operation,program,source,expected",
    [
        ("jq", "{a:empty,b:.}", b"null\n" * 1000, b""),
        ("awk", 'BEGIN {for(i=0;i<5000;i++) {NF=2; NF=0}; print "ok"}', b"", b"ok\n"),
    ],
)
def test_temporary_stream_state_stays_bounded(operation, program, source, expected):
    with reme_native.RemeEngine(engine_limits={"max_state_bytes": 262144}) as reme_engine:
        assert compute(reme_engine, operation, {"program": program}, source)[0] == expected
        assert reme_engine.allocated_bytes == 0


@pytest.mark.parametrize("chunk", [1, 37, 65536])
@pytest.mark.parametrize(
    "operation,configuration,source,expected",
    [
        ("jq", {"program": ".a, .b | .c", "compact": True}, b'{"a":{"c":1},"b":{"c":2}}', b"1\n2\n"),
        ("jq", {"program": ".[] | .a, .b", "compact": True}, b'[{"a":1,"b":2}]', b"1\n2\n"),
        (
            "jq",
            {"program": "{a: .a | .c, b: .b | .c}", "compact": True},
            b'{"a":{"c":1},"b":{"c":2}}',
            b'{"a":1,"b":2}\n',
        ),
        ("awk", {"program": "BEGIN {i=1} {print $i++, i; print $0}"}, b"10 20\n", b"10 1\n11 20\n"),
        ("awk", {"program": "{print $1--; print $0}"}, b"10 20\n", b"10\n9 20\n"),
        ("awk", {"program": "{print NF}", "field_separator": ","}, b"\n", b"0\n"),
        ("awk", {"program": 'BEGIN {print split("",a,",")}'}, b"", b"0\n"),
        ("awk", {"program": "{print ($1==0), ($3==0)}", "field_separator": ","}, b",1\n", b"0 0\n"),
        ("awk", {"program": "{print NF, $1}", "field_separator": "a*"}, b"bbb\n", b"1 bbb\n"),
        ("jq", {"program": "5.9 % 2", "compact": True}, b"null", b"1\n"),
        ("jq", {"program": "if . then 1,2 else 3,4 end", "compact": True}, b"false", b"3\n4\n"),
        ("jq", {"program": ".then.else.end", "compact": True}, b'{"then":{"else":{"end":9}}}', b"9\n"),
        ("jq", {"program": ".[1.5], has(1.0)", "compact": True}, b"[10,20,30]", b"20\ntrue\n"),
        ("jq", {"program": "{a:empty,b:(1/0)}", "compact": True}, b"null", b""),
        ("jq", {"program": "((1/0) + empty) // 7", "compact": True}, b"null", b"7\n"),
        ("jq", {"program": "(1,2) + (10,20)", "compact": True}, b"null", b"11\n12\n21\n22\n"),
    ],
)
def test_language_expression_and_empty_value_regressions(operation, configuration, source, expected, chunk):
    with reme_native.RemeEngine() as engine:
        output, _, status = compute(engine, operation, configuration, source, chunk)
        assert output == expected and status == 0
        assert engine.allocated_bytes == engine.active_streams == 0


def test_jq_fallback_respects_small_work_and_output_budgets():
    source = json.dumps([None, False, *range(600), False]).encode()
    limits = {"work_per_step": 7, "output_chunk_bytes": 3}
    with reme_native.RemeEngine(limits) as engine:
        output, _, status = compute(
            engine,
            "jq",
            {"program": ".[] // 9999", "compact": True},
            source,
            operation_limits={"max_vm_stack": 16},
        )
        assert output == b"".join(f"{i}\n".encode() for i in range(600)) and status == 0
        assert engine.allocated_bytes == 0


def test_jq_wide_objects_yield_and_release_state_on_cancel():
    program = "{" + ",".join(f"k{i}:{i}" for i in range(600)) + "}"
    limits = {"work_per_step": 7, "output_chunk_bytes": 3}
    with reme_native.RemeEngine(limits) as engine:
        output, _, status = compute(
            engine,
            "jq",
            {"program": program, "compact": True},
            b"null",
            operation_limits={"max_vm_stack": 16},
        )
        assert json.loads(output) == {f"k{i}": i for i in range(600)} and status == 0
        for expression in [program, ".[] // 0"]:
            with engine.open("jq", {"program": expression}, {"max_vm_stack": 16}) as stream:
                source = b"null\n" if expression == program else b"[1,2,3,4,5]"
                offset = 0
                batch = stream.drain()
                while offset < len(source) and not batch.busy:
                    batch = stream.feed(source[offset:])
                    offset += batch.consumed
                assert batch.busy and engine.allocated_bytes > 0
                stream.cancel()
                assert engine.allocated_bytes == engine.active_streams == 0


def test_jq_retained_sort_keys_obey_state_limits_and_release_on_error():
    configuration = {
        "program": "sort_by($keys[] | $v)",
        "variables": {"keys": [1] * 50, "v": 0},
        "compact": True,
    }
    source = json.dumps(list(range(49, -1, -1))).encode()
    with reme_native.RemeEngine({"max_state_bytes": 65536}) as engine:
        with pytest.raises(reme_native.RemeEngineError) as error:
            compute(engine, "jq", configuration, source, operation_limits={"max_vm_stack": 16})
        assert error.value.code == "LIMIT_EXCEEDED"
        assert engine.allocated_bytes == engine.active_streams == 0
    with reme_native.RemeEngine({"max_state_bytes": 262144}) as engine:
        output, _, status = compute(engine, "jq", configuration, source, operation_limits={"max_vm_stack": 16})
        assert json.loads(output) == json.loads(source) and status == 0
        assert engine.allocated_bytes == 0


@pytest.mark.parametrize("value", ["\n", "\t", "\r", "\b", "\f", "\u0001", "北京", "\\"])
def test_jq_json_value_limit_matches_encoded_control_escapes(value):
    source = json.dumps(value, ensure_ascii=False).encode()
    with reme_native.RemeEngine() as engine:
        output, _, status = compute(
            engine,
            "jq",
            {"program": ".", "compact": True},
            source,
            chunk=1,
            operation_limits={"max_json_value_bytes": len(source)},
        )
        assert json.loads(output) == value and status == 0
        with pytest.raises(reme_native.RemeEngineError) as error:
            compute(engine, "jq", {"program": "."}, source, operation_limits={"max_json_value_bytes": len(source) - 1})
        assert error.value.code == "LIMIT_EXCEEDED"
        assert engine.allocated_bytes == engine.active_streams == 0

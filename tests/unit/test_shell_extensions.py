"""Exercise extended command syntax and streamed Python output through public Jobs."""

import pytest

from reme.core.job_scope import service_tool_scope


@pytest.mark.asyncio
@pytest.mark.parametrize("storage", ["local", "sqlite"])
async def test_shell_only_matching_and_jq_slurp(make_app, storage):
    components = {"storage": {storage: {"backend": storage}}, "file_system": {"default": {"storage": storage}}}
    async with make_app(components=components) as app:

        async def shell(cmd):
            result = await app.run_job("shell", cmd=cmd)
            assert result.success, result.answer
            return result.metadata["reme_shell"]["stdout"]

        note = "remefs://project/ids.txt"
        await shell(f"printf 'ID1 ID2\\ncontext\\nID3\\n' > {note}")
        assert await shell(f"rg -no 'ID[0-9]+' {note}") == "1:ID1\n1:ID2\n3:ID3\n"
        assert await shell(f"rg -co 'ID[0-9]+' {note}") == "3\n"
        assert await shell(f"rg -olc 'ID[0-9]+' {note}") == "3\n"
        assert await shell(f"rg -ocl 'ID[0-9]+' {note}") == f"{note}\n"
        assert await shell(f"rg -oclc 'ID[0-9]+' {note}") == "3\n"
        assert await shell(f"rg --only-matching --files-with-matches --count 'ID[0-9]+' {note}") == "3\n"
        assert await shell(f"rg -nov -C1 'ID[0-9]+' {note}") == "1-ID1\n1-ID2\n2:context\n3-ID3\n"
        assert await shell(f"rg -co -m1 -A2 'ID[0-9]+' {note}") == "3\n"
        assert await shell("printf '中文\\n🍀' | rg -co 'a*'") == "11\n"
        assert await shell("printf '中文' | rg -o '$'") == "中文\n"
        assert await shell(f"rg -o -m 1 'ID[0-9]+' {note}") == "ID1\nID2\n"
        assert await shell(f"rg -n -o -C1 'ID[0-9]+' {note}") == "1:ID1\n1:ID2\n2-context\n3:ID3\n"
        assert await shell(f"rg --only-matching 'ID[0-9]+' {note} | head -n 1") == "ID1\n"
        await shell('printf \'{"503":118}\\n{"503":2}\\n\' > remefs://project/events.jsonl')
        assert await shell("jq -s 'length' remefs://project/events.jsonl") == "2\n"
        assert await shell("jq --slurp -c 'map(.\"503\")' remefs://project/events.jsonl") == "[118,2]\n"
        assert await shell('echo \'{"outer":{"a b":1}}\' | jq \'.outer."a b"\'') == "1\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("storage", ["local", "sqlite"])
async def test_rg_output_modes_follow_linux_order(make_app, storage):
    components = {"storage": {storage: {"backend": storage}}, "file_system": {"default": {"storage": storage}}}
    async with make_app(components=components) as app:
        note = "remefs://project/ids.txt"
        assert (await app.run_job("shell", cmd=f"echo 'ID1 ID2' > {note}")).success
        for cmd, expected in [
            (f"rg -lc ID {note}", "1\n"),
            (f"rg -cl ID {note}", f"{note}\n"),
            (f"rg -clc ID {note}", "1\n"),
            (f"rg --files-with-matches --count ID {note}", "1\n"),
            (f"rg -c --files {note}", f"{note}\n"),
            (f"rg --files -c ID {note}", "1\n"),
            (f"rg -q --files {note}", ""),
            (f"rg -qlc ID {note}", ""),
            ("echo ID | rg -l ID", "<stdin>\n"),
            ("echo ID | rg -l0 ID", "<stdin>\0"),
            (f"echo ID | rg -c ID - {note}", f"<stdin>:1\n{note}:1\n"),
            (f"echo ID | rg -n ID - {note}", f"<stdin>:1:ID\n{note}:1:ID1 ID2\n"),
        ]:
            result = await app.run_job("shell", cmd=cmd)
            assert result.success, (cmd, result.answer)
            assert result.metadata["reme_shell"]["stdout"] == expected, cmd
        result = await app.run_job("shell", cmd=f"rg -m0 -c --include-zero ID {note}")
        assert result.metadata["reme_shell"]["exit_code"] == 1
        assert result.metadata["reme_shell"]["stdout"] == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("storage", ["local", "sqlite"])
async def test_python_pipeline_streams_output_and_closes_early(make_app, storage):
    components = {"storage": {storage: {"backend": storage}}, "file_system": {"default": {"storage": storage}}}
    async with make_app(components=components) as app:
        cases = [
            ("python -c 'for i in range(22000): print(i)' | wc -l", "22000\n"),
            ("python -c 'for i in range(1000000): print(i)' | head -n 3", "0\n1\n2\n"),
            ("python -c 'import sys; sys.stdout.buffer.write(bytes([0,255,10]))' | base64 -w 0", "AP8K"),
            ("printf 'a\\nb\\n' | python -c 'import sys; print(sum(1 for _ in sys.stdin))'", "2\n"),
        ]
        for cmd, expected in cases:
            result = await app.run_job("shell", cmd=cmd, execution_timeout=10)
            assert result.success, result.answer
            assert result.metadata["reme_shell"]["stdout"] == expected
        assert (
            await app.run_job("shell", cmd="python -c 'for i in range(22000): print(i)' > remefs://project/numbers.txt")
        ).success
        result = await app.run_job("shell", cmd="cat remefs://project/numbers.txt | wc -l")
        assert result.success and result.answer == "22000\n"
        result = await app.run_job("python", code='print("x" * 80000)')
        assert result.success and result.metadata["reme_python"]["truncated"]
        assert len(result.metadata["reme_python"]["stdout"].encode()) <= 65536
        result = await app.run_job("python", code="print(42)")
        assert result.success and result.answer == "42\n"


@pytest.mark.asyncio
async def test_python_pipeline_keeps_output_bounded(make_app):
    components = {"file_system": {"default": {"limits": {"display_bytes": 256, "max_pipe_bytes": 4096}}}}
    async with make_app(components=components) as app:
        result = await app.run_job("shell", cmd="python -c 'print(\"x\" * 1000)' | wc -c")
        assert result.success and result.answer == "1001\n"
        path = "remefs://project/overflow.txt"
        result = await app.run_job("shell", cmd=f"python -c 'print(\"x\" * 5000)' > {path}")
        assert not result.success and result.metadata["reme_shell"]["error"]["code"] == "limit_exceeded"
        assert not result.metadata["reme_shell"]["changed_paths"]
        check = await app.run_job("shell", cmd=f"test -e {path} && echo exists || echo absent")
        assert check.answer == "absent\n"
        result = await app.run_job("python", code='print("x" * 5000)')
        assert not result.success and result.metadata["reme_python"]["error"]["code"] == "limit_exceeded"


@pytest.mark.asyncio
async def test_help_details_respect_visible_jobs(make_app):
    async with make_app() as app:
        overview = await app.run_job("help")
        assert overview.success and "`python`" in overview.answer
        detail = await app.run_job("help", job="python")
        assert detail.success and "reme.tee" in detail.answer and "reme.grep" in detail.answer
        assert detail.metadata["parameters"]["required"] == ["code"]
        with service_tool_scope(["help", "version"]):
            restricted = await app.run_job("help", job="python")
            assert not restricted.success
            allowed = await app.run_job("help", job="version")
            assert allowed.success


@pytest.mark.asyncio
@pytest.mark.parametrize("storage", ["local", "sqlite"])
async def test_tee_finishes_file_after_downstream_closes(make_app, storage):
    components = {"storage": {storage: {"backend": storage}}, "file_system": {"default": {"storage": storage}}}
    async with make_app(components=components) as app:
        target = "remefs://project/result.txt"
        assert (await app.run_job("shell", cmd=f"echo original > {target}")).success
        result = await app.run_job("shell", cmd=f"seq 1 3 | tee {target} | head -n 1")
        data = result.metadata["reme_shell"]
        assert result.success and data["stdout"] == "1\n"
        assert data["changed_paths"] == [target]
        failed = await app.run_job(
            "shell", cmd=f"""python -c 'print("partial"); raise SystemExit(7)' | tee {target} | head -n 1"""
        )
        assert not failed.success and not failed.metadata["reme_shell"]["changed_paths"]
        assert (await app.run_job("shell", cmd=f"cat {target}")).metadata["reme_shell"]["stdout"] == "1\n2\n3\n"

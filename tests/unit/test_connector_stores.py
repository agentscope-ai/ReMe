"""Exercise the configured collectors and retention jobs without reading a real display."""

import json
from hashlib import sha256
from unittest.mock import AsyncMock

import pytest
from native_cases import invoke, storage_components

from reme.plugins.connector_screenshot.components import snapshot
from reme.plugins.connector_screenshot.components.snapshot import (
    BaseSnapshotConnector,
    ScreenCaptureConnector,
)
from reme.plugins.context.components import store
from reme.plugins.context.components.connector import BaseConnector


async def test_snapshot_last_observation_and_cleanup_after_capture_stops(make_app, monkeypatch, storage):
    day = 86400
    now = 100 * day
    monkeypatch.setattr(snapshot, "time", lambda: now)
    monkeypatch.setattr(store, "time", lambda: now)
    initial = {"left": b"one", "right": b"two"}
    changed = {"left": b"three", "right": b"two"}
    capture = AsyncMock(side_effect=[initial, initial, changed, initial, initial])
    monkeypatch.setattr(ScreenCaptureConnector, "capture", capture)
    options = storage_components(storage)

    def start(enabled=False):
        return make_app("connector", components=options, jobs={"capture_screen": {"enabled": enabled}})

    async def sample(app):
        result = await invoke(app, "capture_screen")
        assert result.success, result.answer
        return [item["device"] for item in result.answer["items"]]

    async def cleanup(app):
        result = await invoke(app, "cleanup_screenshots")
        assert result.success, result.answer
        return result.answer["deleted"]

    def path(data):
        return "remefs://resource/screenshots/" + sha256(data).hexdigest() + ".png"

    async with start(True) as app:
        connector = await app.component("connector", "screenshots")
        assert isinstance(connector, BaseSnapshotConnector) and isinstance(connector, BaseConnector)
        assert connector.store is await app.component("resource_store", "screenshots")
        assert await sample(app) == ["left", "right"]
        assert await sample(app) == []
        now += day
        assert await sample(app) == ["left"]

    async with start(True) as app:
        now += 2 * day
        assert await sample(app) == ["left"]
        now += day + 1
        assert await cleanup(app) == [path(b"three")]
        assert await sample(app) == []
    async with start() as app:
        assert not app.job_manager.jobs["capture_screen"].config.enabled
        now += 3 * day - 1
        assert await cleanup(app) == []
        now += 1
        assert set(await cleanup(app)) == {path(b"one"), path(b"two")}
        assert not await cleanup(app)
        assert capture.await_count == 5


async def test_snapshot_scope_and_cleanup_protect_unknown_and_modified_files(make_app, monkeypatch, tmp_path):
    capture = AsyncMock(return_value={"left": b"original"})
    monkeypatch.setattr(ScreenCaptureConnector, "capture", capture)
    monkeypatch.setattr(snapshot, "cutoff_time", lambda days: float("inf"))
    async with make_app("connector", jobs={"capture_screen": {"enabled": True}}) as app:
        denied = await invoke(app, "capture_screen", _allowed_paths=["remefs://resource/other"])
        assert not denied.success
        capture.assert_not_called()
        assert (await invoke(app, "capture_screen", _allowed_paths=["remefs://resource/screenshots"])).success
        folder = tmp_path / "workspace/resource/screenshots"
        (image,) = folder.glob("*.png")
        image.write_bytes(b"edited")
        unknown = folder / (sha256(b"unknown").hexdigest() + ".png")
        unknown.write_bytes(b"unknown")
        assert (await invoke(app, "cleanup_screenshots")).answer == {"deleted": []}
        assert image.read_bytes() == b"edited" and unknown.read_bytes() == b"unknown"
        assert (folder / "cursor.json").exists()


@pytest.mark.parametrize("retry", [True, False])
async def test_snapshot_failure_does_not_acknowledge_unsaved_images(make_app, monkeypatch, tmp_path, retry):
    monkeypatch.setattr(snapshot, "time", lambda: 1)
    monkeypatch.setattr(ScreenCaptureConnector, "capture", AsyncMock(return_value={"one": b"one", "two": b"two"}))
    folder = tmp_path / "workspace/resource/screenshots"
    async with make_app("connector", jobs={"capture_screen": {"enabled": True}}) as app:
        with monkeypatch.context() as m:
            original = store.save

            async def fail(files, path, data, previous):
                if data == b"two":
                    raise OSError("write interrupted")
                return await original(files, path, data, previous)

            m.setattr(store, "save", fail)
            assert not (await invoke(app, "capture_screen")).success
            assert not json.loads((folder / "cursor.json").read_text())["devices"]
            (image,) = folder.glob("*.png")
    async with make_app("connector", jobs={"capture_screen": {"enabled": retry}}) as app:
        if retry:
            assert (await invoke(app, "capture_screen")).answer["created"] == 2
            assert len(list(folder.glob("*.png"))) == 2
            assert set(json.loads((folder / "cursor.json").read_text())["devices"]) == {"one", "two"}
        assert (await invoke(app, "cleanup_screenshots")).success
        assert not image.exists() and not list(folder.glob("*.png"))


async def test_cleanup_steps_report_each_store_and_respect_disabled_retention(make_app, monkeypatch):
    monkeypatch.setattr(snapshot, "time", lambda: 1)
    stores = {
        "archive": {"backend": "snapshot", "ttl_days": None},
        "other": {"backend": "snapshot", "ttl_days": 1},
    }
    steps = [{"backend": "cleanup_resource_step", "store": name} for name in ("screenshots", "archive", "other")]
    async with make_app(
        "connector", components={"resource_store": stores}, jobs={"cleanup_screenshots": {"steps": steps}}
    ) as app:
        paths = {}
        for name, target in {
            key: await app.component("resource_store", key) for key in app.component_names("resource_store")
        }.items():
            (item,) = await target.record(target.scope, {"left": b"same"})
            paths[name] = item["path"]
        result = await invoke(app, "cleanup_screenshots")
        assert result.success and result.answer == {"deleted": [paths["screenshots"], paths["other"]]}
        archive = await app.component("resource_store", "archive")
        assert await archive.record(archive.scope, {"left": b"same"}) == []


async def test_harness_cleanup_without_an_inbox_ignores_foreign_files(make_app, tmp_path):
    components = {"resource_store": {"sessions": {"backend": "harness", "sources": ["codex"]}}}
    jobs = {"cleanup_resources": {"steps": [{"backend": "cleanup_resource_step", "store": "sessions"}]}}
    folder = tmp_path / "workspace/resource/codex/other"
    folder.mkdir(parents=True)
    for name in ("meta.json", "cursor.json", "messages.jsonl"):
        (folder / name).write_text("unrelated")
    async with make_app(plugins=["connector-harness"], components=components, jobs=jobs) as app:
        result = await invoke(app, "cleanup_resources")
        assert result.success and result.answer == {"deleted": []}
        assert (folder / "messages.jsonl").read_text() == "unrelated"


@pytest.mark.parametrize("damage", ["change", "directory", "missing", "same"])
async def test_snapshot_verifies_reused_content(make_app, monkeypatch, storage, damage):
    options = storage_components(storage)
    monkeypatch.setattr(snapshot, "time", lambda: 1)
    async with make_app("connector", components=options) as app:
        target = await app.component("resource_store", "screenshots")
        for data in (b"first", b"second", b"first"):
            (item,) = await target.record(target.scope, {"screen": data})
        path = item["path"]
        async with target.file_system.files(scope=target.scope) as files:
            if damage == "change":
                await files.write_bytes(path, b"replacement")
            if damage in ("directory", "missing"):
                await files.unlink(path)
            if damage == "directory":
                await files.mkdir(path)
            before = await files.read_blob(target.checkpoint)
    monkeypatch.setattr(snapshot, "time", lambda: 2)
    async with make_app("connector", components=options) as app:
        target = await app.component("resource_store", "screenshots")
        if damage in ("change", "directory"):
            from reme.core.schema.file_system_error import FileSystemError

            with pytest.raises(FileSystemError):
                await target.record(target.scope, {"screen": b"first"})
            async with target.file_system.files(scope=target.scope) as files:
                assert (await files.read_blob(target.checkpoint)).data == before.data
                if damage == "change":
                    assert await files.collect(path) == b"replacement"
                else:
                    assert (await files.stat(path)).kind == "directory"
        else:
            assert await target.record(target.scope, {"screen": b"first"}) == ([item] if damage == "missing" else [])
            assert await target.record(target.scope, {"screen": b"first"}) == []


async def test_reusing_an_existing_snapshot_does_not_claim_ownership(make_app, storage, monkeypatch):
    options = storage_components(storage)
    monkeypatch.setattr(snapshot, "time", lambda: 1)
    async with make_app("connector", components=options) as app:
        target = await app.component("resource_store", "screenshots")
        path = target.folder.child(sha256(b"original").hexdigest() + ".png")
        async with target.file_system.files(scope=target.scope) as files:
            await files.mkdir(target.folder, parents=True)
            await files.write_bytes(path, b"original")
        assert len(await target.record(target.scope, {"left": b"original", "right": b"new"})) == 2
    async with make_app("connector", components=options) as app:
        target = await app.component("resource_store", "screenshots")
        assert await target.cleanup(target.scope) == [str(target.folder.child(sha256(b"new").hexdigest() + ".png"))]
        assert not await target.record(target.scope, {"left": b"original"})
        async with target.file_system.files(scope=target.scope) as files:
            assert await files.collect(path) == b"original"


@pytest.mark.parametrize("failure", ["budget", "checkpoint", "concurrent"])
async def test_snapshot_publication_tracks_only_its_own_images(make_app, monkeypatch, storage, failure):
    from reme.core.schema.file_system_error import FileSystemError
    from reme.plugins.file_system.runtime.files import ScopedFileOps

    data = b"x" * 1024
    options = storage_components(storage)
    if failure == "budget":
        options["file_system"]["default"]["limits"] = {"max_total_write_bytes": len(data) + 128}
    monkeypatch.setattr(snapshot, "time", lambda: 1)
    write = ScopedFileOps.write_bytes

    async with make_app("connector", components=options) as app:
        target = await app.component("resource_store", "screenshots")
        path = target.folder.child(sha256(data).hexdigest() + ".png")

        async def interrupt(files, dest, content, **kwargs):
            if failure == "checkpoint" and dest == target.checkpoint and json.loads(content)["devices"]:
                raise OSError("device checkpoint failed")
            if failure == "concurrent" and dest == path:
                await write(files, dest, content)
            return await write(files, dest, content, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(ScopedFileOps, "write_bytes", interrupt)
            if failure == "budget":
                with pytest.raises(FileSystemError, match="max_total_write_bytes"):
                    await target.record(target.scope, {"screen": data})
                async with target.file_system.files(scope=target.scope) as files:
                    assert not await files.exists(path) and not await files.exists(target.checkpoint)
                return
            if failure == "checkpoint":
                with pytest.raises(OSError, match="checkpoint failed"):
                    await target.record(target.scope, {"screen": data})
            else:
                assert await target.record(target.scope, {"screen": data})
        async with target.file_system.files(scope=target.scope) as files:
            assert await files.collect(path) == data
            assert bool(json.loads(await files.collect(target.checkpoint))["devices"]) == (failure == "concurrent")

    async with make_app("connector", components=options) as app:
        target = await app.component("resource_store", "screenshots")
        assert bool(await target.record(target.scope, {"screen": data})) == (failure == "checkpoint")
        assert await target.cleanup(target.scope) == ([str(path)] if failure == "checkpoint" else [])

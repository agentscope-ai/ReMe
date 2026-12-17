"""Location history through the workspace journal and standard Jobs."""

import json
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from fastmcp import Client
from httpx import ASGITransport, AsyncClient

from reme.services import create_service
from reme.components.location import LocalLocationHistory
from reme.components.location.base import (
    InvalidLocationSnapshot,
    LocationAccessDenied,
    LocationConflict,
)
from reme.config import resolve_app_config
from reme.core.application import Application
from reme.core.context import ApplicationContext
from reme.schema.location import LocationInput, LocationQuery


def _fix(minutes=0):
    return LocationInput(
        id=uuid4(),
        device_id=uuid4(),
        platform="android",
        trigger="interval",
        captured_at=datetime(2026, 1, 1, tzinfo=UTC) + timedelta(minutes=minutes),
        timezone="Etc/UTC",
        longitude=20.5,
        latitude=10.25,
        accuracy_m=120,
    )


@pytest.mark.asyncio
async def test_location_rotation_retry_and_rebuild(tmp_path, monkeypatch):
    """Rotate, deduplicate, and rebuild the history from its segments."""
    monkeypatch.setattr("reme.components.location.local.LOCATION_SEGMENT_SIZE", 2)
    context = ApplicationContext(workspace_dir=tmp_path)
    from tests.unit.file_system_support import open_filesystem

    owner = open_filesystem(app_context=context)
    fs = await owner.__aenter__()
    history = LocalLocationHistory(app_context=context, file_system=fs)
    await history.start()
    try:
        first, second, third = _fix(1), _fix(3), _fix(2)
        await history.append(first)
        await history.append(second)
        await history.close()
        with (tmp_path / "location/000001.jsonl").open("ab") as file:
            file.write(b'{"interrupted":')
        await history.start()
        receipt = await history.append(third)
        assert (receipt["path"], receipt["line"], receipt["seq"]) == ("remefs://location/000002.jsonl", 1, 3)
        for denied in ([], ["daily"]):
            with pytest.raises(LocationAccessDenied):
                await history.append(third, allowed_paths=denied)
            with pytest.raises(LocationAccessDenied):
                await history.list(LocationQuery(), allowed_paths=denied)
        assert receipt == await history.append(third)
        with pytest.raises(LocationConflict):
            await history.append(third.model_copy(update={"latitude": 4}))
        page = await history.list(LocationQuery(limit=1))
        assert page["items"][0]["record"]["id"] == str(second.id)
        await history.append(_fix(2))
        rest = await history.list(LocationQuery(offset=page["next_offset"], snapshot=page["snapshot"]))
        assert [item["record"]["id"] for item in rest["items"]] == [str(third.id), str(first.id)]
        with pytest.raises(InvalidLocationSnapshot):
            await history.list(LocationQuery(snapshot=page["snapshot"], device_id=first.device_id))
    finally:
        await history.close()

    with (tmp_path / "location/000002.jsonl").open("ab") as file:
        file.write(b'{"interrupted":')
    await history.start()
    try:
        for denied in ([], ["daily"]):
            with pytest.raises(LocationAccessDenied):
                await history.append(third, allowed_paths=denied)
            with pytest.raises(LocationAccessDenied):
                await history.list(LocationQuery(), allowed_paths=denied)
        assert receipt == await history.append(third)
        with pytest.raises(InvalidLocationSnapshot):
            await history.list(LocationQuery(snapshot=page["snapshot"]))
        assert len((await history.list(LocationQuery()))["items"]) == 4
    finally:
        await history.close()

    await owner.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_location_unavailable_when_path_is_occupied(tmp_path):
    """An existing workspace file at the journal path leaves the optional component unavailable."""
    location = tmp_path / "location"
    location.write_text("user file", encoding="utf-8")
    from tests.unit.file_system_support import open_filesystem

    context = ApplicationContext(workspace_dir=tmp_path)
    async with (
        open_filesystem(app_context=context) as fs,
        LocalLocationHistory(app_context=context, file_system=fs) as history,
    ):
        assert not history.available
        assert location.read_text(encoding="utf-8") == "user file"


@pytest.fixture(
    name="boundary_file",
    params=[None, "valid", "invalid"],
    ids=["coordinates", "offline-area", "bad-area"],
)
def location_boundary_file(request, tmp_path):
    """Provide an optional, isolated administrative boundary."""
    if not request.param:
        return ""
    pytest.importorskip("shapely")
    boundary = tmp_path / f"{request.param}.geojson"
    boundary.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "dataset_version": "test-v1",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"level": "city", "city": "Example City"},
                        "geometry": (
                            {
                                "type": "Polygon",
                                "coordinates": [[[20, 10], [21, 10], [21, 11], [20, 11], [20, 10]]],
                            }
                            if request.param == "valid"
                            else None
                        ),
                    },
                ],
            },
        ),
        encoding="utf-8",
    )
    return boundary.name


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["default", "device"])
async def test_location_jobs_share_http_and_mcp_history(tmp_path, boundary_file, name):
    """Open both Jobs through the standard service and share one durable record."""
    config = resolve_app_config(
        config="studio",
        _environment={"REME_LOCATION_BOUNDARIES": boundary_file},
        log_config=False,
    )
    locations = config["components"]["location"]
    locations[name] = locations.pop("default")
    for job in ("location_append", "location_list"):
        config["jobs"][job]["steps"][0]["location"] = name
    app = Application(
        workspace_dir=tmp_path,
        enable_logo=False,
        log_to_file=False,
        service={"backend": "http", "web_enabled": False},
        components={kind: config["components"][kind] for kind in ("storage", "file_system", "location")},
        jobs={name: config["jobs"][name] for name in ("service_info", "location_append", "location_list")},
    )
    service = create_service(app, api_token="test-token")
    service.build_service(app)
    service.add_jobs(app)
    record = _fix().model_dump(mode="json")
    token = {"X-ReMe-API-Token": "test-token"}
    async with app, AsyncClient(transport=ASGITransport(app=service.api), base_url="http://localhost") as http:
        assert (await http.post("/location_append", json=record)).status_code == 401
        assert (await http.post("/mcp", json={})).status_code == 401
        info = (await http.post("/service_info", json={"fields": ["location"]}, headers=token)).json()["answer"]
        assert info["location"] == {"version": 1}
        invalid = (await http.post("/location_append", json={**record, "longitude": 200}, headers=token)).json()
        assert not invalid["success"] and "longitude" in invalid["answer"]
        from reme.constants import REME_WORKSPACE_HEADER

        wrong_workspace = await http.post(
            "/location_append", json=record, headers={**token, REME_WORKSPACE_HEADER: "old"}
        )
        assert wrong_workspace.status_code == 409
        assert not (tmp_path / "location/000001.jsonl").exists()

        async with Client(service.mcp_server) as mcp:
            assert {tool.name for tool in await mcp.list_tools()} >= {"reme_location_append", "reme_location_list"}
            receipt = (await mcp.call_tool("reme_location_append", record)).structured_content
            assert receipt["path"] == "remefs://location/000001.jsonl"
            assert (await http.post("/location_append", json=record, headers=token)).json()["answer"] == receipt
            conflict = (await http.post("/location_append", json={**record, "longitude": 21}, headers=token)).json()
            assert not conflict["success"] and conflict["metadata"]["code"] == "location_conflict"

            page = (await http.post("/location_list", json={}, headers=token)).json()["answer"]
            assert (await mcp.call_tool("reme_location_list", {})).structured_content == page
            assert len(page["items"]) == 1
            item = page["items"][0]
            assert item["record"]["id"] == record["id"]
            assert item["area"] == (
                {"city": "Example City", "level": "city", "dataset_version": "test-v1"}
                if boundary_file == "valid.geojson"
                else None
            )


@pytest.mark.asyncio
async def test_location_steps_only_require_public_history_operations():
    from reme.components.location import BaseLocationHistory
    from reme.steps.location.append import LocationAppendStep
    from reme.steps.location.list import LocationListStep

    class MemoryHistory(BaseLocationHistory):
        @property
        def available(self):
            return True

        async def append(self, fix, *, allowed_paths=None):
            return {"id": str(fix.id), "paths": allowed_paths}

        async def list(self, query, *, allowed_paths=None):
            return {"paths": allowed_paths}

    history = MemoryHistory()
    fix = _fix()
    allowed = ["location"]
    receipt = await LocationAppendStep(location=history)(**fix.model_dump(), _allowed_paths=allowed)
    assert receipt.answer == {"id": str(fix.id), "paths": allowed}
    page = await LocationListStep(location=history)(_allowed_paths=allowed)
    assert page.answer == {"paths": allowed}

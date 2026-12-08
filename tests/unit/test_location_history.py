"""Location history through the workspace journal and standard Jobs."""

from datetime import UTC, datetime, timedelta
import json
from uuid import uuid4

from fastmcp import Client
from httpx import ASGITransport, AsyncClient
import pytest

from reme.components.location import LocalLocationHistory
from reme.components.location.base import InvalidLocationSnapshot, LocationConflict
from reme.config.config_parser import resolve_app_config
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
    history = LocalLocationHistory(app_context=context)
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
        assert (receipt["path"], receipt["line"], receipt["seq"]) == ("location/000002.jsonl", 1, 3)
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
        assert receipt == await history.append(third)
        with pytest.raises(InvalidLocationSnapshot):
            await history.list(LocationQuery(snapshot=page["snapshot"]))
        assert len((await history.list(LocationQuery()))["items"]) == 4
    finally:
        await history.close()


@pytest.mark.asyncio
async def test_location_uses_one_workspace_writer(tmp_path):
    """Only one component may own the writer lock for a workspace."""
    context = ApplicationContext(workspace_dir=tmp_path)
    primary = LocalLocationHistory(app_context=context)
    secondary = LocalLocationHistory(app_context=context)
    await primary.start()
    await secondary.start()
    try:
        assert not secondary.available
        assert primary.available
    finally:
        await secondary.close()
        await primary.close()


@pytest.mark.asyncio
async def test_location_unavailable_when_path_is_occupied(tmp_path):
    """An existing workspace file at the journal path leaves the optional component unavailable."""
    location = tmp_path / "location"
    location.write_text("user file", encoding="utf-8")
    history = LocalLocationHistory(app_context=ApplicationContext(workspace_dir=tmp_path))
    async with history:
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
async def test_location_jobs_share_http_and_mcp_history(tmp_path, boundary_file):
    """Open both Jobs through the standard service and share one durable record."""
    config = resolve_app_config(
        config="proactive",
        _environment={"REME_LOCATION_BOUNDARIES": boundary_file},
        log_config=False,
    )
    app = Application(
        workspace_dir=tmp_path,
        enable_logo=False,
        log_to_file=False,
        service={"backend": "http", "web_enabled": False},
        components={"location": config["components"]["location"]},
        jobs={name: config["jobs"][name] for name in ("get_client_info", "location_append", "location_list")},
    )
    service = app.context.service
    service.build_service(app, api_token="test-token")
    service.add_jobs(app)
    record = _fix().model_dump(mode="json")
    token = {"X-ReMe-API-Token": "test-token"}
    async with app, AsyncClient(transport=ASGITransport(app=service.service), base_url="http://localhost") as http:
        assert (await http.post("/location_append", json=record)).status_code == 401
        assert (await http.post("/mcp", json={})).status_code == 401
        info = (await http.post("/get_client_info", json={}, headers=token)).json()["answer"]
        assert info["location"] == {"version": 1}
        invalid = (await http.post("/location_append", json={**record, "longitude": 200}, headers=token)).json()
        assert not invalid["success"] and invalid["metadata"]["code"] == "location_invalid"
        wrong_workspace = (
            await http.post("/location_append", json={**record, "expected_workspace": "old-workspace"}, headers=token)
        ).json()
        assert not wrong_workspace["success"] and wrong_workspace["metadata"]["code"] == "workspace_changed"
        assert not (tmp_path / "location/000001.jsonl").exists()

        async with Client(service.mcp_server) as mcp:
            assert {tool.name for tool in await mcp.list_tools()} >= {"location_append", "location_list"}
            receipt = (await mcp.call_tool("location_append", record)).structured_content
            assert receipt["path"] == "location/000001.jsonl"
            assert (await http.post("/location_append", json=record, headers=token)).json()["answer"] == receipt
            conflict = (await http.post("/location_append", json={**record, "longitude": 21}, headers=token)).json()
            assert not conflict["success"] and conflict["metadata"]["code"] == "location_conflict"

            page = (await http.post("/location_list", json={}, headers=token)).json()["answer"]
            assert (await mcp.call_tool("location_list", {})).structured_content == page
            assert len(page["items"]) == 1
            item = page["items"][0]
            assert item["record"]["id"] == record["id"]
            assert item["area"] == (
                {"city": "Example City", "level": "city", "dataset_version": "test-v1"}
                if boundary_file == "valid.geojson"
                else None
            )

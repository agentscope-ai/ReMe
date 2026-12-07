"""Optional offline administrative-area lookup."""

from math import cos, radians
from pathlib import Path

from ...utils.files.workspace_files import WorkspaceFiles

_LEVELS = ("country", "region", "city", "district")


class LocationAreas:
    """Index boundary features with explicit administrative names and levels."""

    def __init__(self, files: WorkspaceFiles, path: Path):
        from shapely import STRtree
        from shapely.errors import ShapelyError
        from shapely.geometry import shape

        document = files.read_json(path, None)
        if not isinstance(document, dict) or document.get("type") != "FeatureCollection":
            raise ValueError("Location boundaries must be a GeoJSON FeatureCollection")
        self._version = document.get("dataset_version")
        if not isinstance(self._version, str) or not self._version:
            raise ValueError("Location boundaries need a dataset_version")
        geometries = []
        self._areas = []
        for feature in document["features"]:
            properties = feature["properties"]
            level = properties["level"]
            fields = _LEVELS[: _LEVELS.index(level) + 1]
            area = {key: properties[key] for key in ("country_code", *fields) if properties.get(key)}
            if any(not isinstance(value, str) for value in area.values()) or level not in area:
                raise ValueError("Invalid location boundary name")
            geometry_data = feature["geometry"]
            if not isinstance(geometry_data, dict):
                raise ValueError("Invalid location boundary geometry")
            try:
                geometry = shape(geometry_data)
            except (IndexError, OverflowError, ShapelyError) as error:
                raise ValueError("Invalid location boundary geometry") from error
            if geometry.geom_type not in ("Polygon", "MultiPolygon") or geometry.is_empty or not geometry.is_valid:
                raise ValueError("Location boundary must be a valid Polygon or MultiPolygon")
            geometries.append(geometry)
            self._areas.append((len(fields), {**area, "level": level, "dataset_version": self._version}))
        self._tree = STRtree(geometries)

    def resolve(self, longitude: float, latitude: float, accuracy_m: float | None) -> dict | None:
        """Use the most specific boundary that covers the fix and its uncertainty."""
        from shapely import Point
        from shapely.affinity import scale

        point = Point(longitude, latitude)
        target = point
        if accuracy_m:
            radius_y = min(180, accuracy_m / 110574)
            radius_x = min(360, accuracy_m / (111320 * max(cos(radians(latitude)), 0.0001)))
            target = scale(point.buffer(1), xfact=radius_x, yfact=radius_y, origin=point)
        matches = [self._areas[index] for index in self._tree.query(target, predicate="covered_by")]
        for depth in sorted({entry[0] for entry in matches}, reverse=True):
            areas = [area for rank, area in matches if rank == depth]
            if all(area == areas[0] for area in areas):
                return areas[0]
        return None

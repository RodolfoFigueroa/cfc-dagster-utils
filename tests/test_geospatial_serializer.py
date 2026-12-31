import json
from pathlib import Path
from unittest.mock import Mock

import dagster as dg
import geopandas as gpd
import pandas as pd
import pyogrio
import pytest
from pyogrio.errors import DataSourceError
from shapely import LineString, Point, from_wkb

from cfc_dagster_utils.frames import FrameBatches
from cfc_dagster_utils.managers.file import FileIOManager
from cfc_dagster_utils.serializers import FileSerializer, geospatial
from cfc_dagster_utils.serializers.geospatial import (
    GeoJSONSerializer,
    GeoPackageSerializer,
)
from cfc_dagster_utils.storage import LocalFileStorageResource

_Serializer = FileSerializer[gpd.GeoDataFrame, gpd.GeoDataFrame]
_FRAME = dg.DagsterType(
    type_check_fn=lambda _context, value: isinstance(value, gpd.GeoDataFrame),
    name="SpatialFrame",
    typing_type=gpd.GeoDataFrame,
)

_KEY = dg.AssetKey("places")
_PATH = dg.DagsterType(
    type_check_fn=lambda _context, value: isinstance(value, Path),
    name="SpatialPath",
    typing_type=Path,
)
_FORMATS = pytest.mark.parametrize(
    "case",
    [
        (GeoPackageSerializer(), "geopackage", ".gpkg"),
        (GeoJSONSerializer(), "geojson", ".geojson"),
    ],
)


@pytest.fixture
def places() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "city": ["México", "unknown"],
            "code": [9, 0],
            "location": [Point(-99, 19), None],
        },
        geometry="location",
        crs="EPSG:4326",
    )


def _manager(root: Path, serializer: _Serializer) -> FileIOManager:
    return FileIOManager(
        file_storage_resource=LocalFileStorageResource(root_directory=root),
        serializer=serializer,
    )


def _check_places(value: object) -> None:
    assert isinstance(value, gpd.GeoDataFrame)
    assert value["city"].tolist() == ["México", "unknown"]
    assert value["code"].tolist() == [9, 0]
    assert value.geometry.tolist() == [Point(-99, 19), None]
    assert value.crs == "EPSG:4326"


def test_standalone_geopackage(tmp_path: Path, places: gpd.GeoDataFrame) -> None:
    path = tmp_path / "places.gpkg"
    serializer = GeoPackageSerializer()
    serializer.write(places, path)
    _check_places(serializer.read(path))
    info, _, geometry, fields = pyogrio.raw.read(path)
    assert list(info["fields"]) == ["city", "code"]
    assert fields[0].tolist() == ["México", "unknown"]
    assert fields[1].tolist() == [9, 0]
    assert from_wkb(geometry).tolist() == [Point(-99, 19), None]


def test_standalone_geojson(tmp_path: Path, places: gpd.GeoDataFrame) -> None:
    path = tmp_path / "places.geojson"
    serializer = GeoJSONSerializer()
    serializer.write(places, path)
    _check_places(serializer.read(path))
    features = json.loads(path.read_bytes())["features"]
    assert features[0]["properties"] == {"city": "México", "code": 9}
    assert features[0]["geometry"] == {"type": "Point", "coordinates": [-99, 19]}
    assert features[1]["geometry"] is None


@_FORMATS
@pytest.mark.parametrize("explicit", [None, "other.dat", "other.zip"])
def test_managed_round_trip(
    tmp_path: Path,
    places: gpd.GeoDataFrame,
    monkeypatch: pytest.MonkeyPatch,
    case: tuple[_Serializer, str, str],
    explicit: str | None,
) -> None:
    serializer, identifier, extension = case
    manager = _manager(tmp_path, serializer)
    metadata = {"relative_path": explicit} if explicit else {}
    path = tmp_path / (explicit or f"places{extension}")
    with dg.build_output_context(
        asset_key=_KEY, definition_metadata=metadata
    ) as output:
        with monkeypatch.context() as patch:
            patch.setattr(pyogrio, "read_dataframe", Mock(side_effect=AssertionError))
            manager.handle_output(output, places)
            assert output.get_logged_metadata() == {
                "format": dg.MetadataValue.text(identifier),
                "relative_path": dg.MetadataValue.text(path.name),
                "size_bytes": dg.MetadataValue.int(path.stat().st_size),
                "row_count": dg.MetadataValue.int(len(places)),
                "geometry_column": dg.MetadataValue.text("location"),
            }
            with dg.build_input_context(
                asset_key=_KEY, upstream_output=output, dagster_type=_PATH
            ) as context:
                assert manager.load_input(context) == path
        with dg.build_input_context(
            asset_key=_KEY, upstream_output=output, dagster_type=_FRAME
        ) as context:
            monkeypatch.setattr(
                geospatial, "TemporaryDirectory", Mock(side_effect=AssertionError)
            )
            monkeypatch.setattr(
                geospatial, "copyfile", Mock(side_effect=AssertionError)
            )
            _check_places(manager.load_input(context))


@pytest.mark.parametrize("serializer", [GeoPackageSerializer(), GeoJSONSerializer()])
def test_invalid_options_and_outputs(
    tmp_path: Path,
    places: gpd.GeoDataFrame,
    serializer: _Serializer,
) -> None:
    options = {"driver": "unsupported"}
    with pytest.raises(TypeError):
        type(serializer)(**options)
    factory = Mock(side_effect=AssertionError)
    manager = _manager(tmp_path, serializer)
    places["geometry"] = ["one", "two"]
    for value in (
        pd.DataFrame(),
        gpd.GeoDataFrame(),
        places,
        FrameBatches(factory),
        object(),
    ):
        with (
            dg.build_output_context(asset_key=_KEY) as output,
            pytest.raises(TypeError, match="GeoDataFrame"),
        ):
            manager.handle_output(output, value)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("serializer", [GeoPackageSerializer(), GeoJSONSerializer()])
def test_empty_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    places: gpd.GeoDataFrame,
    serializer: _Serializer,
) -> None:
    manager = _manager(tmp_path, serializer)
    path = tmp_path / f"places{serializer.default_extension}"
    serializer.write(places, path)
    previous = path.read_bytes()
    monkeypatch.setattr(geospatial, "copyfile", Mock())
    with dg.build_output_context(asset_key=_KEY) as output:
        with pytest.raises(ValueError, match="empty"):
            manager.handle_output(output, places)
        assert not output.get_logged_metadata()
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == previous
    _check_places(serializer.read(path))


@pytest.mark.parametrize("failure", ["corrupt", "columns", "dtype", "geometry"])
def test_invalid_geopackage(
    tmp_path: Path,
    places: gpd.GeoDataFrame,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    serializer = GeoPackageSerializer()
    manager = _manager(tmp_path, serializer)
    path = tmp_path / "places.gpkg"
    serializer.write(places, path)
    previous = path.read_bytes()
    invalid = tmp_path / "invalid.gpkg"
    if failure == "corrupt":
        invalid.write_bytes(b"not a dataset")
    else:
        wrong = gpd.GeoDataFrame(places.copy())
        if failure == "columns":
            wrong.columns = ["other", "code", "location"]
        elif failure == "dtype":
            wrong["code"] = ["a", "b"]
        else:
            wrong["location"] = [LineString([(0, 0), (1, 1)]), None]
        serializer.write(wrong, invalid)
    monkeypatch.setattr(
        geospatial,
        "copyfile",
        lambda _, target: target.write_bytes(invalid.read_bytes()),
    )
    with dg.build_output_context(asset_key=_KEY) as output:
        with pytest.raises(DataSourceError if failure == "corrupt" else ValueError):
            manager.handle_output(output, places)
        assert not output.get_logged_metadata()
    assert set(tmp_path.iterdir()) == {invalid, path}
    assert path.read_bytes() == previous
    _check_places(serializer.read(path))


def test_geopackage_reserved_fields(tmp_path: Path, places: gpd.GeoDataFrame) -> None:
    path = tmp_path / "places.zip"
    places["fid"] = ["first", "second"]
    places["geom"] = ["north", "south"]
    serializer = GeoPackageSerializer()
    serializer.write(places, path)
    result = serializer.read(path)
    _check_places(result)
    assert result["fid"].tolist() == ["first", "second"]
    assert result["geom"].tolist() == ["north", "south"]

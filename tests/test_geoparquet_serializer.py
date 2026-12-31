import json
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import Mock

import dagster as dg
import geopandas as gpd
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from geopandas.testing import assert_geodataframe_equal
from shapely import Point, from_wkb

from cfc_dagster_utils.managers.file import FileIOManager
from cfc_dagster_utils.serializers.parquet import GeoParquetSerializer
from cfc_dagster_utils.storage import LocalFileStorageResource

if TYPE_CHECKING:
    from cfc_dagster_utils.serializers import FileSerializer

_KEY = dg.AssetKey(["census", "places"])
_DEFAULT = "census/places.geoparquet"


def _places(crs: int = 6372) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "code": pd.Series(["02", "01", "02"], dtype="string"),
            "location": gpd.GeoSeries([Point(10, 20), None, Point(10, 20)], crs=crs),
            "population": pd.Series([12, None, 12], dtype="Int64"),
            "missing": pd.Series([None] * 3, dtype="Float32"),
            "alternate": gpd.GeoSeries([None] * 3, crs=3857),
        },
        geometry="location",
    )


def _manager(root: Path) -> FileIOManager:
    return FileIOManager(
        file_storage_resource=LocalFileStorageResource(root_directory=root),
        serializer=GeoParquetSerializer(),
    )


@pytest.mark.parametrize(
    "frame",
    [_places(), _places(4326), _places().iloc[:0], _places().set_geometry("alternate")],
    ids=["projected", "geographic", "empty", "null_geometry"],
)
def test_complete_geoparquet(tmp_path: Path, frame: gpd.GeoDataFrame) -> None:
    serializer: FileSerializer[gpd.GeoDataFrame, gpd.GeoDataFrame] = (
        GeoParquetSerializer()
    )
    assert serializer.default_extension == ".geoparquet"
    path = tmp_path / "data.geoparquet"
    serializer.write(frame, path)
    for result in (serializer.read(path), gpd.read_parquet(path)):
        assert_geodataframe_equal(result, frame)
        for name in ("location", "alternate"):
            pd.testing.assert_series_equal(
                result[name].geom_type, frame[name].geom_type
            )
            assert result[name].crs == frame[name].crs
        assert result.active_geometry_name == frame.active_geometry_name
        assert result.crs == frame.crs

    reference = tmp_path / "reference.geoparquet"
    frame.to_parquet(reference, index=False)
    metadata = pq.read_metadata(path).metadata[b"geo"]
    assert metadata == pq.read_metadata(reference).metadata[b"geo"]
    table = pq.read_table(path)
    geo = json.loads(metadata)
    assert geo["primary_column"] == frame.active_geometry_name
    assert geo["columns"].keys() == {"location", "alternate"}
    for name, column in geo["columns"].items():
        assert column["encoding"] == "WKB"
        assert frame[name].crs == column["crs"]
        assert table.column(name).type == pa.binary()
        assert from_wkb(table.column(name).to_pylist()).tolist() == frame[name].tolist()


def test_all_null_string_categories(tmp_path: Path) -> None:
    frame = _places()
    frame["grade"] = pd.Categorical(
        [None] * len(frame), categories=["B", "A"], ordered=True
    )
    path = tmp_path / "categories.geoparquet"
    serializer = GeoParquetSerializer()
    serializer.write(frame, path)
    for result in (serializer.read(path), gpd.read_parquet(path)):
        pd.testing.assert_series_equal(result["grade"], frame["grade"])
        assert_geodataframe_equal(result, frame)


@pytest.mark.parametrize(
    "index", [pd.RangeIndex(5, 11, 2), pd.Index([5, 3, 3], name="row")]
)
def test_physical_index_and_compression(tmp_path: Path, index: pd.Index) -> None:
    frame = _places()
    frame.index = index
    path = tmp_path / "data.geoparquet"
    GeoParquetSerializer().write(frame, path)
    assert pq.read_schema(path).names == list(frame.columns)
    assert pq.read_metadata(path).row_group(0).column(1).compression == "SNAPPY"
    assert_geodataframe_equal(gpd.read_parquet(path), frame.reset_index(drop=True))

    GeoParquetSerializer(index=True, compression=None).write(frame, path)
    table = pq.read_table(path)
    field = index.name or "__index_level_0__"
    assert table.schema.names == [*frame.columns, field]
    assert table.column(field).to_pylist() == list(index)
    assert pq.read_metadata(path).row_group(0).column(1).compression == "UNCOMPRESSED"
    assert_geodataframe_equal(gpd.read_parquet(path), frame)


@pytest.mark.parametrize(
    "options",
    [
        {"index": None},
        {"geometry_encoding": "geoarrow"},
        {"geometry_encoding": "WKB"},
        {"compression": False},
        {"compression": "bz2"},
        {"engine": "fastparquet"},
    ],
)
def test_invalid_geoparquet_options(options: dict) -> None:
    with pytest.raises((TypeError, ValueError)):
        GeoParquetSerializer(**options)


@pytest.mark.parametrize("explicit", [None, "export/places.bin"])
def test_managed_geoparquet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, explicit: str | None
) -> None:
    manager = _manager(tmp_path)
    relative = explicit or _DEFAULT
    path = tmp_path / relative
    metadata = {"relative_path": explicit} if explicit else {}
    frame = _places()
    path_type = dg.DagsterType(
        type_check_fn=lambda _context, value: isinstance(value, Path),
        name="GeoParquetPath",
        typing_type=Path,
    )
    frame_type = dg.DagsterType(
        type_check_fn=lambda _context, value: isinstance(value, gpd.GeoDataFrame),
        name="GeoParquetFrame",
        typing_type=gpd.GeoDataFrame,
    )
    with dg.build_output_context(
        asset_key=_KEY, definition_metadata=metadata
    ) as output:
        with monkeypatch.context() as patch:
            fail = Mock(side_effect=AssertionError("unexpected decode"))
            patch.setattr(gpd, "read_parquet", fail)
            patch.setattr(pq, "read_table", fail)
            manager.handle_output(output, frame)
            assert output.get_logged_metadata() == {
                "relative_path": dg.MetadataValue.text(relative),
                "format": dg.MetadataValue.text("geoparquet"),
                "size_bytes": dg.MetadataValue.int(path.stat().st_size),
                "row_count": dg.MetadataValue.int(len(frame)),
                "geometry_column": dg.MetadataValue.text("location"),
            }
            with dg.build_input_context(
                asset_key=_KEY, upstream_output=output, dagster_type=path_type
            ) as context:
                assert manager.load_input(context) == path
        with dg.build_input_context(
            asset_key=_KEY, upstream_output=output, dagster_type=frame_type
        ) as context:
            result = manager.load_input(context)
            assert isinstance(result, gpd.GeoDataFrame)
            assert_geodataframe_equal(result, frame)


@pytest.mark.parametrize("value", [pd.DataFrame(), gpd.GeoDataFrame(), object()])
def test_reject_non_spatial_output(tmp_path: Path, value: object) -> None:
    with dg.build_output_context(asset_key=_KEY) as output:
        with pytest.raises(TypeError, match="GeoDataFrame"):
            _manager(tmp_path).handle_output(output, value)
        assert not output.get_logged_metadata()
    assert not (tmp_path / _DEFAULT).exists()


@pytest.mark.parametrize(
    "fault",
    ["empty", "footer", "schema", "rows", "missing", "primary", "crs", "encoding"],
)
def test_reject_bad_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    target = tmp_path / _DEFAULT
    target.parent.mkdir()
    previous = _places().iloc[:1]
    previous.to_parquet(target, index=False)
    original = target.read_bytes()
    write = pq.write_table

    def corrupt(table: pa.Table, path: Path, **kwargs: object) -> None:
        if fault == "empty":
            path.write_bytes(b"")
            return
        if fault == "footer":
            path.write_bytes(b"PAR1corrupt")
            return
        if fault == "schema":
            table = table.drop_columns(["code"])
        elif fault == "rows":
            table = table.slice(1)
        else:
            metadata = table.schema.metadata
            geo = json.loads(metadata.pop(b"geo"))
            if fault == "primary":
                geo["primary_column"] = "alternate"
            elif fault == "crs":
                geo["columns"]["alternate"]["crs"] = geo["columns"]["location"]["crs"]
            elif fault == "encoding":
                geo["columns"]["location"]["encoding"] = "point"
            if fault != "missing":
                metadata[b"geo"] = json.dumps(geo).encode()
            table = table.replace_schema_metadata(metadata)
        write(table, path, **kwargs)

    monkeypatch.setattr(pq, "write_table", corrupt)
    with dg.build_output_context(asset_key=_KEY) as output:
        with pytest.raises(ValueError, match=r"write.*places"):
            _manager(tmp_path).handle_output(output, _places())
        assert not output.get_logged_metadata()
    assert list(target.parent.iterdir()) == [target]
    assert target.read_bytes() == original
    assert_geodataframe_equal(gpd.read_parquet(target), previous)

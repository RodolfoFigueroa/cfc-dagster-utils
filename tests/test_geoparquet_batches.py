import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, Mock, call
from weakref import WeakValueDictionary

import dagster as dg
import geopandas as gpd
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from geopandas.testing import assert_geodataframe_equal
from shapely import LineString, Point, from_wkb

from cfc_dagster_utils.frames import FrameBatches
from cfc_dagster_utils.managers.file import FileIOManager
from cfc_dagster_utils.serializers.parquet import GeoParquetSerializer
from cfc_dagster_utils.storage import LocalFileStorageResource
from tests.fake_azure import FakeAzure

_KEY = dg.AssetKey("features")
_FILE = "features.geoparquet"


def _features() -> gpd.GeoDataFrame:
    point = Point(1, 2)
    line = LineString([(30, 40), (50, 60)])
    return gpd.GeoDataFrame(
        {
            "id": pd.Series([None, 1, 2, 1], dtype="Int64"),
            "alternate": gpd.GeoSeries([None, line, point, line], crs=3857),
            "shape": gpd.GeoSeries([None, point, line, point], crs=6372),
        },
        geometry="shape",
    )


def _reader(*frames: pd.DataFrame) -> MagicMock:
    reader = MagicMock()
    reader.__iter__.side_effect = lambda: reader
    reader.__next__.side_effect = frames
    return reader


@pytest.mark.parametrize("count", [0, 1, 4])
def test_spatial_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    live: WeakValueDictionary[int, gpd.GeoDataFrame] = WeakValueDictionary()
    events = []

    def produce() -> Iterator[gpd.GeoDataFrame]:
        events.append("open")
        try:
            yield _features().iloc[:0]
            for i in range(count):
                batch = _features().iloc[[i]]
                live[i] = batch
                assert len(live) == 1
                yield batch
        finally:
            events.append("closed")

    manager = FileIOManager(
        file_storage_resource=LocalFileStorageResource(root_directory=tmp_path),
        serializer=GeoParquetSerializer(),
    )
    path = tmp_path / _FILE
    with (
        dg.build_output_context(asset_key=_KEY) as output,
        monkeypatch.context() as patch,
    ):
        fail = Mock(side_effect=AssertionError("unexpected full read or concat"))
        patch.setattr(gpd, "read_parquet", fail)
        patch.setattr(pq, "read_table", fail)
        patch.setattr(pd, "concat", fail)
        manager.handle_output(output, FrameBatches(produce))
        assert events == ["open", "closed"]
        assert not live
        assert output.get_logged_metadata() == {
            "relative_path": dg.MetadataValue.text(_FILE),
            "size_bytes": dg.MetadataValue.int(path.stat().st_size),
            "format": dg.MetadataValue.text("geoparquet"),
            "row_count": dg.MetadataValue.int(count),
            "geometry_column": dg.MetadataValue.text("shape"),
        }
    expected = _features().iloc[:count]
    actual = gpd.read_parquet(path)
    assert_geodataframe_equal(actual, expected)
    assert actual.active_geometry_name == "shape"
    assert actual.crs == expected.crs
    _check_geometry_metadata(path, expected)


def test_null_then_populated_string_categories(tmp_path: Path) -> None:
    frame = _features()
    frame["grade"] = pd.Categorical(
        [None, "B", "A", "B"], categories=["B", "A", "C"], ordered=True
    )
    batches = FrameBatches(lambda: _reader(frame.iloc[:1], frame.iloc[1:]))
    path = tmp_path / _FILE
    GeoParquetSerializer().write(batches, path)
    result = gpd.read_parquet(path)
    pd.testing.assert_series_equal(result["grade"], frame["grade"])
    assert_geodataframe_equal(result, frame)


def test_reject_reordered_categories(tmp_path: Path) -> None:
    first = _features().iloc[1:3].copy()
    first["grade"] = pd.Categorical(["A", "B"], ordered=True)
    last = first.assign(grade=first["grade"].cat.reorder_categories(["B", "A"]))
    batches = FrameBatches(lambda: _reader(first, last))
    with pytest.raises(ValueError, match="batch 2 schema"):
        GeoParquetSerializer().write(batches, tmp_path / _FILE)


def _check_geometry_metadata(path: Path, expected: gpd.GeoDataFrame) -> None:
    reference = path.with_name("complete.geoparquet")
    expected.to_parquet(reference, index=False)
    normal = json.loads(pq.read_metadata(reference).metadata[b"geo"])
    table = pq.read_table(path)
    for name, column in normal["columns"].items():
        assert column["encoding"] == "WKB"
        assert expected[name].crs == column["crs"]
        assert (
            from_wkb(table.column(name).to_pylist()).tolist() == expected[name].tolist()
        )
        if expected[name].notna().any():
            assert column["geometry_types"]
            assert "bbox" in column
        column["geometry_types"] = []
        column.pop("bbox", None)
    assert json.loads(pq.read_metadata(path).metadata[b"geo"]) == normal
    assert json.loads(table.schema.metadata[b"geo"]) == normal


@pytest.mark.parametrize(
    "second",
    [pd.RangeIndex(9, 13, 2), pd.RangeIndex(5, 9, 2), pd.Index([3, 3], name="row")],
)
def test_populated_first_batch_and_index(tmp_path: Path, second: pd.Index) -> None:
    first = _features().iloc[[1, 1]]
    last = _features().iloc[[2, 0]]
    first.index = pd.RangeIndex(5, 9, 2, name=second.name)
    last.index = second
    value = FrameBatches(lambda: _reader(first, last))
    path = tmp_path / _FILE
    GeoParquetSerializer().write(value, path)
    assert pq.read_schema(path).names == list(first.columns)
    assert pq.read_metadata(path).row_group(1).column(1).compression == "SNAPPY"
    expected = pd.concat([first, last])
    assert_geodataframe_equal(gpd.read_parquet(path), expected.reset_index(drop=True))
    _check_geometry_metadata(path, expected)

    GeoParquetSerializer(index=True, compression=None).write(value, path)
    table = pq.read_table(path)
    field = second.name or "__index_level_0__"
    assert table.schema.names == [*first.columns, field]
    assert table.column(field).to_pylist() == [*first.index, *second]
    assert pq.read_metadata(path).row_group(1).column(1).compression == "UNCOMPRESSED"
    assert_geodataframe_equal(gpd.read_parquet(path), expected)


@pytest.mark.parametrize(
    ("last", "error", "message"),
    [
        (None, ValueError, "Empty stream"),
        (pd.DataFrame(_features()), TypeError, "GeoDataFrame"),
        (_features().rename(columns={"id": "code"}), ValueError, "schema"),
        (_features().iloc[:, ::-1], ValueError, "schema"),
        (_features().astype({"id": "Float64"}), ValueError, "schema"),
        (_features().set_geometry("alternate"), ValueError, "schema"),
        (_features().to_crs(4326), ValueError, "schema"),
        (
            _features().assign(alternate=_features()["alternate"].to_crs(4326)),
            ValueError,
            "schema",
        ),
        (_features().assign(alternate=None), ValueError, "schema"),
    ],
)
def test_invalid_stream_and_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    last: pd.DataFrame | None,
    error: type[Exception],
    message: str,
) -> None:
    azure = FakeAzure(monkeypatch)
    manager = FileIOManager(
        file_storage_resource=azure.storage(tmp_path),
        serializer=GeoParquetSerializer(),
    )
    previous = _features().iloc[:1]
    path = tmp_path / _FILE
    previous.to_parquet(path, index=False)
    azure.put(_FILE, path.read_bytes())
    failed = _reader() if last is None else _reader(_features(), previous, last)
    retry = _reader(previous, _features().iloc[1:])
    factory = Mock(side_effect=[failed, retry])
    value = FrameBatches(factory)
    with dg.build_output_context(asset_key=_KEY) as output:
        with pytest.raises(error, match=message):
            manager.handle_output(output, value)
        assert not output.get_logged_metadata()
    failed.close.assert_called_once_with()
    factory.assert_called_once_with()
    assert not azure.uploads
    assert_geodataframe_equal(
        gpd.read_parquet(pa.BufferReader(azure.get(_FILE))), previous
    )

    with dg.build_output_context(asset_key=_KEY) as output:
        manager.handle_output(output, value)
        assert output.get_logged_metadata()["geometry_column"] == dg.MetadataValue.text(
            "shape"
        )
    retry.close.assert_called_once_with()
    assert factory.call_args_list == [call(), call()]
    assert azure.uploads == [_FILE]
    assert_geodataframe_equal(
        gpd.read_parquet(pa.BufferReader(azure.get(_FILE))), _features()
    )
    azure.assert_closed()


@pytest.mark.parametrize("fault", ["rows", "schema", "geometry metadata"])
def test_reject_corrupt_footer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    path = tmp_path / _FILE
    previous = _features().iloc[:1]
    previous.to_parquet(path, index=False)
    other = _features()
    if fault == "rows":
        other = previous
    elif fault == "schema":
        other = other.drop(columns=["id"])
    # A complete frame has observed types and bounds, invalid for a batch file.
    other_path = tmp_path / "other.geoparquet"
    other.to_parquet(other_path, index=False)
    footer = pq.read_metadata(other_path)
    manager = FileIOManager(
        file_storage_resource=LocalFileStorageResource(root_directory=tmp_path),
        serializer=GeoParquetSerializer(),
    )
    reader = _reader(previous, _features().iloc[1:])
    with (
        monkeypatch.context() as patch,
        dg.build_output_context(asset_key=_KEY) as output,
    ):
        patch.setattr(pq, "read_metadata", Mock(return_value=footer))
        with pytest.raises(ValueError, match=fault):
            manager.handle_output(output, FrameBatches(lambda: reader))
        assert not output.get_logged_metadata()
    reader.close.assert_called_once_with()
    assert set(tmp_path.iterdir()) == {path, other_path}
    assert_geodataframe_equal(gpd.read_parquet(path), previous)

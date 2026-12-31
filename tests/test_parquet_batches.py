from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, Mock, call
from weakref import WeakValueDictionary

import dagster as dg
import geopandas as gpd
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cfc_dagster_utils.frames import FrameBatches
from cfc_dagster_utils.managers.file import FileIOManager
from cfc_dagster_utils.serializers.parquet import (
    GeoParquetSerializer,
    ParquetSerializer,
)
from cfc_dagster_utils.storage import LocalFileStorageResource

_KEY = dg.AssetKey("rows")
_FILE = "rows.parquet"


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "code": pd.Series(["02", None, "02"], dtype="string"),
            "count": pd.Series([1, None, 1], dtype="Int64"),
            "rate": pd.Series([None] * 3, dtype="Float32"),
        }
    )


def _reader(*frames: object) -> MagicMock:
    reader = MagicMock()
    reader.__iter__.side_effect = lambda: reader
    reader.__next__.side_effect = frames
    return reader


def _manager(root: Path) -> FileIOManager:
    return FileIOManager(
        file_storage_resource=LocalFileStorageResource(root_directory=root),
        serializer=ParquetSerializer(),
    )


@pytest.mark.parametrize("count", [0, 3, 150])
def test_one_pass_and_complete_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    live: WeakValueDictionary[int, pd.DataFrame] = WeakValueDictionary()
    events = []

    def produce() -> Iterator[pd.DataFrame]:
        events.append("open")
        try:
            yield _frame().iloc[:0]
            for i in range(count):
                frame = _frame()
                frame["count"] += i
                live[i] = frame
                assert len(live) == 1
                yield frame
        finally:
            events.append("closed")

    manager = _manager(tmp_path)
    path = tmp_path / _FILE
    with dg.build_output_context(asset_key=_KEY) as output:
        with monkeypatch.context() as patch:
            fail = Mock(side_effect=AssertionError("unexpected concat or decode"))
            patch.setattr(pd, "concat", fail)
            patch.setattr(pd, "read_parquet", fail)
            patch.setattr(pq, "read_table", fail)
            manager.handle_output(output, FrameBatches(produce))
            assert events == ["open", "closed"]
            assert not live
            assert list(tmp_path.iterdir()) == [path]
            assert output.get_logged_metadata() == {
                "relative_path": dg.MetadataValue.text(_FILE),
                "size_bytes": dg.MetadataValue.int(path.stat().st_size),
                "format": dg.MetadataValue.text("parquet"),
                "row_count": dg.MetadataValue.int(count * 3),
            }
            path_type = dg.DagsterType(
                type_check_fn=lambda _context, value: isinstance(value, Path),
                name="BatchPath",
                typing_type=Path,
            )
            with dg.build_input_context(
                asset_key=_KEY, upstream_output=output, dagster_type=path_type
            ) as context:
                assert manager.load_input(context) == path

        frame_type = dg.DagsterType(
            type_check_fn=lambda _context, value: isinstance(value, pd.DataFrame),
            name="BatchFrame",
            typing_type=pd.DataFrame,
        )
        with dg.build_input_context(
            asset_key=_KEY, upstream_output=output, dagster_type=frame_type
        ) as context:
            actual = manager.load_input(context)
    assert isinstance(actual, pd.DataFrame)
    expected = _frame().iloc[[0, 1, 2] * count].reset_index(drop=True)
    expected["count"] += (
        pd.Series(range(count), dtype="Int64").repeat(3).reset_index(drop=True)
    )
    whole = tmp_path / "whole.parquet"
    ParquetSerializer().write(expected, whole)
    pd.testing.assert_frame_equal(actual, pd.read_parquet(whole))
    pd.testing.assert_frame_equal(pq.read_table(path).to_pandas(), expected)


@pytest.mark.parametrize(
    "second",
    [
        pd.RangeIndex(11, 17, 2),
        pd.RangeIndex(5, 11, 2),
        pd.Index([4, 3, 3], name="row"),
    ],
)
def test_indexes_and_compression(tmp_path: Path, second: pd.Index) -> None:
    first = pd.RangeIndex(5, 11, 2, name=second.name)
    a, b = _frame(), _frame()
    a.index, b.index = first, second
    batches = FrameBatches(lambda: _reader(a, b))
    path = tmp_path / _FILE
    ParquetSerializer().write(batches, path)
    assert pq.read_schema(path).names == list(a.columns)
    assert pq.read_metadata(path).row_group(1).column(0).compression == "SNAPPY"

    ParquetSerializer(index=True, compression=None).write(batches, path)
    table = pq.read_table(path)
    field = second.name or "__index_level_0__"
    assert table.schema.names == [*a.columns, field]
    assert table.column(field).to_pylist() == [*first, *second]
    assert pq.read_metadata(path).row_group(1).column(0).compression == "UNCOMPRESSED"
    pd.testing.assert_frame_equal(table.to_pandas(), pd.concat([a, b]))


def test_compatible_null_columns(tmp_path: Path) -> None:
    frame = _frame()
    missing = frame.iloc[[1]].copy()
    missing["code"] = None
    batches = FrameBatches(lambda: _reader(frame.iloc[:0], frame, missing))
    path = tmp_path / _FILE
    ParquetSerializer().write(batches, path)
    pd.testing.assert_frame_equal(
        pd.read_parquet(path), frame.iloc[[0, 1, 2, 1]].reset_index(drop=True)
    )


@pytest.mark.parametrize("spatial", [False, True])
@pytest.mark.parametrize(
    ("plain", "nullable", "value"),
    [
        ("int64", "Int64", 2**53 + 1),
        ("uint64", "UInt64", 2**63 + 1),
        ("int64", "int64[pyarrow]", -(2**53 + 1)),
    ],
)
def test_inferred_null_requires_nullable_integer(
    tmp_path: Path, plain: str, nullable: str, value: int, *, spatial: bool
) -> None:
    serializer = GeoParquetSerializer() if spatial else ParquetSerializer()
    manager = FileIOManager(
        file_storage_resource=LocalFileStorageResource(root_directory=tmp_path),
        serializer=serializer,
    )
    path = tmp_path / ("rows" + serializer.default_extension)
    path.write_bytes(b"previous")

    def batch(number: int | None, dtype: str) -> pd.DataFrame:
        frame = pd.DataFrame({"id": pd.Series([number], dtype=dtype)})
        if spatial:
            return gpd.GeoDataFrame(frame, geometry=[None], crs=6372)
        return frame

    missing = batch(None, "object")
    reader = _reader(batch(value, plain), missing)
    with (
        dg.build_output_context(asset_key=_KEY) as output,
        pytest.raises(ValueError, match=r"batch 2.*'id'.*nullable integer"),
    ):
        manager.handle_output(output, FrameBatches(lambda: reader))
    reader.close.assert_called_once_with()
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == b"previous"

    batches = FrameBatches(lambda: _reader(batch(value, nullable), missing))
    with dg.build_output_context(asset_key=_KEY) as output:
        manager.handle_output(output, batches)
    expected = pd.Series([value, None], dtype=nullable, name="id")
    pd.testing.assert_series_equal(serializer.read(path)["id"], expected)
    assert pq.read_table(path).column("id").to_pylist() == [value, None]


def test_string_categories_with_batch_local_attrs(tmp_path: Path) -> None:
    frame = pd.DataFrame({"code": pd.Categorical(["02", None, "01"], ordered=True)})
    first, second = frame.iloc[:1], frame.iloc[1:]
    first.attrs["note"] = 1
    second.attrs["note"] = 2
    path = tmp_path / _FILE
    ParquetSerializer().write(FrameBatches(lambda: _reader(first, second)), path)

    pd.testing.assert_frame_equal(pd.read_parquet(path), frame)
    assert not pq.read_schema(path).pandas_metadata["attributes"]
    assert first.attrs == {"note": 1}
    assert second.attrs == {"note": 2}


@pytest.mark.parametrize(
    ("categories", "ordered"),
    [(["B", "A"], True), (["A", "C"], True), (["A", "C"], False)],
)
@pytest.mark.parametrize("index_fields", [[], ["grade"], ["number", "grade"]])
def test_incompatible_categories(
    tmp_path: Path, categories: list[str], index_fields: list[str], *, ordered: bool
) -> None:
    def batch(labels: list[str]) -> pd.DataFrame:
        frame = pd.DataFrame(
            {
                "number": [1, 2],
                "grade": pd.Categorical(labels, categories=labels, ordered=ordered),
                "value": [3, 4],
            }
        )
        return frame.set_index(index_fields) if index_fields else frame

    first, second = batch(["A", "B"]), batch(categories)
    batches = FrameBatches(lambda: _reader(first, second))
    path = tmp_path / _FILE
    if index_fields:
        ParquetSerializer().write(batches, path)
        pd.testing.assert_frame_equal(
            pd.read_parquet(path), pd.concat([first, second], ignore_index=True)
        )
    with pytest.raises(ValueError, match="batch 2 schema"):
        ParquetSerializer(index=bool(index_fields)).write(batches, path)


def test_equivalent_unordered_categories_and_inferred_nulls(tmp_path: Path) -> None:
    first = pd.DataFrame({"grade": pd.Categorical(["A"], categories=["A", "B"])})
    second = pd.DataFrame({"grade": pd.Categorical(["B"], categories=["B", "A"])})
    missing = pd.DataFrame({"grade": [None]})
    path = tmp_path / _FILE
    ParquetSerializer().write(
        FrameBatches(lambda: _reader(first, missing, second)), path
    )
    expected = pd.DataFrame({"grade": pd.Categorical(["A", None, "B"])})
    pd.testing.assert_frame_equal(pd.read_parquet(path), expected)


@pytest.mark.parametrize(
    ("frames", "error", "message"),
    [
        ([], ValueError, "Empty stream"),
        ([_frame(), "bad"], TypeError, "DataFrame"),
        ([_frame(), _frame().rename(columns={"code": "id"})], ValueError, "schema"),
        ([_frame(), _frame().iloc[:, ::-1]], ValueError, "schema"),
        ([_frame(), _frame().astype({"count": "Float64"})], ValueError, "schema"),
        ([_frame(), _frame().assign(code=object())], pa.ArrowInvalid, "object"),
    ],
)
def test_bad_batch(
    tmp_path: Path, frames: list[object], error: type[Exception], message: str
) -> None:
    reader = _reader(*frames)
    with (
        dg.build_output_context(asset_key=_KEY) as output,
        pytest.raises(error, match=message),
    ):
        _manager(tmp_path).handle_output(output, FrameBatches(lambda: reader))
    reader.close.assert_called_once_with()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "fault", ["producer", "close", "writer", "footer", "schema", "rows"]
)
def test_failure_and_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    path = tmp_path / _FILE
    previous = _frame().iloc[:1]
    previous.to_parquet(path, index=False)
    manager = _manager(tmp_path)
    upload = Mock()

    @contextmanager
    def stage(storage: LocalFileStorageResource, location: str) -> Iterator[Path]:
        with storage.atomic_write(location) as candidate:
            yield candidate
            upload(candidate.read_bytes())

    monkeypatch.setattr("cfc_dagster_utils.managers.file.stage_file", stage)
    failed = _reader(_frame(), _frame())
    retry = _reader(_frame(), _frame())
    factory = Mock(side_effect=[failed, retry])
    value = FrameBatches(factory)
    error = OSError(fault)
    write = pq.ParquetWriter.write_table

    def write_batch(writer: pq.ParquetWriter, table: pa.Table) -> None:
        if failed.__next__.call_count > 1:
            raise error
        write(writer, table)

    with monkeypatch.context() as patch:
        if fault == "producer":
            failed.__next__.side_effect = [_frame(), _frame(), error]
        elif fault == "close":
            failed.close.side_effect = error
        elif fault == "writer":
            patch.setattr(pq.ParquetWriter, "write_table", write_batch)
        elif fault == "footer":
            patch.setattr(pq, "read_metadata", Mock(side_effect=error))
        else:
            other = previous if fault == "rows" else _frame().drop(columns=["code"])
            footer = pq.read_metadata(pa.BufferReader(other.to_parquet(index=False)))
            patch.setattr(pq, "read_metadata", Mock(return_value=footer))

        with dg.build_output_context(asset_key=_KEY) as output:
            with pytest.raises((OSError, ValueError), match=fault):
                manager.handle_output(output, value)
            assert not output.get_logged_metadata()
        factory.assert_called_once_with()
        failed.close.assert_called_once_with()
        upload.assert_not_called()
        assert list(tmp_path.iterdir()) == [path]

    pd.testing.assert_frame_equal(pd.read_parquet(path), previous)
    with dg.build_output_context(asset_key=_KEY) as output:
        manager.handle_output(output, value)
        assert output.get_logged_metadata()["row_count"] == dg.MetadataValue.int(6)
    upload.assert_called_once_with(path.read_bytes())
    assert factory.call_args_list == [call(), call()]
    retry.close.assert_called_once_with()
    assert list(tmp_path.iterdir()) == [path]

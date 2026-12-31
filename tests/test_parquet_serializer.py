from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import Mock

import dagster as dg
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cfc_dagster_utils.managers.file import FileIOManager
from cfc_dagster_utils.serializers.parquet import ParquetSerializer
from cfc_dagster_utils.storage import LocalFileStorageResource

if TYPE_CHECKING:
    from cfc_dagster_utils.serializers import FileSerializer

_KEY = dg.AssetKey(["census", "population"])
_DEFAULT = "census/population.parquet"


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "state": pd.Series(["02", "01", "02"], dtype="string"),
            "population": pd.Series([12, None, 12], dtype="Int64"),
            "rate": pd.Series([None] * 3, dtype="Float32"),
        }
    )


def _manager(root: Path) -> FileIOManager:
    return FileIOManager(
        file_storage_resource=LocalFileStorageResource(root_directory=root),
        serializer=ParquetSerializer(),
    )


@pytest.mark.parametrize("frame", [_frame(), _frame().iloc[:0]], ids=["rows", "empty"])
def test_parquet_round_trip(tmp_path: Path, frame: pd.DataFrame) -> None:
    serializer: FileSerializer[pd.DataFrame, pd.DataFrame] = ParquetSerializer()
    assert serializer.default_extension == ".parquet"
    path = tmp_path / "data"
    serializer.write(frame, path)
    pd.testing.assert_frame_equal(serializer.read(path), frame)
    pd.testing.assert_frame_equal(pq.read_table(path).to_pandas(), frame)


def test_string_categories_round_trip(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "code": pd.Series(["02", "01"], dtype="category"),
            "grade": pd.Series(
                [None, None], dtype=pd.CategoricalDtype(["A", "B"], ordered=True)
            ),
        }
    )
    path = tmp_path / "categories.parquet"
    serializer = ParquetSerializer()
    serializer.write(frame, path)
    pd.testing.assert_frame_equal(serializer.read(path), frame)
    pd.testing.assert_frame_equal(pq.read_table(path).to_pandas(), frame)


def test_reject_changed_category_ordering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = pd.DataFrame({"code": pd.Series(["02", "01"], dtype="category")})
    write = pq.write_table

    def corrupt(table: pa.Table, path: Path, **kwargs: object) -> None:
        ordered = pa.dictionary(pa.int8(), pa.string(), ordered=True)
        changed = table.set_column(0, "code", table.column(0).cast(ordered))
        write(changed, path, **kwargs)

    monkeypatch.setattr(pq, "write_table", corrupt)
    with pytest.raises(ValueError, match="footer schema"):
        ParquetSerializer().write(frame, tmp_path / "categories.parquet")


@pytest.mark.parametrize(
    "index", [pd.RangeIndex(5, 11, 2), pd.Index([5, 3, 3], name="row")]
)
def test_physical_columns_and_compression(tmp_path: Path, index: pd.Index) -> None:
    frame = _frame()
    frame.index = index
    path = tmp_path / "data.parquet"
    default = ParquetSerializer()
    default.write(frame, path)
    assert pq.read_schema(path).names == list(frame.columns)
    assert pq.read_metadata(path).row_group(0).column(0).compression == "SNAPPY"
    pd.testing.assert_frame_equal(default.read(path), frame.reset_index(drop=True))

    indexed = ParquetSerializer(index=True, compression=None)
    indexed.write(frame, path)
    table = pq.read_table(path)
    field = index.name or "__index_level_0__"
    assert table.schema.names == [*frame.columns, field]
    assert table.column(field).to_pylist() == list(index)
    assert pq.read_metadata(path).row_group(0).column(0).compression == "UNCOMPRESSED"
    pd.testing.assert_frame_equal(indexed.read(path), frame)


@pytest.mark.parametrize(
    "options",
    [
        {"index": None},
        {"index": 1},
        {"compression": False},
        {"compression": "bz2"},
        {"compression": {"state": "snappy"}},
        {"engine": "fastparquet"},
    ],
)
def test_invalid_parquet_configuration(options: dict) -> None:
    with pytest.raises((TypeError, ValueError)):
        ParquetSerializer(**options)


@pytest.mark.parametrize("explicit", [None, "export/rows.bin"])
def test_managed_parquet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, explicit: str | None
) -> None:
    manager = _manager(tmp_path)
    relative = explicit or _DEFAULT
    path = tmp_path / relative
    metadata = {"relative_path": explicit} if explicit else {}
    frame = _frame()
    path_type = dg.DagsterType(
        type_check_fn=lambda _context, value: isinstance(value, Path),
        name="CheckedParquetPath",
        typing_type=Path,
    )
    frame_type = dg.DagsterType(
        type_check_fn=lambda _context, value: isinstance(value, pd.DataFrame),
        name="ParquetFrame",
        typing_type=pd.DataFrame,
    )
    with dg.build_output_context(
        asset_key=_KEY, definition_metadata=metadata
    ) as output:
        with monkeypatch.context() as patch:
            fail = Mock(side_effect=AssertionError("unexpected decode"))
            patch.setattr(pd, "read_parquet", fail)
            patch.setattr(pq, "read_table", fail)
            manager.handle_output(output, frame)
            assert output.get_logged_metadata() == {
                "relative_path": dg.MetadataValue.text(relative),
                "format": dg.MetadataValue.text("parquet"),
                "size_bytes": dg.MetadataValue.int(path.stat().st_size),
                "row_count": dg.MetadataValue.int(len(frame)),
            }
            with dg.build_input_context(
                asset_key=_KEY, upstream_output=output, dagster_type=path_type
            ) as context:
                assert manager.load_input(context) == path
        with dg.build_input_context(
            asset_key=_KEY, upstream_output=output, dagster_type=frame_type
        ) as context:
            actual = manager.load_input(context)
            assert isinstance(actual, pd.DataFrame)
            pd.testing.assert_frame_equal(actual, frame)


def test_reject_non_dataframe(tmp_path: Path) -> None:
    with dg.build_output_context(asset_key=_KEY) as output:
        with pytest.raises(TypeError, match="DataFrame"):
            _manager(tmp_path).handle_output(output, pd.Series([1]))
        assert not output.get_logged_metadata()
    assert not (tmp_path / _DEFAULT).exists()


@pytest.mark.parametrize("fault", ["empty", "unreadable", "schema", "dtype", "rows"])
def test_reject_bad_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    target = tmp_path / _DEFAULT
    target.parent.mkdir()
    previous = _frame().iloc[:1]
    previous.to_parquet(target, index=False)
    original = target.read_bytes()
    write = pq.write_table

    def corrupt(table: pa.Table, path: Path, **kwargs: object) -> None:
        if fault == "empty":
            path.write_bytes(b"")
        elif fault == "unreadable":
            path.write_bytes(b"PAR1corrupt")
        elif fault == "schema":
            write(table.select(["rate", "state", "population"]), path, **kwargs)
        elif fault == "dtype":
            write(table.replace_schema_metadata(None), path, **kwargs)
        else:
            write(table.slice(1), path, **kwargs)

    monkeypatch.setattr(pq, "write_table", corrupt)
    with dg.build_output_context(asset_key=_KEY) as output:
        with pytest.raises(ValueError, match=r"write.*population"):
            _manager(tmp_path).handle_output(output, _frame())
        assert not output.get_logged_metadata()
    assert list(target.parent.iterdir()) == [target]
    assert target.read_bytes() == original
    pd.testing.assert_frame_equal(pd.read_parquet(target), previous)

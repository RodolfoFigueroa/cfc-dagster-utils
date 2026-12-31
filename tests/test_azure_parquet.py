from collections.abc import Iterator
from pathlib import Path

import dagster as dg
import geopandas as gpd
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from geopandas.testing import assert_geodataframe_equal
from shapely import Point

from cfc_dagster_utils.frames import FrameBatches
from cfc_dagster_utils.managers.file import FileIOManager
from cfc_dagster_utils.serializers.parquet import (
    GeoParquetSerializer,
    ParquetSerializer,
)
from cfc_dagster_utils.storage import LocalFileStorageResource
from tests.fake_azure import FakeAzure


def _frame(*, spatial: bool) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "code": pd.Series(["02", None, "02"], dtype="string"),
            "count": pd.Series([9, None, 9], dtype="Int64"),
            "rate": pd.Series([None] * 3, dtype="Float32"),
        }
    )
    if spatial:
        frame["shape"] = gpd.GeoSeries([Point(10, 20), None, Point(10, 20)], crs=6372)
        frame = gpd.GeoDataFrame(frame, geometry="shape")
    frame.index = pd.Index([9, 1, 9], name="row")
    return frame


def _read(manager: FileIOManager, key: str) -> object:
    frame_type = dg.DagsterType(
        type_check_fn=lambda _context, value: isinstance(value, pd.DataFrame),
        name="RetainedFrame",
        typing_type=pd.DataFrame,
    )
    with dg.build_input_context(asset_key=key, dagster_type=frame_type) as context:
        return manager.load_input(context)


@pytest.mark.parametrize("spatial", [False, True])
@pytest.mark.parametrize("count", [0, 3])
def test_reacquire_whole_and_streamed_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, spatial: bool, count: int
) -> None:
    azure = FakeAzure(monkeypatch)
    serializer = (
        GeoParquetSerializer(index=True) if spatial else ParquetSerializer(index=True)
    )
    writer = FileIOManager(
        file_storage_resource=azure.storage(tmp_path / "writer"), serializer=serializer
    )
    reader = FileIOManager(
        file_storage_resource=azure.storage(tmp_path / "reader"), serializer=serializer
    )
    expected = _frame(spatial=spatial).iloc[:count]

    def batches() -> Iterator[pd.DataFrame]:
        yield expected.iloc[:1]
        yield expected.iloc[1:]

    schemas = []
    for key, value in (("whole", expected), ("streamed", FrameBatches(batches))):
        name = key + serializer.default_extension
        with dg.build_output_context(asset_key=key) as output:
            writer.handle_output(output, value)
            assert output.get_logged_metadata()["row_count"] == dg.MetadataValue.int(
                count
            )
        data = pa.BufferReader(azure.get(name))
        footer = pq.read_metadata(data)
        schemas.append(footer.schema.to_arrow_schema())
        assert footer.row_group(0).column(0).compression == "SNAPPY"
        result = _read(reader, key)
        if spatial:
            assert_geodataframe_equal(result, expected)
            assert_geodataframe_equal(gpd.read_parquet(data), expected)
        else:
            pd.testing.assert_frame_equal(result, expected)
            pd.testing.assert_frame_equal(pq.read_table(data).to_pandas(), expected)
    assert schemas[0].equals(schemas[1])
    assert schemas[0].names == [*expected.columns, "row"]
    assert (
        azure.uploads
        == azure.downloads
        == [
            "whole" + serializer.default_extension,
            "streamed" + serializer.default_extension,
        ]
    )
    azure.assert_closed()


@pytest.mark.parametrize("remote", [False, True])
def test_other_destination_can_commit_during_failed_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, remote: bool
) -> None:
    azure = FakeAzure(monkeypatch)
    storage = (
        azure.storage(tmp_path)
        if remote
        else LocalFileStorageResource(root_directory=tmp_path)
    )
    manager = FileIOManager(
        file_storage_resource=storage, serializer=ParquetSerializer(index=True)
    )
    frame = _frame(spatial=False)
    previous = frame.iloc[:1]
    with dg.build_output_context(asset_key="first") as original:
        manager.handle_output(original, previous)

    def interrupted() -> Iterator[pd.DataFrame]:
        yield frame
        with dg.build_output_context(asset_key="second") as independent:
            manager.handle_output(independent, frame)
        msg = "producer failed"
        raise OSError(msg)

    with dg.build_output_context(asset_key="first") as failed:
        with pytest.raises(OSError, match="producer failed"):
            manager.handle_output(failed, FrameBatches(interrupted))
        assert not failed.get_logged_metadata()
    pd.testing.assert_frame_equal(_read(manager, "first"), previous)
    pd.testing.assert_frame_equal(_read(manager, "second"), frame)
    assert azure.uploads == (["first.parquet", "second.parquet"] if remote else [])
    azure.assert_closed()

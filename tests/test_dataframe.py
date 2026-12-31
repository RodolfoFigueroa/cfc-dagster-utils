from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import Mock

import dagster as dg
import pandas as pd
import pytest

from cfc_dagster_utils.managers.file import FileIOManager
from cfc_dagster_utils.serializers.csv import CSVSerializer
from cfc_dagster_utils.storage import LocalFileStorageResource

if TYPE_CHECKING:
    from cfc_dagster_utils.serializers import FileSerializer


def test_default_csv(tmp_path: Path) -> None:
    serializer = CSVSerializer()
    assert serializer.delimiter == ","
    assert serializer.encoding == "utf-8"
    assert serializer.dtype is None
    assert serializer.index is False
    assert serializer.index_col is None
    assert serializer.default_extension == ".csv"
    codec: FileSerializer[pd.DataFrame, pd.DataFrame] = serializer
    path = tmp_path / "states.csv"
    frame = pd.DataFrame({"name": ["México"], "count": [1]}, index=[7])
    codec.write(frame, path)
    assert path.read_text(encoding="utf-8") == "name,count\nMéxico,1\n"
    pd.testing.assert_frame_equal(codec.read(path), frame.reset_index(drop=True))


@pytest.mark.parametrize(
    ("index", "index_col"), [(False, 0), (True, None), (True, "state_code"), (True, 0)]
)
def test_independent_index_options(
    tmp_path: Path, *, index: bool, index_col: str | int | None
) -> None:
    path = tmp_path / "states.csv"
    frame = pd.DataFrame(
        {"code": [2], "count": [3]}, index=pd.Index([9], name="state_code")
    )
    serializer = CSVSerializer(index=index, index_col=index_col)
    serializer.write(frame, path)
    written = frame.reset_index(drop=not index)
    pd.testing.assert_frame_equal(pd.read_csv(path), written)
    expected = written
    if index_col is not None:
        expected = written.set_index("state_code" if index else "code")
    pd.testing.assert_frame_equal(serializer.read(path), expected)


@pytest.mark.parametrize(
    "options",
    [
        {"sep": "|"},
        {"delimiter": "||"},
        {"delimiter": "\n"},
        {"encoding": "wrong-codec"},
        {"encoding": None},
        {"index": 1},
        {"index_col": True},
        {"index_col": -1},
        {"dtype": []},
        {"dtype": {"code": "invalid"}},
        {"dtype": "datetime64[ns]"},
    ],
)
def test_invalid_csv_configuration(options: dict) -> None:
    with pytest.raises((TypeError, ValueError)):
        CSVSerializer(**options)


def test_shared_storage_and_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage = LocalFileStorageResource(root_directory=tmp_path)
    frame = pd.DataFrame({"state_code": ["02"], "région;name": ["México"]})
    custom = CSVSerializer(
        encoding="latin-1", delimiter=";", dtype={"state_code": "string"}
    )
    for key, serializer, metadata, contents in [
        ("default", CSVSerializer(), {}, "state_code,région;name\n02,México\n"),
        (
            "custom",
            custom,
            {"relative_path": "export.gz"},
            'state_code;"région;name"\n02;México\n',
        ),
    ]:
        manager = FileIOManager(file_storage_resource=storage, serializer=serializer)
        path = tmp_path / metadata.get("relative_path", "default.csv")
        with (
            dg.build_output_context(
                asset_key=dg.AssetKey(key), definition_metadata=metadata
            ) as context,
            monkeypatch.context() as patch,
        ):
            patch.setattr(
                pd, "read_csv", Mock(side_effect=AssertionError("full decode"))
            )
            manager.handle_output(context, frame)
            assert context.get_logged_metadata() == {
                "relative_path": dg.MetadataValue.text(path.name),
                "format": dg.MetadataValue.text("csv"),
                "size_bytes": dg.MetadataValue.int(path.stat().st_size),
                "row_count": dg.MetadataValue.int(1),
            }
        assert path.read_text(encoding=serializer.encoding) == contents
    pd.testing.assert_frame_equal(
        custom.read(tmp_path / "export.gz"), frame.astype({"state_code": "string"})
    )


def test_dataframe_asset_can_be_loaded_as_dataframe_and_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = pd.DataFrame({"value": [1, 2]})
    decode = Mock(wraps=pd.read_csv)
    monkeypatch.setattr(pd, "read_csv", decode)

    @dg.asset(io_manager_key="dataframe_files")
    def source_dataframe() -> pd.DataFrame:
        return expected

    @dg.asset
    def dataframe_consumer(source_dataframe: pd.DataFrame) -> int:
        pd.testing.assert_frame_equal(source_dataframe, expected)
        return len(source_dataframe)

    @dg.asset
    def path_consumer(source_dataframe: Path) -> str:
        assert source_dataframe == tmp_path / "source_dataframe.csv"
        assert source_dataframe.is_file()
        return str(source_dataframe)

    manager = FileIOManager(
        file_storage_resource=LocalFileStorageResource(root_directory=tmp_path),
        serializer=CSVSerializer(),
    )
    result = dg.materialize(
        [source_dataframe, dataframe_consumer, path_consumer],
        resources={"dataframe_files": manager, "io_manager": dg.mem_io_manager},
    )
    assert result.success
    decode.assert_called_once()


def test_csv_rejects_non_dataframe(tmp_path: Path) -> None:
    manager = FileIOManager(
        file_storage_resource=LocalFileStorageResource(root_directory=tmp_path),
        serializer=CSVSerializer(),
    )
    with dg.build_output_context(asset_key=dg.AssetKey("states")) as context:
        with pytest.raises(TypeError, match="DataFrame"):
            manager.handle_output(context, pd.Series([1]))
        assert not context.get_logged_metadata()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "candidate", [b"", b"state;wrong\n", b"code\n", b"state,code\n", b"\xff\n"]
)
def test_failed_candidate_preserves_previous_csv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, candidate: bytes
) -> None:
    target = tmp_path / "states.csv"
    target.write_bytes(b"state;code\nold;01\n")
    manager = FileIOManager(
        file_storage_resource=LocalFileStorageResource(root_directory=tmp_path),
        serializer=CSVSerializer(index=True, delimiter=";"),
    )
    frame = pd.DataFrame({"code": ["02"]}, index=pd.Index(["new"], name="state"))
    monkeypatch.setattr(
        pd.DataFrame,
        "to_csv",
        Mock(side_effect=lambda path, **_: path.write_bytes(candidate)),
    )
    with dg.build_output_context(asset_key=dg.AssetKey("states")) as context:
        with pytest.raises(ValueError, match=r"write.*states"):
            manager.handle_output(context, frame)
        assert not context.get_logged_metadata()
    assert target.read_bytes() == b"state;code\nold;01\n"
    assert list(tmp_path.iterdir()) == [target]

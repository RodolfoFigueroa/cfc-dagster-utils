from pathlib import Path
from typing import TYPE_CHECKING, Literal
from unittest.mock import Mock

import dagster as dg
import pytest
import xarray as xr

from cfc_dagster_utils.managers.file import FileIOManager
from cfc_dagster_utils.serializers.xarray import NetCDFSerializer
from cfc_dagster_utils.storage import LocalFileStorageResource

if TYPE_CHECKING:
    from cfc_dagster_utils.serializers import FileSerializer

_KEY = dg.AssetKey(["weather", "temperature"])
_DEFAULT = "weather/temperature.nc"


def _array() -> xr.DataArray:
    return xr.DataArray(
        [[15.25, 18.5], [17.0, 19.75]],
        name="temperature",
        dims=("latitude", "longitude"),
        coords={"latitude": [21, 22], "longitude": [-100, -99]},
        attrs={"units": "degC"},
    ).astype("float32")


def _manager(root: Path) -> FileIOManager:
    return FileIOManager(
        file_storage_resource=LocalFileStorageResource(root_directory=root),
        serializer=NetCDFSerializer(),
    )


@pytest.fixture
def closed_candidates(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    closed: list[Path] = []
    close = xr.Dataset.close

    def track_close(dataset: xr.Dataset) -> None:
        path = Path(dataset.encoding["source"])
        close(dataset)
        assert path.exists()
        closed.append(path)

    monkeypatch.setattr(xr.Dataset, "close", track_close)
    return closed


def test_netcdf_round_trip(tmp_path: Path) -> None:
    serializer: FileSerializer[xr.DataArray, xr.DataArray] = NetCDFSerializer()
    assert serializer.default_extension == ".nc"
    path = tmp_path / "temperature.nc"
    data = _array()
    serializer.write(data, path)
    result = serializer.read(path)
    assert isinstance(result, xr.DataArray)
    assert result.dtype == data.dtype
    xr.testing.assert_identical(result, data)
    xr.testing.assert_identical(xr.load_dataarray(path), data)


def test_no_serializer_options() -> None:
    options = {"engine": "scipy"}
    with pytest.raises(TypeError):
        NetCDFSerializer(**options)


@pytest.mark.parametrize("value", [_array().to_dataset(), [1, 2], object()])
def test_reject_non_dataarray(tmp_path: Path, value: object) -> None:
    with dg.build_output_context(asset_key=_KEY) as output:
        with pytest.raises(TypeError, match="DataArray"):
            _manager(tmp_path).handle_output(output, value)
        assert not output.get_logged_metadata()
    assert not (tmp_path / _DEFAULT).exists()


@pytest.mark.parametrize("explicit", [None, "archive/data.bin"])
def test_managed_netcdf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    explicit: str | None,
    closed_candidates: list[Path],
) -> None:
    data = _array()
    relative = explicit or _DEFAULT
    path = tmp_path / relative
    metadata = {"relative_path": explicit} if explicit else {}
    path_type = dg.DagsterType(
        type_check_fn=lambda _context, value: isinstance(value, Path),
        name="CheckedNetCDFPath",
        typing_type=Path,
    )
    array_type = dg.DagsterType(
        type_check_fn=lambda _context, value: isinstance(value, xr.DataArray),
        name="NetCDFDataArray",
        typing_type=xr.DataArray,
    )
    manager = _manager(tmp_path)
    with dg.build_output_context(
        asset_key=_KEY, definition_metadata=metadata
    ) as output:
        with monkeypatch.context() as patch:
            fail = Mock(side_effect=AssertionError("unexpected decode"))
            patch.setattr(xr, "load_dataarray", fail)
            patch.setattr(xr.DataArray, "load", fail)
            patch.setattr(xr.Dataset, "load", fail)
            manager.handle_output(output, data)
            (candidate,) = closed_candidates
            assert not candidate.exists()
            assert output.get_logged_metadata() == {
                "relative_path": dg.MetadataValue.text(relative),
                "format": dg.MetadataValue.text("netcdf"),
                "size_bytes": dg.MetadataValue.int(path.stat().st_size),
            }
            with dg.build_input_context(
                asset_key=_KEY, upstream_output=output, dagster_type=path_type
            ) as context:
                assert manager.load_input(context) == path
        with dg.build_input_context(
            asset_key=_KEY, upstream_output=output, dagster_type=array_type
        ) as context:
            actual = manager.load_input(context)
            assert isinstance(actual, xr.DataArray)
            assert actual.dtype == data.dtype
            xr.testing.assert_identical(actual, data)


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        ("empty", ValueError),
        ("unreadable", OSError),
        ("variables", ValueError),
        ("order", ValueError),
        ("size", ValueError),
        ("dtype", ValueError),
    ],
)
def test_invalid_candidate_preserves_current_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
    error: type[Exception],
    closed_candidates: list[Path],
) -> None:
    target = tmp_path / _DEFAULT
    target.parent.mkdir()
    previous = _array() + 1
    previous.to_netcdf(target, engine="netcdf4")
    original = target.read_bytes()
    write = xr.DataArray.to_netcdf

    def corrupt(data: xr.DataArray, path: Path, *, engine: Literal["netcdf4"]) -> None:
        if fault == "empty":
            path.write_bytes(b"")
        elif fault == "unreadable":
            path.write_bytes(b"corrupt")
        elif fault == "variables":
            xr.Dataset({"a": data, "b": data}).to_netcdf(path, engine=engine)
        elif fault == "order":
            write(data.transpose(), path, engine=engine)
        elif fault == "size":
            write(data[:1], path, engine=engine)
        else:
            write(data.astype("float64"), path, engine=engine)

    monkeypatch.setattr(xr.DataArray, "to_netcdf", corrupt)
    with dg.build_output_context(asset_key=_KEY) as output:
        with pytest.raises(error, match=r"write.*temperature"):
            _manager(tmp_path).handle_output(output, _array())
        assert not output.get_logged_metadata()
    if fault not in {"empty", "unreadable"}:
        (candidate,) = closed_candidates
        assert not candidate.exists()
    assert list(target.parent.iterdir()) == [target]
    assert target.read_bytes() == original
    xr.testing.assert_identical(xr.load_dataarray(target), previous)

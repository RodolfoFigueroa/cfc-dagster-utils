from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import dagster as dg
import pytest

from cfc_dagster_utils.exceptions import FileIntegrityError
from cfc_dagster_utils.managers.file import FileIOManager
from cfc_dagster_utils.storage import LocalFileStorageResource

_CONTENT = b"state,count\n02,12\n"
_SIZE = len(_CONTENT)
_SHA256 = sha256(_CONTENT).hexdigest()
_LOCATION = "population.v1.csv"
_ASSET = dg.AssetKey(["census", "source"])
_PATH_TYPE = dg.DagsterType(
    type_check_fn=lambda _context, value: isinstance(value, Path),
    name="TestPath",
    typing_type=Path,
)
_STRING_TYPE = dg.DagsterType(
    type_check_fn=lambda _context, value: isinstance(value, str),
    name="TestString",
    typing_type=str,
)


def _manager(root: Path) -> FileIOManager:
    return FileIOManager(
        file_storage_resource=LocalFileStorageResource(root_directory=root)
    )


def _load(
    root: Path,
    metadata: Mapping[str, str | int],
    dagster_type: dg.DagsterType = _PATH_TYPE,
) -> object:
    with (
        dg.build_output_context(
            asset_key=_ASSET, definition_metadata=metadata
        ) as upstream,
        dg.build_input_context(
            asset_key=_ASSET, upstream_output=upstream, dagster_type=dagster_type
        ) as context,
    ):
        return _manager(root).load_input(context)


def test_selected_reader_acquires_only_requested_originals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "inputs"
    specs = [
        dg.AssetSpec(
            f"state_{state}", metadata={"relative_path": f"2020/{state}.v1.csv"}
        )
        for state in ("01", "02", "03")
    ]
    seen = []
    resolve = LocalFileStorageResource.resolve_path

    def record(storage: LocalFileStorageResource, location: str) -> Path:
        seen.append(location)
        return resolve(storage, location)

    monkeypatch.setattr(LocalFileStorageResource, "resolve_path", record)

    @dg.asset(
        ins={
            "first": dg.AssetIn(key=specs[0].key, input_manager_key="source_file"),
            "second": dg.AssetIn(key=specs[1].key, input_manager_key="source_file"),
        },
    )
    def reader(first: Path, second: Path) -> list[str]:
        assert first == root / "2020/01.v1.csv"
        assert second == root / "2020/02.v1.csv"
        return [second.read_text(), first.read_text()]

    @dg.asset(
        ins={"other": dg.AssetIn(key=specs[2].key, input_manager_key="source_file")}
    )
    def unselected(other: Path) -> str:
        return other.read_text()

    resources = {"source_file": _manager(root), "io_manager": dg.mem_io_manager}
    assets = [*specs, reader, unselected]
    dg.Definitions.validate_loadable(dg.Definitions(assets=assets, resources=resources))
    assert not root.exists()
    (root / "2020").mkdir(parents=True)
    files = ["2020/01.v1.csv", "2020/02.v1.csv"]
    for name in files:
        (root / name).write_text(Path(name).name[:2])
    result = dg.materialize(assets, resources=resources, selection=[reader])
    assert result.output_for_node("reader") == ["02", "01"]
    assert sorted(seen) == files
    assert [event.asset_key for event in result.get_asset_materialization_events()] == [
        reader.key
    ]
    assert sorted((root / "2020").iterdir()) == [root / name for name in files]


@pytest.mark.parametrize(
    "expected",
    [
        {},
        {"expected_size_bytes": _SIZE},
        {"expected_sha256": _SHA256.upper()},
        {"expected_size_bytes": _SIZE, "expected_sha256": _SHA256},
    ],
)
def test_path_checks_each_expectation(
    tmp_path: Path, expected: Mapping[str, str | int]
) -> None:
    original = tmp_path / _LOCATION
    original.write_bytes(_CONTENT)
    assert _load(tmp_path, {"relative_path": _LOCATION, **expected}) == original
    assert original.read_bytes() == _CONTENT


@pytest.mark.parametrize(
    ("expected", "field"),
    [
        ({"expected_size_bytes": 0}, "expected_size_bytes"),
        ({"expected_sha256": "f" * 64}, "expected_sha256"),
        (
            {"expected_size_bytes": _SIZE, "expected_sha256": "0" * 64},
            "expected_sha256",
        ),
        (
            {"expected_size_bytes": _SIZE + 1, "expected_sha256": _SHA256},
            "expected_size_bytes",
        ),
    ],
)
def test_integrity_failure(
    tmp_path: Path, expected: Mapping[str, str | int], field: str
) -> None:
    original = tmp_path / _LOCATION
    original.write_bytes(_CONTENT)
    with pytest.raises(
        FileIntegrityError, match=rf"read.*census/source.*Local.*{_LOCATION}.*{field}"
    ) as caught:
        _load(tmp_path, {"relative_path": _LOCATION, **expected})
    assert isinstance(caught.value, OSError)
    assert original.read_bytes() == _CONTENT


@pytest.mark.parametrize(
    "location", [None, "", "../outside", "/absolute", "https://account/data?sig=secret"]
)
def test_invalid_location_fails_before_storage_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, location: str | None
) -> None:
    access = Mock(side_effect=AssertionError("unexpected storage access"))
    monkeypatch.setattr(LocalFileStorageResource, "resolve_path", access)
    metadata = {"relative_path": location} if location is not None else {}
    with pytest.raises(ValueError, match=r"read.*census/source.*Local") as caught:
        _load(tmp_path, metadata)
    assert "secret" not in str(caught.value)
    access.assert_not_called()


def test_missing_denied_and_nonregular(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    metadata = {"relative_path": _LOCATION}
    error = rf"read.*census/source.*Local.*{_LOCATION}"
    with pytest.raises(FileNotFoundError, match=error):
        _load(tmp_path, metadata)
    original = tmp_path / _LOCATION
    original.mkdir()
    with pytest.raises(ValueError, match=error + ".*regular file"):
        _load(tmp_path, metadata)
    original.rmdir()
    original.write_bytes(_CONTENT)
    with (
        dg.build_output_context(
            asset_key=_ASSET, definition_metadata=metadata
        ) as upstream,
        dg.build_input_context(
            asset_key=_ASSET, upstream_output=upstream, dagster_type=_PATH_TYPE
        ) as context,
        monkeypatch.context() as patched,
    ):
        patched.setattr(Path, "open", Mock(side_effect=PermissionError("denied")))
        with pytest.raises(PermissionError, match=error + ".*denied"):
            _manager(tmp_path).load_input(context)


def test_no_serializer_prevents_decoding_and_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = tmp_path / _LOCATION
    original.write_bytes(_CONTENT)
    metadata = {"relative_path": _LOCATION}
    stage = Mock()
    monkeypatch.setattr(LocalFileStorageResource, "atomic_write", stage)
    with pytest.raises(ValueError, match=r"read.*census/source.*Local.*serializer"):
        _load(tmp_path, metadata, _STRING_TYPE)
    with dg.build_output_context(
        asset_key=_ASSET, definition_metadata=metadata
    ) as context:
        for value in (original, "new", None):
            with pytest.raises(
                ValueError, match=r"write.*census/source.*Local.*serializer"
            ):
                _manager(tmp_path).handle_output(context, value)
    stage.assert_not_called()
    assert original.read_bytes() == _CONTENT


def test_missing_prerequisite_does_not_launch_producer_or_reader(
    tmp_path: Path,
) -> None:
    calls = []

    @dg.asset(metadata={"relative_path": _LOCATION})
    def producer() -> str:
        calls.append("producer")
        return "upstream"

    @dg.asset(
        ins={"source": dg.AssetIn(key=producer.key, input_manager_key="source_file")}
    )
    def reader(source: Path) -> str:
        calls.append("reader")
        return source.read_text()

    result = dg.materialize(
        [producer, reader],
        resources={"source_file": _manager(tmp_path), "io_manager": dg.mem_io_manager},
        selection=[reader],
        raise_on_error=False,
    )
    assert not result.success
    failure = result.failure_data_for_node("reader")
    assert failure is not None
    assert failure.error is not None
    assert "FileNotFoundError" in failure.error.to_string()
    assert _LOCATION in failure.error.to_string()
    assert not calls
    assert not result.get_asset_materialization_events()

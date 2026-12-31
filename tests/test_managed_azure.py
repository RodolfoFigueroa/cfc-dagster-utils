import tempfile
from collections.abc import Iterator, Mapping
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import dagster as dg
import pytest
from azure.core.exceptions import (
    ClientAuthenticationError,
    ServiceRequestError,
    ServiceResponseError,
)

from cfc_dagster_utils.exceptions import FileIntegrityError, UnconfirmedWriteError
from cfc_dagster_utils.managers.file import FileIOManager
from cfc_dagster_utils.serializers.json import JSONSerializer
from cfc_dagster_utils.storage import LocalFileStorageResource
from tests.fake_azure import FakeAzure

_DATA = b"undecodable"
_SHA = sha256(_DATA).hexdigest()
_KEY = dg.AssetKey(["census", "population"])
_NAME = "census/population/02.json"
_CONTEXT = rf"census/population.*partition '02'.*Azure.*{_NAME}"
_SIGNED = "https://storage.invalid/item?sig=private Authorization: Bearer credential"
_PATH = dg.DagsterType(
    type_check_fn=lambda _context, value: isinstance(value, Path),
    name="AzurePath",
    typing_type=Path,
)
_VALUE = dg.DagsterType(
    type_check_fn=lambda _context, _value: True, name="AzureValue", typing_type=object
)


@pytest.fixture
def azure(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeAzure]:
    service = FakeAzure(monkeypatch)
    yield service
    service.assert_closed()


@pytest.fixture
def manager(azure: FakeAzure, tmp_path: Path) -> FileIOManager:
    return FileIOManager(
        file_storage_resource=azure.storage(tmp_path / "cache"),
        serializer=JSONSerializer(),
    )


def _load(
    manager: FileIOManager,
    metadata: Mapping[str, str | int] | None = None,
    *,
    as_path: bool = False,
) -> object:
    with (
        dg.build_output_context(
            asset_key=_KEY, definition_metadata=metadata
        ) as upstream,
        dg.build_input_context(
            asset_key=_KEY,
            upstream_output=upstream,
            partition_key="02",
            dagster_type=_PATH if as_path else _VALUE,
        ) as context,
    ):
        return manager.load_input(context)


@pytest.mark.parametrize("backend", ["local", "azure", "mixed"])
def test_same_assets_across_roots(
    azure: FakeAzure, tmp_path: Path, backend: str
) -> None:
    original = tmp_path / "source" / "retained.json"
    source = LocalFileStorageResource(root_directory=original.parent)
    output = LocalFileStorageResource(root_directory=tmp_path / "out")
    cache = tmp_path / "cache"
    if backend == "azure":
        source = azure.storage(cache, blob_prefix="source")
        azure.put("source/retained.json", _DATA)
    else:
        original.parent.mkdir()
        original.write_bytes(_DATA)
    if backend != "local":
        output = azure.storage(cache, blob_prefix="out")

    raw = dg.AssetSpec("raw", metadata={"relative_path": "retained.json"})
    missing = dg.AssetSpec("missing", metadata={"relative_path": "other.json"})

    @dg.asset(
        ins={"raw": dg.AssetIn(input_manager_key="source")},
        io_manager_key="datasets",
        metadata={"relative_path": "retained.json"},
    )
    def retained(raw: Path) -> dict[str, str]:
        return {"data": raw.read_text()}

    @dg.asset(ins={"missing": dg.AssetIn(input_manager_key="source")})
    def skipped(missing: Path) -> str:
        return missing.read_text()

    @dg.asset(ins={"retained": dg.AssetIn(input_manager_key="checked")})
    def reader(retained: Path) -> bytes:
        return retained.read_bytes()

    resources = {
        "source": FileIOManager(file_storage_resource=source),
        "datasets": FileIOManager(
            file_storage_resource=output, serializer=JSONSerializer()
        ),
        "checked": FileIOManager(file_storage_resource=output),
        "io_manager": dg.mem_io_manager,
    }
    result = dg.materialize(
        [raw, missing, retained, skipped, reader],
        resources=resources,
        selection=[retained, reader],
    )
    assert result.output_for_node("reader") == b'{"data": "undecodable"}'
    expected = ["source/retained.json"] if backend == "azure" else []
    if backend != "local":
        expected.extend(["out/retained.json", "out/retained.json"])
    assert azure.requests == expected
    if backend == "azure":
        assert azure.get("source/retained.json") == _DATA
    else:
        assert original.read_bytes() == _DATA


@pytest.mark.parametrize(
    "expected",
    [
        {},
        {"expected_size_bytes": len(_DATA)},
        {"expected_sha256": _SHA},
        {"expected_size_bytes": len(_DATA), "expected_sha256": _SHA},
    ],
)
def test_verified_download_and_hit(
    azure: FakeAzure, manager: FileIOManager, expected: Mapping[str, str | int]
) -> None:
    azure.put(_NAME, _DATA)
    path = _load(manager, expected, as_path=True)
    assert isinstance(path, Path)
    assert path.name == "02.json"
    assert path.read_bytes() == _DATA
    assert _load(manager, expected, as_path=True) == path
    assert azure.downloads == [_NAME]
    assert azure.properties == [_NAME] * 4
    azure.put(_NAME, _DATA, checksum=False)
    with pytest.raises(FileIntegrityError, match="Content-MD5"):
        _load(manager, expected, as_path=True)


@pytest.mark.parametrize("as_path", [True, False])
@pytest.mark.parametrize(
    ("expected", "reason"),
    [
        ({"expected_size_bytes": 0}, "expected_size_bytes"),
        ({"expected_sha256": "f" * 64}, "expected_sha256"),
        ({"expected_size_bytes": 0, "expected_sha256": _SHA}, "expected_size_bytes"),
        (
            {"expected_size_bytes": len(_DATA), "expected_sha256": "0" * 64},
            "expected_sha256",
        ),
    ],
)
def test_mismatch_before_delivery_and_decode(
    azure: FakeAzure,
    manager: FileIOManager,
    expected: Mapping[str, str | int],
    reason: str,
    *,
    as_path: bool,
) -> None:
    azure.put(_NAME, _DATA)
    for _ in range(2):
        with pytest.raises(
            FileIntegrityError,
            match=rf"read.*{_CONTEXT}.*{reason}",
        ):
            _load(manager, expected, as_path=as_path)
    assert azure.downloads == [_NAME]
    assert azure.properties == [_NAME] * 4


@pytest.mark.parametrize("location", ["../unsafe", "{year}", "fixed.json", None])
def test_reject_before_staging(
    azure: FakeAzure,
    manager: FileIOManager,
    monkeypatch: pytest.MonkeyPatch,
    location: str | None,
) -> None:
    staging = Mock()
    monkeypatch.setattr("cfc_dagster_utils.storage.azure.TemporaryDirectory", staging)
    if location is None:
        manager = FileIOManager(file_storage_resource=manager.file_storage_resource)
    with dg.build_output_context(
        asset_key=_KEY,
        partition_key="02",
        definition_metadata={"relative_path": location} if location else {},
    ) as context:
        with pytest.raises(
            ValueError, match=r"write.*census/population.*partition '02'.*Azure"
        ) as caught:
            manager.handle_output(context, {})
        if location is None:
            assert "serializer" in str(caught.value)
        assert not context.get_logged_metadata()
    staging.assert_not_called()
    azure.factory.assert_not_called()


@pytest.fixture
def candidates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    directory = tmp_path / "temp"
    directory.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(directory))
    staged: list[Path] = []
    write = JSONSerializer.write

    def record(serializer: JSONSerializer, value: object, path: Path) -> None:
        assert path.is_relative_to(directory)
        staged.append(path)
        write(serializer, value, path)

    monkeypatch.setattr(JSONSerializer, "write", record)
    yield
    assert len(staged) == 1
    assert not list(directory.iterdir())


@pytest.mark.usefixtures("candidates")
@pytest.mark.parametrize("failed_check", [False, True])
def test_failure_before_upload(
    azure: FakeAzure,
    manager: FileIOManager,
    monkeypatch: pytest.MonkeyPatch,
    *,
    failed_check: bool,
) -> None:
    azure.put(_NAME, _DATA)
    if failed_check:
        monkeypatch.setattr("cfc_dagster_utils.serializers.json.json.dump", Mock())
    with dg.build_output_context(asset_key=_KEY, partition_key="02") as context:
        kind = ValueError if failed_check else TypeError
        reason = "empty" if failed_check else "Unsupported"
        with pytest.raises(
            kind,
            match=rf"write.*{_CONTEXT}.*{reason}",
        ):
            manager.handle_output(context, {} if failed_check else object())
        assert not context.get_logged_metadata()
    azure.factory.assert_not_called()
    assert azure.get(_NAME) == _DATA


def test_link_candidate_cannot_upload_another_file(
    azure: FakeAzure,
    manager: FileIOManager,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = tmp_path / "original"
    original.write_bytes(_DATA)

    def write_link(_self: JSONSerializer, _value: object, path: Path) -> None:
        path.unlink(missing_ok=True)
        path.symlink_to(original)

    monkeypatch.setattr(JSONSerializer, "write", write_link)
    with dg.build_output_context(asset_key=_KEY, partition_key="02") as context:
        with pytest.raises(ValueError, match=rf"write.*{_CONTEXT}.*regular"):
            manager.handle_output(context, {})
        assert not context.get_logged_metadata()
    azure.factory.assert_not_called()
    assert original.read_bytes() == _DATA


@pytest.mark.usefixtures("candidates")
@pytest.mark.parametrize("lose_ack", [False, True])
def test_only_confirmed_upload_reports_metadata(
    azure: FakeAzure, manager: FileIOManager, *, lose_ack: bool
) -> None:
    azure.put(_NAME, _DATA)
    previous = _load(manager, as_path=True)
    assert isinstance(previous, Path)
    azure.properties.clear()
    azure.lose_ack = lose_ack
    with dg.build_output_context(asset_key=_KEY, partition_key="02") as context:
        manager.handle_output(context, {"state": "02"})
        assert context.get_logged_metadata() == {
            "relative_path": dg.MetadataValue.text(_NAME),
            "size_bytes": dg.MetadataValue.int(len(b'{"state": "02"}')),
            "format": dg.MetadataValue.text("json"),
        }
    assert azure.uploads == [_NAME]
    assert azure.properties == ([_NAME] if lose_ack else [])
    assert _load(manager) == {"state": "02"}
    assert azure.downloads == [_NAME, _NAME]
    assert previous.read_bytes() == _DATA


def _assert_safe(error: BaseException) -> None:
    assert error.__cause__ is error.__context__ is None
    assert all(
        part not in str(error) for part in ("storage.invalid", "private", "credential")
    )


@pytest.mark.usefixtures("candidates")
@pytest.mark.parametrize(
    ("error", "kind", "reason"),
    [
        (ClientAuthenticationError(_SIGNED), PermissionError, "access denied"),
        (ServiceRequestError(_SIGNED), OSError, "network"),
        (ServiceResponseError(_SIGNED), UnconfirmedWriteError, "unconfirmed"),
    ],
)
def test_failed_upload_without_metadata(
    azure: FakeAzure,
    manager: FileIOManager,
    error: Exception,
    kind: type[OSError],
    reason: str,
) -> None:
    azure.put(_NAME, _DATA)
    previous = _load(manager, as_path=True)
    assert isinstance(previous, Path)
    azure.properties.clear()
    azure.upload_error = error
    with dg.build_output_context(asset_key=_KEY, partition_key="02") as context:
        with pytest.raises(
            kind,
            match=rf"write.*{_CONTEXT}.*{reason}",
        ) as caught:
            manager.handle_output(context, {})
        _assert_safe(caught.value)
        assert type(caught.value) is kind
        assert not context.get_logged_metadata()
    assert azure.uploads == [_NAME]
    assert azure.properties == ([_NAME] if kind is UnconfirmedWriteError else [])
    assert azure.get(_NAME) == previous.read_bytes() == _DATA


@pytest.mark.parametrize(
    ("error", "kind", "reason"),
    [
        (None, FileNotFoundError, "not found"),
        (ClientAuthenticationError(_SIGNED), PermissionError, "access denied"),
        (ServiceRequestError(_SIGNED), OSError, "network"),
    ],
)
def test_read_failure(
    azure: FakeAzure,
    manager: FileIOManager,
    error: Exception | None,
    kind: type[OSError],
    reason: str,
) -> None:
    azure.read_error = error
    with pytest.raises(
        kind,
        match=rf"read.*{_CONTEXT}.*{reason}",
    ) as caught:
        _load(manager)
    assert type(caught.value) is kind
    _assert_safe(caught.value)


def test_selected_rerun_after_failure_with_empty_cache(
    azure: FakeAzure, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    writes = []

    @dg.asset(io_manager_key="datasets")
    def retained() -> str:
        writes.append("write")
        return "complete"

    @dg.asset
    def downstream(retained: str) -> str:
        return retained.upper()

    @dg.asset
    def fails(retained: str) -> str:
        raise RuntimeError(retained)

    def run(
        worker: str, selection: list[dg.AssetsDefinition]
    ) -> dg.ExecuteInProcessResult:
        directory = tmp_path / worker
        directory.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(directory))
        return dg.materialize(
            [retained, downstream, fails],
            resources={
                "io_manager": dg.mem_io_manager,
                "datasets": FileIOManager(
                    file_storage_resource=azure.storage(tmp_path / f"{worker}-cache"),
                    serializer=JSONSerializer(),
                ),
            },
            selection=selection,
            raise_on_error=False,
        )

    missing = run("empty", [downstream])
    failure = missing.failure_data_for_node("downstream")
    assert failure is not None
    assert failure.error is not None
    assert "FileNotFoundError" in failure.error.to_string()
    assert not writes
    failed = run("producer", [retained, fails])
    assert failed.failure_data_for_node("fails")
    assert azure.get("retained.json") == b'"complete"'
    assert run("reader", [downstream]).output_for_node("downstream") == "COMPLETE"
    assert writes == ["write"]
    assert azure.downloads == ["retained.json", "retained.json"]

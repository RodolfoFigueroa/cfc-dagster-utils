import hashlib
from collections.abc import Iterator
from inspect import Parameter, signature
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from azure.core.exceptions import (
    ClientAuthenticationError,
    DecodeError,
    HttpResponseError,
    IncompleteReadError,
    ServiceRequestError,
    ServiceResponseError,
)
from azure.storage.blob import BlobType
from dagster_azure.blob import AzureBlobStorageResource
from dagster_azure.blob.resources import AzureBlobStorageAnonymousCredential

from cfc_dagster_utils.exceptions import FileIntegrityError, UnconfirmedWriteError
from cfc_dagster_utils.storage.azure import AzureBlobFileStorageResource

NAME = "01.1.01/table.csv"
DATA = b"new data"
DIGEST = hashlib.md5(DATA, usedforsecurity=False).digest()
SERVICE_ERROR = "https://account.invalid/item?sig=signature Authorization: Bearer token"


@pytest.fixture
def storage() -> AzureBlobFileStorageResource:
    return AzureBlobFileStorageResource(
        blob_storage_resource=AzureBlobStorageResource(
            account_url="https://account.invalid/?sig=signature",
            credential=AzureBlobStorageAnonymousCredential(),
        ),
        container="datasets",
        blob_prefix="root/",
    )


@pytest.fixture
def source(tmp_path: Path) -> Iterator[Path]:
    path = tmp_path / "source"
    path.write_bytes(DATA)
    yield path
    assert path.read_bytes() == DATA


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch) -> Iterator[Mock]:
    factory = Mock()
    monkeypatch.setattr("dagster_azure.blob.resources.BlobServiceClient", factory)
    client = factory.return_value
    blob = client.get_blob_client.return_value
    yield client
    assert client.close.call_count == factory.call_count
    assert blob.close.call_count == client.get_blob_client.call_count
    blob.delete_blob.assert_not_called()


@pytest.fixture
def blob(service: Mock) -> Mock:
    client = service.get_blob_client.return_value
    client.get_blob_properties.return_value = _properties(len(DATA), bytearray(DIGEST))
    return client


def _assert_safe(error: Exception) -> None:
    assert error.__cause__ is error.__context__ is None
    message = str(error)
    assert all(text in message for text in ("Azure", "upload", NAME))
    assert all(
        text not in message for text in ("account.invalid", "signature", "token")
    )


def test_keyword_only(storage: AzureBlobFileStorageResource) -> None:
    parameters = signature(storage.upload_file).parameters
    assert list(parameters) == ["source_path", "blob_name"]
    assert all(p.kind == Parameter.KEYWORD_ONLY for p in parameters.values())


@pytest.mark.parametrize("data", [DATA, b""])
def test_upload_complete_block_blob(
    storage: AzureBlobFileStorageResource,
    service: Mock,
    tmp_path: Path,
    data: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    path = Path("source")
    path.write_bytes(data)
    assert storage.upload_file(source_path=str(path), blob_name=NAME) is None
    assert path.read_bytes() == data
    service.get_blob_client.assert_called_once_with(
        container="datasets", blob=f"root/{NAME}"
    )
    blob = service.get_blob_client.return_value
    settings = blob.upload_blob.call_args.kwargs["content_settings"]
    assert settings.content_md5 == hashlib.md5(data, usedforsecurity=False).digest()
    assert blob.method_calls == [
        call.upload_blob(
            data=data,
            blob_type=BlobType.BLOCKBLOB,
            overwrite=True,
            content_settings=settings,
            retry_total=0,
        ),
        call.close(),
    ]


@pytest.mark.parametrize("name", ["../out", "a/../b", "/abs", "C:/file", SERVICE_ERROR])
def test_unsafe_blob(
    storage: AzureBlobFileStorageResource, source: Path, service: Mock, name: str
) -> None:
    with pytest.raises(ValueError, match="relative") as caught:
        storage.upload_file(source_path=source, blob_name=name)
    assert "signature" not in str(caught.value)
    service.get_blob_client.assert_not_called()


def test_missing_or_unreadable(
    storage: AzureBlobFileStorageResource,
    source: Path,
    blob: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(FileNotFoundError, match="not found"):
        storage.upload_file(source_path=source.with_name("missing"), blob_name=NAME)
    with pytest.raises(ValueError, match="path"):
        storage.upload_file(source_path=source.parent, blob_name=NAME)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", Mock(side_effect=PermissionError(SERVICE_ERROR)))
        with pytest.raises(PermissionError, match="access denied") as caught:
            storage.upload_file(source_path=source, blob_name=NAME)
    _assert_safe(caught.value)
    assert blob.method_calls == [call.close()] * 3


def _http_error(
    status: int, kind: type[HttpResponseError] = HttpResponseError
) -> HttpResponseError:
    error = kind(SERVICE_ERROR)
    error.status_code = status
    return error


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (ServiceRequestError(SERVICE_ERROR), "network"),
        (ConnectionRefusedError(SERVICE_ERROR), "network"),
        (ClientAuthenticationError(SERVICE_ERROR), "access denied"),
        (_http_error(403), "access denied"),
        (_http_error(403, DecodeError), "access denied"),
        (_http_error(409), "HTTP 409"),
        (_http_error(503), "HTTP 503"),
        (RuntimeError(SERVICE_ERROR), "storage request"),
    ],
)
def test_definite_failure(
    storage: AzureBlobFileStorageResource,
    source: Path,
    blob: Mock,
    error: Exception,
    reason: str,
) -> None:
    blob.upload_blob.side_effect = error
    kind = PermissionError if reason == "access denied" else OSError
    with pytest.raises(kind, match=reason) as caught:
        storage.upload_file(source_path=source, blob_name=NAME)
    assert type(caught.value) is kind
    _assert_safe(caught.value)
    blob.upload_blob.assert_called_once()
    blob.get_blob_properties.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [
        ServiceResponseError(SERVICE_ERROR),
        TimeoutError(SERVICE_ERROR),
        IncompleteReadError(SERVICE_ERROR),
        ConnectionResetError(SERVICE_ERROR),
    ],
)
def test_lost_response_previously_identical(
    storage: AzureBlobFileStorageResource, source: Path, blob: Mock, error: Exception
) -> None:
    blob.upload_blob.side_effect = error
    assert source.is_absolute()
    assert storage.upload_file(source_path=source, blob_name=NAME) is None
    blob.upload_blob.assert_called_once()
    blob.get_blob_properties.assert_called_once_with(retry_total=0)


def _properties(size: object, digest: object) -> SimpleNamespace:
    return SimpleNamespace(
        size=size, content_settings=SimpleNamespace(content_md5=digest)
    )


@pytest.mark.parametrize(
    ("properties", "reason"),
    [
        (None, "size"),
        (SimpleNamespace(size=len(DATA)), "Content-MD5"),
        (_properties(len(DATA) - 1, DIGEST), "size"),
        (_properties(float(len(DATA)), DIGEST), "size"),
        (_properties(len(DATA), "invalid"), "Content-MD5"),
        (_properties(len(DATA), b"x" * 16), "Content-MD5"),
        (ServiceResponseError(SERVICE_ERROR), "lookup"),
        (PermissionError(SERVICE_ERROR), "lookup"),
    ],
)
def test_unconfirmed_write(
    storage: AzureBlobFileStorageResource,
    source: Path,
    blob: Mock,
    properties: object,
    reason: str,
) -> None:
    blob.upload_blob.side_effect = ServiceResponseError(SERVICE_ERROR)
    blob.get_blob_properties.side_effect = [properties]
    with pytest.raises(UnconfirmedWriteError, match=reason) as caught:
        storage.upload_file(source_path=source, blob_name=NAME)
    assert isinstance(caught.value, OSError)
    _assert_safe(caught.value)
    assert [entry[0] for entry in blob.method_calls] == [
        "upload_blob",
        "get_blob_properties",
        "close",
    ]
    blob.get_blob_properties.assert_called_once_with(retry_total=0)


@pytest.fixture
def small_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("cfc_dagster_utils.storage._azure_upload._BLOCK_SIZE", 4)


@pytest.mark.usefixtures("small_blocks")
def test_lost_stage_response_preserves_previous_blob(
    storage: AzureBlobFileStorageResource, source: Path, blob: Mock
) -> None:
    blob.stage_block.side_effect = [None, ServiceResponseError(SERVICE_ERROR)]
    with pytest.raises(OSError, match="network") as caught:
        storage.upload_file(source_path=source, blob_name=NAME)
    _assert_safe(caught.value)
    assert [entry[0] for entry in blob.method_calls] == [
        "stage_block",
        "stage_block",
        "close",
    ]


@pytest.mark.usefixtures("small_blocks")
def test_source_truncated_during_staging(
    storage: AzureBlobFileStorageResource, tmp_path: Path, blob: Mock
) -> None:
    source = tmp_path / "file"
    source.write_bytes(DATA)
    blob.stage_block.side_effect = lambda **_: source.write_bytes(b"")
    with pytest.raises(FileIntegrityError, match="source changed"):
        storage.upload_file(source_path=source, blob_name=NAME)
    assert source.exists()
    blob.commit_block_list.assert_not_called()
    blob.get_blob_properties.assert_not_called()


@pytest.mark.usefixtures("small_blocks")
def test_lost_final_response_after_staging(
    storage: AzureBlobFileStorageResource, source: Path, blob: Mock
) -> None:
    blob.commit_block_list.side_effect = ServiceResponseError(SERVICE_ERROR)
    assert storage.upload_file(source_path=source, blob_name=NAME) is None
    staged = {
        entry.kwargs["block_id"]: entry.kwargs["data"]
        for entry in blob.stage_block.call_args_list
    }
    assert list(staged.values()) == [DATA[:4], DATA[4:]]
    blob.commit_block_list.assert_called_once()
    commit = blob.commit_block_list.call_args
    assert b"".join(staged[block.id] for block in commit.args[0]) == DATA
    assert commit.kwargs["content_settings"].content_md5 == DIGEST
    assert commit.kwargs["retry_total"] == 0
    blob.get_blob_properties.assert_called_once_with(retry_total=0)
    blob.upload_blob.assert_not_called()

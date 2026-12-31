from pathlib import Path
from unittest.mock import Mock, call

import dagster as dg
import pytest
from azure.core.exceptions import (
    ClientAuthenticationError,
    HttpResponseError,
    ResourceNotFoundError,
    ServiceRequestError,
    ServiceResponseError,
)
from dagster_azure.blob import (
    AzureBlobStorageDefaultCredential,
    AzureBlobStorageResource,
)

from cfc_dagster_utils.storage.azure import AzureBlobFileStorageResource


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch) -> Mock:
    fake = Mock()
    monkeypatch.setattr("dagster_azure.blob.resources.BlobServiceClient", fake)
    monkeypatch.setattr("dagster_azure.blob.resources.DefaultAzureCredential", Mock())
    return fake


@pytest.fixture
def account() -> AzureBlobStorageResource:
    return AzureBlobStorageResource(
        account_url="https://storage.invalid",
        credential=AzureBlobStorageDefaultCredential(),
    )


def test_definitions_load_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    account: AzureBlobStorageResource,
) -> None:
    forbidden = Mock(side_effect=AssertionError("Unexpected Azure access"))
    monkeypatch.setattr(
        "dagster_azure.blob.resources.DefaultAzureCredential", forbidden
    )
    monkeypatch.setattr("dagster_azure.blob.resources.BlobServiceClient", forbidden)
    monkeypatch.setattr(AzureBlobStorageResource, "get_client", forbidden)
    storage = AzureBlobFileStorageResource(
        blob_storage_resource=account,
        container="inputs",
        cache_directory=tmp_path / "cache",
    )

    @dg.asset
    def available(blobs: AzureBlobFileStorageResource) -> bool:
        return blobs.blob_exists("file.txt")

    defs = dg.Definitions(assets=[available], resources={"blobs": storage})
    dg.Definitions.validate_loadable(defs)
    forbidden.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_each_root_uses_its_own_remote_name(
    account: AzureBlobStorageResource, service: Mock
) -> None:
    first = AzureBlobFileStorageResource(
        blob_storage_resource=account, container="inputs"
    )
    second = AzureBlobFileStorageResource(
        blob_storage_resource=account, container="exports", blob_prefix="census/2020/"
    )
    client = service.return_value
    blob = client.get_blob_client.return_value
    blob.exists.side_effect = [True, False]
    name = "01.1.01/a.b.csv"
    assert first.blob_exists(name) is True
    assert second.blob_exists(name) is False
    assert client.get_blob_client.call_args_list == [
        call(container="inputs", blob=name),
        call(container="exports", blob="census/2020/01.1.01/a.b.csv"),
    ]
    assert service.call_count == client.get_blob_client.call_count
    assert client.close.call_count == blob.close.call_count == service.call_count


@pytest.mark.parametrize(
    "name",
    [
        "",
        " ",
        "/",
        "/absolute",
        r"C:\absolute",
        "C:/absolute",
        "../escape",
        "nested/../escape",
        r"nested\..\escape",
        "a//b",
        "a/./b",
        "a\x00b",
    ],
)
def test_reject_unsafe_blob_before_request(
    account: AzureBlobStorageResource, service: Mock, name: str
) -> None:
    storage = AzureBlobFileStorageResource(
        blob_storage_resource=account, container="inputs", blob_prefix="root"
    )
    with pytest.raises(ValueError, match="relative"):
        storage.blob_exists(name)
    service.assert_not_called()


def test_signed_url_in_place_of_name_is_redacted(
    account: AzureBlobStorageResource, service: Mock
) -> None:
    storage = AzureBlobFileStorageResource(
        blob_storage_resource=account, container="inputs"
    )
    with pytest.raises(ValueError, match="Azure blob availability") as caught:
        storage.blob_exists("https://account.invalid/file?sig=signature")
    assert "account.invalid" not in str(caught.value)
    assert "signature" not in str(caught.value)
    service.assert_not_called()


@pytest.mark.parametrize(
    ("container", "prefix"),
    [
        ("", None),
        ("a/b", None),
        ("inputs", "/absolute"),
        ("inputs", "nested/../escape"),
    ],
)
def test_reject_invalid_root(
    account: AzureBlobStorageResource, service: Mock, container: str, prefix: str | None
) -> None:
    with pytest.raises(ValueError, match=r"container|blob_prefix"):
        AzureBlobFileStorageResource(
            blob_storage_resource=account, container=container, blob_prefix=prefix
        )
    service.assert_not_called()


def test_remote_state_alone_decides_availability(
    account: AzureBlobStorageResource,
    service: Mock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = AzureBlobFileStorageResource(
        blob_storage_resource=account, container="inputs", cache_directory=str(tmp_path)
    )
    (tmp_path / "stale").write_bytes(b"cached")
    blob = service.return_value.get_blob_client.return_value
    blob.exists.side_effect = [True, False, ResourceNotFoundError("missing")]
    forbidden = Mock(side_effect=AssertionError("Unexpected filesystem access"))
    with monkeypatch.context() as patch:
        for method in ("open", "stat", "iterdir", "mkdir"):
            patch.setattr(Path, method, forbidden)
        assert storage.blob_exists("remote-only") is True
        assert storage.blob_exists("stale") is False
        assert storage.blob_exists("missing") is False
    forbidden.assert_not_called()
    assert blob.method_calls == [call.exists(), call.close()] * 3
    assert service.return_value.close.call_count == blob.exists.call_count


_SERVICE_DIAGNOSTIC = (
    "https://account.invalid/file?sig=signature Authorization: Bearer token"
)


def _http_error(status: int) -> HttpResponseError:
    error = HttpResponseError(_SERVICE_DIAGNOSTIC)
    error.status_code = status
    return error


@pytest.mark.parametrize(
    ("error", "kind", "reason"),
    [
        (
            ClientAuthenticationError(_SERVICE_DIAGNOSTIC),
            PermissionError,
            "access denied",
        ),
        (PermissionError(_SERVICE_DIAGNOSTIC), PermissionError, "access denied"),
        (_http_error(401), PermissionError, "access denied"),
        (_http_error(403), PermissionError, "access denied"),
        (ServiceRequestError(_SERVICE_DIAGNOSTIC), OSError, "network"),
        (ServiceResponseError(_SERVICE_DIAGNOSTIC), OSError, "network"),
        (_http_error(503), OSError, "HTTP 503"),
        (RuntimeError(_SERVICE_DIAGNOSTIC), OSError, "storage request"),
    ],
)
def test_service_errors_are_safe_and_clients_close(
    account: AzureBlobStorageResource,
    service: Mock,
    error: Exception,
    kind: type[OSError],
    reason: str,
) -> None:
    storage = AzureBlobFileStorageResource(
        blob_storage_resource=account, container="inputs", blob_prefix="census"
    )
    blob = service.return_value.get_blob_client.return_value
    blob.exists.side_effect = error
    with pytest.raises(kind, match=reason) as caught:
        storage.blob_exists("nested/file.csv")
    assert type(caught.value) is kind
    assert caught.value.__cause__ is caught.value.__context__ is None
    diagnostic = str(caught.value)
    assert all(
        text in diagnostic for text in ("Azure", "availability", "nested/file.csv")
    )
    assert all(
        text not in diagnostic for text in ("account.invalid", "signature", "token")
    )
    blob.close.assert_called_once_with()
    service.return_value.close.assert_called_once_with()


def test_missing_error_on_close_is_not_blob_absence(
    account: AzureBlobStorageResource,
    service: Mock,
) -> None:
    storage = AzureBlobFileStorageResource(
        blob_storage_resource=account, container="inputs"
    )
    blob = service.return_value.get_blob_client.return_value
    blob.exists.return_value = True
    blob.close.side_effect = ResourceNotFoundError(_SERVICE_DIAGNOSTIC)
    with pytest.raises(OSError, match="storage request") as caught:
        storage.blob_exists("file.csv")
    assert caught.value.__context__ is None
    service.return_value.close.assert_called_once_with()


def test_failure_creating_blob_client_closes_service(
    account: AzureBlobStorageResource, service: Mock
) -> None:
    storage = AzureBlobFileStorageResource(
        blob_storage_resource=account, container="inputs"
    )
    client = service.return_value
    client.get_blob_client.side_effect = PermissionError(_SERVICE_DIAGNOSTIC)
    with pytest.raises(PermissionError, match="access denied") as caught:
        storage.blob_exists("file.csv")
    assert caught.value.__context__ is None
    client.close.assert_called_once_with()

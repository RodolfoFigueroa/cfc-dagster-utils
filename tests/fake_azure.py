"""In-memory Azure service for managed I/O and component tests."""

import hashlib
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock

from azure.core import MatchConditions
from azure.core.exceptions import ResourceNotFoundError, ServiceResponseError
from dagster_azure.blob import AzureBlobStorageResource
from dagster_azure.blob.resources import AzureBlobStorageAnonymousCredential

from cfc_dagster_utils.storage.azure import AzureBlobFileStorageResource

if TYPE_CHECKING:
    from pathlib import Path

    import pytest
    from azure.storage.blob import BlobBlock, ContentSettings


class FakeAzure:
    """Use full blob names, including the configured prefix, for fixture data."""

    def __init__(self, monkeypatch: "pytest.MonkeyPatch") -> None:
        self._files: dict[tuple[str, str], tuple[bytes, bytes | None]] = {}
        self.requests: list[str] = []
        self.properties: list[str] = []
        self.downloads: list[str] = []
        self.uploads: list[str] = []
        self.read_error: Exception | None = None
        self.upload_error: Exception | None = None
        self.lose_ack = False
        self.credential = Mock()
        self.factory = Mock()
        self.factory.return_value.get_blob_client.side_effect = self._client
        self._clients: list[Mock] = []
        monkeypatch.setattr(
            "dagster_azure.blob.resources.BlobServiceClient", self.factory
        )
        monkeypatch.setattr(
            "dagster_azure.blob.resources.DefaultAzureCredential", self.credential
        )

    def assert_closed(self) -> None:
        assert self.factory.call_count == self.factory.return_value.close.call_count
        for client in self._clients:
            client.close.assert_called_once()

    @staticmethod
    def storage(
        cache_directory: "Path",
        *,
        container: str = "datasets",
        blob_prefix: str | None = None,
    ) -> AzureBlobFileStorageResource:
        return AzureBlobFileStorageResource(
            blob_storage_resource=AzureBlobStorageResource(
                account_url="https://storage.invalid",
                credential=AzureBlobStorageAnonymousCredential(),
            ),
            container=container,
            blob_prefix=blob_prefix,
            cache_directory=cache_directory,
        )

    def put(
        self,
        name: str,
        data: bytes,
        *,
        container: str = "datasets",
        checksum: bool = True,
    ) -> None:
        digest = hashlib.md5(data, usedforsecurity=False).digest() if checksum else None
        self._files[container, name] = data, digest

    def get(self, name: str, *, container: str = "datasets") -> bytes:
        return self._files[container, name][0]

    def _client(self, container: str, blob: str) -> Mock:
        self.requests.append(blob)
        key = container, blob
        blocks: dict[str, bytes] = {}

        def inspect(**_: object) -> SimpleNamespace:
            self.properties.append(blob)
            if self.read_error:
                raise self.read_error
            if key not in self._files:
                raise ResourceNotFoundError
            data, digest = self._files[key]
            return SimpleNamespace(
                size=len(data),
                etag=hashlib.sha256(data).hexdigest(),
                content_settings=SimpleNamespace(content_md5=digest),
            )

        def download(**kwargs: object) -> Mock:
            self.downloads.append(blob)
            data = self._files[key][0]
            assert kwargs["etag"] == hashlib.sha256(data).hexdigest()
            assert kwargs["match_condition"] == MatchConditions.IfNotModified
            result = Mock()
            result.chunks.return_value = [data]
            return result

        def upload(
            data: bytes, content_settings: "ContentSettings", **_: object
        ) -> None:
            self.uploads.append(blob)
            if self.upload_error:
                raise self.upload_error
            digest = content_settings.content_md5
            self._files[key] = data, bytes(digest) if digest is not None else None
            if self.lose_ack:
                msg = "Lost acknowledgment"
                raise ServiceResponseError(msg)

        def stage(block_id: str, data: bytes, **_: object) -> None:
            blocks[block_id] = data

        def commit(
            order: list["BlobBlock"], content_settings: "ContentSettings", **_: object
        ) -> None:
            upload(b"".join(blocks[block.id] for block in order), content_settings)

        client = Mock()
        client.exists.return_value = key in self._files
        client.get_blob_properties.side_effect = inspect
        client.download_blob.side_effect = download
        client.upload_blob.side_effect = upload
        client.stage_block.side_effect = stage
        client.commit_block_list.side_effect = commit
        self._clients.append(client)
        return client

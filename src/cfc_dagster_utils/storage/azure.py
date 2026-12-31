"""File storage rooted at one Azure Blob Storage container and optional prefix."""

import stat
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager, suppress
from http import HTTPStatus
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypeVar

from cfc_dagster_utils._optional import raise_optional_dependency_error
from cfc_dagster_utils.exceptions import FileIntegrityError, UnconfirmedWriteError
from cfc_dagster_utils.storage._paths import validate_relative_path

try:
    import dagster as dg
    from azure.core.exceptions import (
        ClientAuthenticationError,
        HttpResponseError,
        ResourceModifiedError,
        ResourceNotFoundError,
        ServiceRequestError,
        ServiceResponseError,
    )
    from azure.storage.blob import BlobClient
    from dagster_azure.blob import AzureBlobStorageResource
    from pydantic import field_validator

    from cfc_dagster_utils.storage._azure_download import InvalidBlobError, download
    from cfc_dagster_utils.storage._azure_upload import UnconfirmedCommitError, upload
    from cfc_dagster_utils.storage._managed import local_path, stage_file
except ModuleNotFoundError as error:
    packages = {
        "dagster": "dagster",
        "azure": "azure-core",
        "azure.core": "azure-core",
        "azure.core.exceptions": "azure-core",
        "azure.storage": "azure-storage-blob",
        "dagster_azure": "dagster-azure",
        "dagster_azure.blob": "dagster-azure",
    }
    if error.name not in packages:
        raise
    raise_optional_dependency_error(
        error,
        import_name=error.name,
        dependency_name=packages[error.name],
        extra="azure",
    )


_Result = TypeVar("_Result")


class AzureBlobFileStorageResource(dg.ConfigurableResource):
    """Access blobs relative to one storage root using a dagster-azure account."""

    blob_storage_resource: AzureBlobStorageResource
    container: str
    blob_prefix: str | None = None
    cache_directory: str | None = None

    @field_validator("container")
    @classmethod
    def _validate_container(cls, value: str) -> str:
        validate_relative_path(value)
        if "/" in value:
            msg = "Expected one Azure container name"
            raise ValueError(msg)
        return value

    @field_validator("blob_prefix")
    @classmethod
    def _validate_prefix(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.removesuffix("/")
            validate_relative_path(value)
        return value

    @field_validator("cache_directory", mode="before")
    @classmethod
    def _validate_cache_directory(cls, value: object) -> object:
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, str) and (not value.strip() or "\x00" in value):
            msg = "Expected a non-empty cache directory"
            raise ValueError(msg)
        return value

    def _full_name(self, blob_name: str) -> str:
        validate_relative_path(blob_name)
        return f"{self.blob_prefix}/{blob_name}" if self.blob_prefix else blob_name

    def _with_blob(
        self,
        operation: str,
        blob_name: str,
        action: Callable[[BlobClient, str], _Result],
    ) -> _Result:
        location = "<URL>" if "://" in blob_name else blob_name.partition("?")[0]
        description = f"Azure blob {operation} for {location!r} failed"
        try:
            name = self._full_name(blob_name)
        except ValueError as error:
            msg = f"{description}: {error}"
            raise ValueError(msg) from None

        # Raise outside the SDK exception context. Even a chained error can
        # expose a signed URL when Dagster serializes the exception.
        failure = OSError(f"{description}: storage request failed")
        with suppress(Exception):
            try:
                with self.blob_storage_resource.get_client() as service:
                    blob = service.get_blob_client(container=self.container, blob=name)
                    with closing(blob):
                        return action(blob, name)
            except InvalidBlobError as error:
                failure = FileIntegrityError(f"{description}: {error}")
            except UnconfirmedCommitError as error:
                failure = UnconfirmedWriteError(
                    f"{description}: unconfirmed write, {error}"
                )
            except ValueError:
                failure = ValueError(f"{description}: invalid or unsafe path")
            except FileNotFoundError:
                failure = FileNotFoundError(f"{description}: file not found")
            except (ClientAuthenticationError, PermissionError):
                failure = PermissionError(f"{description}: access denied")
            except HttpResponseError as error:
                failure = _http_failure(error, description, operation)
            except (
                ServiceRequestError,
                ServiceResponseError,
                ConnectionError,
                TimeoutError,
            ):
                failure = OSError(f"{description}: network failure")
        raise failure

    def blob_exists(self, blob_name: str) -> bool:
        """Check remote availability without reading the cache or downloading bytes."""

        def check(blob: BlobClient, _: str) -> bool:
            try:
                return blob.exists()
            except ResourceNotFoundError:
                return False

        return self._with_blob("availability check", blob_name, check)

    def download_to_cache(self, blob_name: str) -> Path:
        """Return a verified local copy with the blob's original filename."""

        def acquire(blob: BlobClient, name: str) -> Path:
            return download(
                blob,
                self.blob_storage_resource.account_url,
                self.container,
                name,
                self.cache_directory,
            )

        return self._with_blob("download", blob_name, acquire)

    def upload_file(self, *, source_path: str | Path, blob_name: str) -> None:
        """Replace one block blob with a local file that remains caller-owned."""

        def replace(blob: BlobClient, _: str) -> None:
            upload(blob, Path(source_path))

        self._with_blob("upload", blob_name, replace)


@local_path.register
def _verified_copy(storage: AzureBlobFileStorageResource, relative_path: str) -> Path:
    return storage.download_to_cache(relative_path)


@stage_file.register
@contextmanager
def _stage_upload(
    storage: AzureBlobFileStorageResource, relative_path: str
) -> Iterator[Path]:
    validate_relative_path(relative_path)
    with TemporaryDirectory() as directory:
        candidate = Path(directory) / "candidate.stage"
        yield candidate
        if not stat.S_ISREG(candidate.lstat().st_mode):
            msg = "Expected a regular upload candidate"
            raise ValueError(msg)
        storage.upload_file(source_path=candidate, blob_name=relative_path)


def _http_failure(
    error: HttpResponseError, description: str, operation: str
) -> OSError:
    if error.status_code in {401, 403}:
        return PermissionError(f"{description}: access denied")
    if operation == "download":
        if (
            isinstance(error, ResourceNotFoundError)
            or error.status_code == HTTPStatus.NOT_FOUND
        ):
            return FileNotFoundError(f"{description}: blob not found")
        if (
            isinstance(error, ResourceModifiedError)
            or error.status_code == HTTPStatus.PRECONDITION_FAILED
        ):
            return FileIntegrityError(f"{description}: blob changed")
    if isinstance(error.status_code, int):
        return OSError(f"{description}: HTTP {error.status_code}")
    return OSError(f"{description}: storage request failed")

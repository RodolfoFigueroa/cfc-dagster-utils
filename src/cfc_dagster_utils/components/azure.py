"""Register Azure Blob file storage and managers from a Dagster component."""

from cfc_dagster_utils._optional import raise_optional_dependency_error
from cfc_dagster_utils.storage.azure import AzureBlobFileStorageResource

try:
    from dagster_azure import blob
except ModuleNotFoundError as error:
    raise_optional_dependency_error(
        error,
        import_name="dagster_azure",
        dependency_name="dagster-azure",
        extra="azure",
    )

from cfc_dagster_utils.components.storage import _FileStorageComponent


class AzureBlobFileStorageComponent(_FileStorageComponent):
    """Share one Azure container and optional prefix across file managers."""

    account_url: str
    credential: (
        blob.AzureBlobStorageDefaultCredential
        | blob.AzureBlobStorageKeyCredential
        | blob.AzureBlobStorageSASTokenCredential
        | blob.AzureBlobStorageAnonymousCredential
    )
    container: str
    blob_prefix: str | None = None
    cache_directory: str | None = None

    def create_resource(self) -> AzureBlobFileStorageResource:
        account = blob.AzureBlobStorageResource(
            account_url=self.account_url, credential=self.credential
        )
        return AzureBlobFileStorageResource(
            blob_storage_resource=account,
            container=self.container,
            blob_prefix=self.blob_prefix,
            cache_directory=self.cache_directory,
        )

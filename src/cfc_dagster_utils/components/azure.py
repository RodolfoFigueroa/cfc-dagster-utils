import hashlib
import json
from contextlib import suppress
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path, PureWindowsPath
from time import perf_counter
from typing import TYPE_CHECKING, BinaryIO, Literal
from urllib.parse import urlsplit

from cfc_dagster_utils._optional import raise_optional_dependency_error
from cfc_dagster_utils.components._azure_publication import (
    Publication,
    case_sensitive,
)

if TYPE_CHECKING:
    from azure.storage.blob import BlobClient, BlobServiceClient

_MD5_BYTES = 16


try:
    import dagster as dg
except ModuleNotFoundError as error:
    raise_optional_dependency_error(
        error, import_name="dagster", dependency_name="dagster", extra="azure"
    )

# Check the SDK first so a missing namespace has an actionable error too.
for module, package in (
    ("azure.core", "azure-core"),
    ("dagster_azure", "dagster-azure"),
):
    try:
        import_module(module)
    except ModuleNotFoundError as error:
        raise_optional_dependency_error(
            error,
            import_name="azure"
            if module == "azure.core" and error.name == "azure"
            else module,
            dependency_name=package,
            extra="azure",
        )


def _overlap(left: Path, right: Path) -> bool:
    return left.is_relative_to(right) or right.is_relative_to(left)


def _reservation(destination: str, *, sensitive: bool = True) -> Path:
    path = Path(destination if sensitive else destination.casefold())
    if _overlap(path, Path(".cfc-dagster-utils/azure")):
        msg = f"Destination overlaps reserved Azure state: {destination!r}"
        raise ValueError(msg)
    return path


def _validate_destination(destination: str) -> None:
    parts = destination.split("/")
    if (
        "\\" in destination
        or "\x00" in destination
        or any(part in {"", ".", ".."} or PureWindowsPath(part).drive for part in parts)
    ):
        msg = f"Unsafe project-relative destination: {destination!r}"
        raise ValueError(msg)
    _reservation(destination)


@dataclass(frozen=True)
class _Blob:
    name: str
    etag: str
    size_bytes: int
    content_md5: bytes

    def version(self, account: str, container: str) -> str:
        identity = [
            "azure-blob-v1",
            account,
            container,
            self.name,
            self.etag,
            self.size_bytes,
        ]
        return hashlib.sha256(json.dumps(identity).encode()).hexdigest()


@dataclass
class _Progress:
    operation: str = "validate destination"
    reused: bool = False


class AzureBlobInputComponent(dg.Component, dg.Resolvable, dg.Model):
    """Prepare one named Azure blob and return its absolute local file Path.

    Set ``key`` for the input asset, ``container`` and the literal ``blob`` name
    for its source, and ``destination`` for one project-relative file.
    Configuring a destination authorizes replacement of any regular file there.
    The Dagster resource at ``resource_key`` (default ``azure_blob_storage``)
    supplies the Azure client and credentials.

    The producer must supply a whole-blob Content-MD5. By default,
    ``download_policy: if_changed`` reuses any file with matching size and
    MD5, even on the first run. Otherwise it downloads the blob. The ``always``
    policy downloads on every run. Both verify size and MD5 before replacement.

    Schedule only one writer per destination across runs. Workers and readers
    must share the same filesystem and mount paths because the IO manager
    passes only the Path. Select the input and its readers in the same run
    to verify the file against Azure before reading it.

    Example for an input with key "inputs/stations"::

        @dg.asset(ins={"stations": dg.AssetIn(key_prefix="inputs")})
        def station_count(stations: Path) -> int:
            with stations.open(encoding="utf-8") as stream:
                return sum(1 for _ in stream)
    """

    key: dg.ResolvedAssetKey
    container: str
    destination: str
    blob: str
    resource_key: str = "azure_blob_storage"
    download_policy: Literal["if_changed", "always"] = "if_changed"

    def model_post_init(self, _context: object, /) -> None:
        if not self.key.path or not all(part.strip() for part in self.key.path):
            msg = "Asset key segments must not be blank"
            raise ValueError(msg)
        for field in ("container", "destination", "resource_key", "blob"):
            value = getattr(self, field)
            if not value.strip():
                msg = f"{field} must not be blank"
                raise ValueError(msg)
        _validate_destination(self.destination)

    def build_defs(self, context: dg.ComponentLoadContext) -> dg.Definitions:
        destination_root = context.project_root.absolute()
        destination = destination_root / _reservation(
            self.destination, sensitive=case_sensitive(destination_root)
        )
        # Scope reservations to this tree, including programmatic declarations.
        owners: dict[Path, AzureBlobInputComponent] = vars(
            context.component_tree
        ).setdefault("_cfc_azure_destinations", {})
        for path, owner in owners.items():
            if owner is not self and _overlap(destination, path):
                msg = f"Overlapping Azure destinations: {destination} and {path}"
                raise ValueError(msg)

        key_hash = hashlib.sha256(json.dumps(self.key.path).encode()).hexdigest()

        @dg.multi_asset(
            name=f"azure_blob_{key_hash}",
            outs={
                "result": dg.AssetOut(key=self.key, kinds={"azure"}, dagster_type=Path)
            },
            required_resource_keys={self.resource_key},
        )
        def prepare_input(
            context: dg.AssetExecutionContext,
        ) -> dg.MaterializeResult[Path]:
            return self._prepare(context, destination_root)

        owners[destination] = self
        return dg.Definitions(assets=[prepare_input])

    def _prepare(
        self, context: dg.AssetExecutionContext, root: Path
    ) -> dg.MaterializeResult[Path]:
        start = perf_counter()
        publication = Publication(root, self.destination)
        progress = _Progress()
        # Raise outside the exception context so Dagster cannot serialize SDK secrets.
        with suppress(Exception):
            _reservation(self.destination, sensitive=case_sensitive(root))
            publication.validate_paths()
            progress.operation = "open Azure client"
            resource = getattr(context.resources, self.resource_key)
            with resource.get_client() as service:
                account = _account(service.account_name, service.url)
                blob = self._prepare_blob(service, publication, progress)
                progress.operation = "close Azure client"
            return dg.MaterializeResult(
                asset_key=self.key,
                value=publication.target,
                data_version=dg.DataVersion(blob.version(account, self.container)),
                metadata={
                    "destination": self.destination,
                    "size_bytes": blob.size_bytes,
                    "downloaded_bytes": 0 if progress.reused else blob.size_bytes,
                    "action": "reused" if progress.reused else "downloaded",
                    "download_policy": self.download_policy,
                    "content_md5": blob.content_md5.hex(),
                    "duration_ms": (perf_counter() - start) * 1000,
                },
            )

        msg = (
            f"Asset {self.key.to_user_string()} failed to {progress.operation} for "
            f"{self.destination}"
        )
        raise dg.Failure(msg)

    def _prepare_blob(
        self,
        service: "BlobServiceClient",
        publication: Publication,
        progress: _Progress,
    ) -> _Blob:
        progress.operation = "inspect blob"
        client = service.get_blob_client(container=self.container, blob=self.blob)
        blob = _inspect(client, self.blob, progress)

        progress.operation = "verify local file"
        progress.reused = self.download_policy == "if_changed" and publication.matches(
            blob.size_bytes, blob.content_md5
        )

        if progress.reused:
            _recheck(client, blob, progress)
            progress.operation = "revalidate destination"
            if publication.validate_paths() is None:
                msg = "Local file disappeared"
                raise FileNotFoundError(msg)
        else:
            progress.operation = "stage download"
            with publication.staging() as output:
                progress.operation = "download and verify blob"
                _download(client, blob, output)
                _recheck(client, blob, progress)
                progress.operation = "publish file"
        return blob


def _account(name: str, url: str) -> str:
    # The same account name can exist in different Azure clouds. Never persist
    # URL userinfo, path, query (including SAS tokens), or fragment.
    endpoint = urlsplit(url)
    if (
        not isinstance(name, str)
        or not name.isalnum()
        or not endpoint.hostname
        or endpoint.scheme not in {"https", "http"}
    ):
        msg = "Invalid account identity"
        raise ValueError(msg)
    port = endpoint.port or (443 if endpoint.scheme == "https" else 80)
    return f"{name.lower()}@{endpoint.hostname.rstrip('.')}:{port}"


def _recheck(client: "BlobClient", blob: _Blob, progress: _Progress) -> None:
    progress.operation = "recheck blob"
    if _inspect(client, blob.name, progress) != blob:
        msg = "Blob changed"
        raise ValueError(msg)


def _inspect(client: "BlobClient", name: str, progress: _Progress) -> _Blob:
    properties = client.get_blob_properties()
    if (
        not isinstance(properties.etag, str)
        or not properties.etag.strip()
        or type(properties.size) is not int
        or properties.size < 0
    ):
        msg = "Incomplete Azure properties"
        raise ValueError(msg)
    settings = getattr(properties, "content_settings", None)
    digest = getattr(settings, "content_md5", None)
    if not isinstance(digest, (bytes, bytearray)) or len(digest) != _MD5_BYTES:
        label = urlsplit(name).path if "://" in name else name.partition("?")[0]
        progress.operation += (
            f" {label!r} (the producer must supply a valid whole-blob Content-MD5)"
        )
        msg = "Invalid Content-MD5"
        raise ValueError(msg)
    return _Blob(name, properties.etag, properties.size, bytes(digest))


def _download(client: "BlobClient", blob: _Blob, output: BinaryIO) -> None:
    md5 = hashlib.md5(usedforsecurity=False)
    count = 0
    stream = client.download_blob(
        etag=blob.etag,
        match_condition=import_module("azure.core").MatchConditions.IfNotModified,
        # Content-MD5 and size describe the stored bytes even with Content-Encoding.
        decompress=False,
    )
    for chunk in stream.chunks():
        count += output.write(chunk)
        md5.update(chunk)
    output.close()
    if count != blob.size_bytes or md5.digest() != blob.content_md5:
        msg = "Unexpected download size or Content-MD5"
        raise ValueError(msg)

import hashlib
import json
from contextlib import suppress
from dataclasses import dataclass, replace
from importlib import import_module
from pathlib import Path, PureWindowsPath
from time import perf_counter
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlsplit

from cfc_dagster_utils._optional import raise_optional_dependency_error
from cfc_dagster_utils.components._azure_publication import (
    Blob,
    Owner,
    Publication,
    RecordedBlob,
    TreePublication,
    case_sensitive,
    map_prefix,
    write_record,
)

if TYPE_CHECKING:
    from azure.storage.blob import BlobClient, BlobServiceClient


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


@dataclass
class _Progress:
    operation: str = "validate destination"
    inspection: float = 0
    verification: float = 0
    transfer: float = 0.0
    cleanup_pending: bool = False
    reused: int = 0
    reused_bytes: int = 0


class AzureBlobInputComponent(dg.Component, dg.Resolvable, dg.Model):
    """Prepare a blob or prefix and return its absolute local Path.

    A blob produces a file path and a prefix produces a directory path.
    Select the input with its readers to verify freshness. Workers must share
    the same filesystem and mount paths. The IO manager handles the Path only.

    Example for an input with key "inputs/stations"::

        @dg.asset(ins={"stations": dg.AssetIn(key_prefix="inputs")})
        def station_count(stations: Path) -> int:
            with stations.open(encoding="utf-8") as stream:
                return sum(1 for _ in stream)
    """

    key: dg.ResolvedAssetKey
    container: str
    destination: str
    blob: str | None = None
    prefix: str | None = None
    resource_key: str = "azure_blob_storage"
    download_policy: Literal["if_changed", "always"] = "if_changed"
    verification_policy: Literal["checksum", "metadata"] = "checksum"

    def model_post_init(self, _context: object, /) -> None:
        if not self.key.path or not all(part.strip() for part in self.key.path):
            msg = "Asset key segments must not be blank"
            raise ValueError(msg)
        for field in ("container", "destination", "resource_key", "blob", "prefix"):
            value = getattr(self, field)
            if value is not None and not value.strip():
                msg = f"{field} must not be blank"
                raise ValueError(msg)
        if (self.blob is None) == (self.prefix is None):
            msg = "Specify exactly one of blob or prefix"
            raise ValueError(msg)
        if self.prefix is not None and not self.prefix.endswith("/"):
            msg = "prefix must end in /"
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
        publication = (
            TreePublication(root, self.destination)
            if self.prefix
            else Publication(root, self.destination)
        )
        progress = _Progress()
        # Raise outside the exception context so Dagster cannot serialize SDK secrets.
        with suppress(Exception):
            _reservation(self.destination, sensitive=case_sensitive(root))
            progress.operation = "open Azure client"
            resource = getattr(context.resources, self.resource_key)
            with resource.get_client() as service:
                account = _account(service.account_name, service.url)
                owner = Owner(
                    list(self.key.path),
                    account,
                    self.container,
                    "prefix" if self.prefix else "blob",
                    self.prefix or self.blob or "",
                    self.destination,
                )
                progress.operation = (
                    "verify destination ownership and pending transaction"
                )
                if isinstance(publication, TreePublication):
                    blobs = self._prepare_prefix(service, owner, publication, progress)
                else:
                    blobs = self._prepare_blob(service, owner, publication, progress)
                if progress.cleanup_pending:
                    context.log.warning(
                        "Azure publication committed for %s. "
                        "Cleanup will retry on next execution.",
                        self.destination,
                    )
                progress.operation = "close Azure client"
            size = sum(item.size_bytes for item in blobs)
            return dg.MaterializeResult(
                asset_key=self.key,
                value=publication.target,
                data_version=dg.DataVersion(owner.version(blobs)),
                metadata={
                    "destination": self.destination,
                    "file_count": len(blobs),
                    "size_bytes": size,
                    "downloaded_bytes": size - progress.reused_bytes,
                    "downloaded_file_count": len(blobs) - progress.reused,
                    "reused_file_count": progress.reused,
                    "download_policy": self.download_policy,
                    "verification_policy": self.verification_policy,
                    "remote_inspection_duration_ms": progress.inspection * 1000,
                    "verification_duration_ms": progress.verification * 1000,
                    "download_duration_ms": progress.transfer * 1000,
                    "duration_ms": (perf_counter() - start) * 1000,
                },
            )

        msg = (
            f"Asset {self.key.to_user_string()} failed to {progress.operation} for "
            f"{self.destination} (record {publication.record.relative_to(root)})"
        )
        raise dg.Failure(msg)

    def _prepare_prefix(
        self,
        service: "BlobServiceClient",
        owner: Owner,
        publication: TreePublication,
        progress: _Progress,
    ) -> list[Blob]:
        before = perf_counter()
        records = publication.validate_tree(owner)
        progress.verification = perf_counter() - before
        progress.operation = "list prefix"
        before = perf_counter()
        blobs = _list_prefix(service, owner)
        progress.inspection = perf_counter() - before
        files = map_prefix(owner.selector, blobs, publication.target)
        if self.download_policy == "always":
            records = []
        if records and [m.blob for m in records] == blobs:
            progress.operation = "verify prefix"
            before = perf_counter()
            verified = _verify_tree(
                publication.target,
                files,
                records,
                trust_metadata=self.verification_policy == "metadata",
            )
            progress.verification += perf_counter() - before
            if verified:
                _recheck_prefix(service, owner, blobs, progress)
                if verified != records:
                    progress.operation = "refresh verified timestamps"
                    write_record(publication.record, owner, verified)
                progress.reused = len(blobs)
                progress.reused_bytes = sum(blob.size_bytes for blob in blobs)
                return blobs

        progress.operation = "stage prefix"
        with publication.stage_tree(files):
            members = self._stage_members(
                service, publication, files, records, progress
            )
            _recheck_prefix(service, owner, blobs, progress)
            progress.operation = "publish prefix"
            progress.cleanup_pending = not publication.publish_tree(owner, members)
        return blobs

    def _stage_members(
        self,
        service: "BlobServiceClient",
        publication: TreePublication,
        files: dict[Path, Blob],
        records: list[RecordedBlob],
        progress: _Progress,
    ) -> list[RecordedBlob]:
        previous = {m.blob: m for m in records}
        members = []
        for relative, blob in files.items():
            path = publication.stage / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            record = previous.get(blob)
            before = perf_counter()
            if record and record.copy_verified(publication.target / relative, path):
                digest = record.sha256
                progress.reused += 1
                progress.reused_bytes += blob.size_bytes
                progress.verification += perf_counter() - before
            else:
                progress.verification += perf_counter() - before
                before = perf_counter()
                client = service.get_blob_client(
                    container=self.container, blob=blob.name
                )
                digest = _download(client, blob, path)
                progress.transfer += perf_counter() - before
            members.append(
                RecordedBlob(publication.id, blob, digest, path.stat().st_mtime_ns)
            )
        return members

    def _prepare_blob(
        self,
        service: "BlobServiceClient",
        owner: Owner,
        publication: Publication,
        progress: _Progress,
    ) -> list[Blob]:
        before = perf_counter()
        record = publication.validate(owner)
        progress.verification = perf_counter() - before

        progress.operation = "inspect blob"
        before = perf_counter()
        client = service.get_blob_client(container=self.container, blob=owner.selector)
        blob = _inspect(client, owner.selector)
        progress.inspection = perf_counter() - before

        progress.operation = "verify local file"
        mtime = None
        if self.download_policy == "if_changed" and record is not None:
            before = perf_counter()
            mtime = record.verified_mtime(
                publication.target,
                blob,
                trust_metadata=self.verification_policy == "metadata",
            )
            progress.verification += perf_counter() - before

        if mtime is not None and record is not None:
            progress.reused = 1
            progress.reused_bytes = blob.size_bytes
            progress.operation = "recheck blob"
            progress.inspection += _recheck(client, blob)
            if mtime != record.mtime_ns:
                progress.operation = "refresh verified timestamp"
                replace(record, mtime_ns=mtime).write(publication.record, owner)
        else:
            progress.operation = "stage download"
            with publication.staging() as stage:
                before = perf_counter()
                digest = _download(client, blob, stage)
                progress.transfer = perf_counter() - before
                progress.operation = "recheck blob"
                progress.inspection += _recheck(client, blob)
                progress.operation = "publish file"
                progress.cleanup_pending = not publication.publish(owner, blob, digest)
        return [blob]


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


def _recheck(client: "BlobClient", blob: Blob) -> float:
    before = perf_counter()
    if _inspect(client, blob.name) != blob:
        msg = "Blob changed"
        raise ValueError(msg)
    return perf_counter() - before


def _inspect(client: "BlobClient", name: str) -> Blob:
    properties = client.get_blob_properties()
    if not properties.etag or properties.size is None or properties.size < 0:
        msg = "Incomplete Azure properties"
        raise ValueError(msg)
    return Blob(name, properties.etag, properties.size)


def _download(client: "BlobClient", blob: Blob, path: Path) -> str:
    digest = hashlib.sha256()
    count = 0
    stream = client.download_blob(
        etag=blob.etag,
        match_condition=import_module("azure.core").MatchConditions.IfNotModified,
    )
    with path.open("xb") as output:
        for chunk in stream.chunks():
            count += output.write(chunk)
            digest.update(chunk)
    if count != blob.size_bytes:
        msg = "Unexpected download size"
        raise ValueError(msg)
    return digest.hexdigest()


def _list_prefix(service: "BlobServiceClient", owner: Owner) -> list[Blob]:
    container = service.get_container_client(owner.container)
    blobs = []
    for item in container.list_blobs(name_starts_with=owner.selector):
        if (
            not item.name
            or not item.name.startswith(owner.selector)
            or item.size is None
            or item.size < 0
        ):
            msg = "Invalid listing"
            raise ValueError(msg)
        if item.name.endswith("/") and item.size == 0:
            continue
        if item.name.endswith("/") or not item.etag:
            msg = "Invalid prefix member"
            raise ValueError(msg)
        blobs.append(Blob(item.name, item.etag, item.size))
    return sorted(blobs, key=lambda b: b.name)


def _recheck_prefix(
    service: "BlobServiceClient", owner: Owner, blobs: list[Blob], progress: _Progress
) -> None:
    progress.operation = "recheck prefix"
    before = perf_counter()
    if _list_prefix(service, owner) != blobs:
        msg = "Prefix changed"
        raise ValueError(msg)
    progress.inspection += perf_counter() - before


def _verify_tree(
    target: Path,
    files: dict[Path, Blob],
    records: list[RecordedBlob],
    *,
    trust_metadata: bool,
) -> list[RecordedBlob]:
    verified = []
    for relative, record in zip(files, records, strict=True):
        mtime = record.verified_mtime(
            target / relative, record.blob, trust_metadata=trust_metadata
        )
        if mtime is None:
            return []
        verified.append(replace(record, mtime_ns=mtime))
    return verified

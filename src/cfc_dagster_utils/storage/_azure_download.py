"""Verified cache entries for individual Azure blobs."""

import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass
from io import BufferedIOBase
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from azure.core import MatchConditions

from cfc_dagster_utils.storage._publication import Publication

if TYPE_CHECKING:
    from azure.storage.blob import BlobClient


class InvalidBlobError(Exception):
    """Only safe integrity diagnostics may cross the service error boundary."""


@dataclass(frozen=True)
class _Version:
    etag: str
    size: int
    content_md5: bytes


_MD5_BYTES = 16


def _inspect(client: "BlobClient") -> _Version:
    properties = client.get_blob_properties()
    etag = getattr(properties, "etag", None)
    size = getattr(properties, "size", None)
    settings = getattr(properties, "content_settings", None)
    digest = getattr(settings, "content_md5", None)
    if (
        not isinstance(etag, str)
        or etag == "*"
        or not re.fullmatch(r'"[!#-~]+"|[!#-~]+', etag)
    ):
        msg = "missing or invalid ETag"
        raise InvalidBlobError(msg)
    if type(size) is not int or size < 0:
        msg = "missing or invalid blob size"
        raise InvalidBlobError(msg)
    if not isinstance(digest, (bytes, bytearray)) or len(digest) != _MD5_BYTES:
        msg = "the producer must supply a valid whole-blob Content-MD5"
        raise InvalidBlobError(msg)
    return _Version(etag, size, bytes(digest))


def _recheck(client: "BlobClient", version: _Version) -> None:
    if _inspect(client) != version:
        msg = "blob properties changed during verification"
        raise InvalidBlobError(msg)


def _cache_root(directory: str | None) -> Path:
    if directory:
        return Path(directory).absolute()
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    elif os.name == "nt":
        base = Path(os.getenv("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
        if not base.is_absolute():
            base = Path.home() / ".cache"
    return base / "cfc-dagster-utils" / "azure"


def _cache_key(url: str, container: str, name: str, digest: bytes) -> str:
    # Ignore userinfo and SAS parameters. Keep the path for path-style accounts.
    endpoint = urlsplit(url)
    if not endpoint.hostname or endpoint.scheme not in {"http", "https"}:
        msg = "Invalid Azure account endpoint"
        raise ValueError(msg)
    port = endpoint.port or (443 if endpoint.scheme == "https" else 80)
    identity = [
        endpoint.scheme,
        endpoint.hostname.rstrip("."),
        port,
        endpoint.path.rstrip("/"),
        container,
        name,
        digest.hex(),
    ]
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()


def _content_md5(stream: BufferedIOBase) -> bytes:
    return hashlib.file_digest(
        stream, lambda: hashlib.md5(usedforsecurity=False)
    ).digest()


def _matching_copy(entry: Publication, version: _Version) -> os.stat_result | None:
    info = entry.validate_paths()
    if info is None or info.st_size != version.size:
        return None
    try:
        with entry.target.open("rb") as stream:
            digest = _content_md5(stream)
    except FileNotFoundError:
        return None
    return info if digest == version.content_md5 else None


def _unchanged(before: os.stat_result, after: os.stat_result | None) -> bool:
    return (
        after is not None
        and os.path.samestat(before, after)
        and before.st_size == after.st_size
        and before.st_ctime_ns == after.st_ctime_ns
        and before.st_mtime_ns == after.st_mtime_ns
    )


def _download(client: "BlobClient", version: _Version, stage: Path) -> None:
    # Hold the file open across SDK calls even if a directory or link is swapped.
    with stage.open("w+b") as output:
        stream = client.download_blob(
            etag=version.etag,
            match_condition=MatchConditions.IfNotModified,
            # The size and Content-MD5 cover the stored, possibly encoded bytes.
            decompress=False,
        )
        for chunk in stream.chunks():
            output.write(chunk)
        output.flush()
        output.seek(0)
        written = os.fstat(output.fileno())
        if (
            written.st_size != version.size
            or _content_md5(output) != version.content_md5
        ):
            msg = "unexpected download size or Content-MD5"
            raise InvalidBlobError(msg)
        _recheck(client, version)
        if not _unchanged(written, os.fstat(output.fileno())):
            msg = "staged file changed during verification"
            raise InvalidBlobError(msg)


def download(
    client: "BlobClient", url: str, container: str, name: str, directory: str | None
) -> Path:
    version = _inspect(client)
    key = _cache_key(url, container, name, version.content_md5)
    # Keep the original filename for readers that infer formats or archive
    # members from it. The directory still identifies the full blob version.
    filename = name.rsplit("/", 1)[-1]
    entry = Publication(_cache_root(directory), f"{key}/{filename}")
    matched = _matching_copy(entry, version)
    if matched is not None:
        _recheck(client, version)
        if _unchanged(matched, entry.validate_paths()):
            return entry.target

    with entry.staging_path() as stage:
        _download(client, version, stage)
    return entry.target

"""Single-file Azure replacement with one check for a lost commit response."""

import hashlib
import os
import stat
from contextlib import suppress
from http import HTTPStatus
from typing import TYPE_CHECKING
from uuid import uuid4

from azure.core.exceptions import DecodeError, ServiceResponseError
from azure.storage.blob import BlobBlock, BlobType, ContentSettings

from cfc_dagster_utils.storage._azure_download import InvalidBlobError

if TYPE_CHECKING:
    from pathlib import Path

    from azure.storage.blob import BlobClient


class UnconfirmedCommitError(Exception):
    """A safe reason for a failed commit confirmation."""


# Well below the SDK's default single-PUT limit for dagster-azure clients.
_BLOCK_SIZE = 4 * 1024 * 1024


def _confirm(client: "BlobClient", size: int, digest: bytes) -> None:
    reason = "property lookup failed"
    with suppress(Exception):
        properties = client.get_blob_properties(retry_total=0)
        remote_size = getattr(properties, "size", None)
        settings = getattr(properties, "content_settings", None)
        remote_digest = getattr(settings, "content_md5", None)
        if type(remote_size) is not int or remote_size != size:
            reason = "missing or mismatched blob size"
        elif (
            not isinstance(remote_digest, (bytes, bytearray)) or remote_digest != digest
        ):
            reason = "missing or mismatched whole-blob Content-MD5"
        else:
            return
    raise UnconfirmedCommitError(reason)


def upload(client: "BlobClient", path: "Path") -> None:
    if not stat.S_ISREG(path.stat().st_mode):
        msg = "Expected a regular file"
        raise ValueError(msg)

    digest = hashlib.md5(usedforsecurity=False)
    blocks: list[BlobBlock] = []
    with path.open("rb") as stream:
        original = os.fstat(stream.fileno())
        data = stream.read(_BLOCK_SIZE)
        if original.st_size <= _BLOCK_SIZE:
            digest.update(data)
        else:
            # Stage explicitly so a lost block response cannot be mistaken for
            # a lost commit response. Only these blocks enter the replacement.
            while data:
                digest.update(data)
                block_id = uuid4().hex
                client.stage_block(block_id=block_id, data=data, retry_total=0)
                blocks.append(BlobBlock(block_id))
                data = stream.read(_BLOCK_SIZE)
        current = os.fstat(stream.fileno())
        if (
            stream.tell() != original.st_size
            or current.st_size != original.st_size
            or current.st_mtime_ns != original.st_mtime_ns
        ):
            msg = "source changed during upload"
            raise InvalidBlobError(msg)

    settings = ContentSettings(content_md5=bytearray(digest.digest()))
    try:
        if blocks:
            client.commit_block_list(blocks, content_settings=settings, retry_total=0)
        else:
            client.upload_blob(
                data=data,
                blob_type=BlobType.BLOCKBLOB,
                overwrite=True,
                content_settings=settings,
                retry_total=0,
            )
    except (
        ServiceResponseError,
        TimeoutError,
        ConnectionResetError,
        DecodeError,
    ) as error:
        # A malformed error body does not invalidate a definite HTTP rejection.
        if (
            isinstance(error, DecodeError)
            and error.status_code is not None
            and error.status_code >= HTTPStatus.BAD_REQUEST
        ):
            raise
        _confirm(client, original.st_size, digest.digest())

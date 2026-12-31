"""Worker-local acquisition and staging for managed I/O."""

import os
from collections.abc import Mapping
from contextlib import AbstractContextManager
from functools import singledispatch
from hashlib import file_digest
from pathlib import Path

from cfc_dagster_utils.exceptions import FileIntegrityError
from cfc_dagster_utils.storage import LocalFileStorageResource


@singledispatch
def local_path(storage: object, _relative_path: str) -> Path:
    msg = f"Unsupported file storage resource {type(storage).__name__}"
    raise ValueError(msg)


@local_path.register
def _local_original(storage: LocalFileStorageResource, relative_path: str) -> Path:
    return storage.resolve_path(relative_path)


def acquire_path(
    storage: object, relative_path: str, metadata: Mapping[str, object]
) -> Path:
    """Require read access even when the caller specifies no integrity checks."""
    path = local_path(storage, relative_path)
    with path.open("rb") as stream:
        if "expected_size_bytes" in metadata:
            size = os.fstat(stream.fileno()).st_size
            expected = metadata["expected_size_bytes"]
            if type(expected) is not int or size != expected:
                msg = f"File size differs from expected_size_bytes (got {size} bytes)"
                raise FileIntegrityError(msg)
        if "expected_sha256" in metadata:
            digest = metadata["expected_sha256"]
            if (
                not isinstance(digest, str)
                or file_digest(stream, "sha256").hexdigest() != digest.lower()
            ):
                msg = "File checksum differs from expected_sha256"
                raise FileIntegrityError(msg)
    return path


@singledispatch
def stage_file(storage: object, _relative_path: str) -> AbstractContextManager[Path]:
    """Stage one candidate and commit it only after a successful write."""
    msg = f"Unsupported file storage resource {type(storage).__name__}"
    raise ValueError(msg)


@stage_file.register
def _stage_local(
    storage: LocalFileStorageResource, relative_path: str
) -> AbstractContextManager[Path]:
    return storage.atomic_write(relative_path)

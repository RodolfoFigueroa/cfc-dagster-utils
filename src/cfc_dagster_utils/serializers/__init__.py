"""Structural interface for local file encoders and decoders."""

from pathlib import Path
from typing import Protocol, TypeVar

WriteT_contra = TypeVar("WriteT_contra", contravariant=True)
ReadT_co = TypeVar("ReadT_co", covariant=True)


class FileSerializer(Protocol[WriteT_contra, ReadT_co]):
    """Operate on a single local file independently of storage and Dagster."""

    @property
    def default_extension(self) -> str:
        """Filename extension, including its leading dot."""
        ...

    def read(self, path: Path) -> ReadT_co:
        """Decode a local file."""
        ...

    def write(self, value: WriteT_contra, path: Path) -> None:
        """Encode and validate the local candidate, raising on failure."""
        ...

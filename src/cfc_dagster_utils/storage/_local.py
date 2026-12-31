from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from cfc_dagster_utils._optional import raise_optional_dependency_error
from cfc_dagster_utils.storage._publication import Publication

try:
    import dagster as dg
except ModuleNotFoundError as error:
    raise_optional_dependency_error(
        error, import_name="dagster", dependency_name="dagster", extra="dagster"
    )


_MAX_FILE_MODE = 0o777


def _local_error(
    error: OSError | ValueError, operation: str, location: str | Path
) -> OSError | ValueError:
    name = str(location).partition("?")[0]
    if "://" in name:
        name = "<URL>"
    reason = error.strerror if isinstance(error, OSError) else None
    message = f"Local storage failed to {operation} {name!r}: {reason or error}"
    return type(error)(message)


class LocalFileStorageResource(dg.ConfigurableResource):
    """Access one directory. Apply file_mode to new and replaced files only."""

    root_directory: str
    file_mode: int = 0o600

    def __init__(self, *, root_directory: str | Path, file_mode: int = 0o600) -> None:
        root = (
            str(root_directory) if isinstance(root_directory, Path) else root_directory
        )
        if not isinstance(root, str) or not root.strip() or "\x00" in root:
            msg = "root_directory must be a nonempty directory path"
            raise ValueError(msg)
        if type(file_mode) is not int or not 0 <= file_mode <= _MAX_FILE_MODE:
            msg = "file_mode must be an integer between 0o000 and 0o777"
            raise ValueError(msg)
        super().__init__(root_directory=root, file_mode=file_mode)

    def resolve_path(self, relative_path: str | Path) -> Path:
        """Locate an original file without requiring or creating it."""
        try:
            publication = Publication(
                Path(self.root_directory).absolute(), relative_path
            )
            publication.validate_paths()
        except (OSError, ValueError) as error:
            raise _local_error(error, "resolve", relative_path) from None
        return publication.target

    @contextmanager
    def atomic_write(self, relative_path: str | Path) -> Iterator[Path]:
        """Yield a sibling staging path. Publish on success and discard on error.

        The application must serialize writers to the same destination.
        """
        operation = "stage"
        try:
            publication = Publication(
                Path(self.root_directory).absolute(), relative_path
            )
            with publication.staging_path(file_mode=self.file_mode) as candidate:
                operation = None
                yield candidate
                operation = "replace"
        except (OSError, ValueError) as error:
            if operation is None:
                # Preserve exceptions from the caller, including serializer errors.
                raise
            raise _local_error(error, operation, relative_path) from None

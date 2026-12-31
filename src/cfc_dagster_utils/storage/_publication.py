import os
import stat
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from uuid import uuid4

from cfc_dagster_utils.storage._paths import validate_relative_path


def _discard_stage(path: Path, directory: int | None, original: os.stat_result) -> None:
    with suppress(FileNotFoundError):
        current = os.stat(path, dir_fd=directory, follow_symlinks=False)
        if os.path.samestat(original, current):
            os.unlink(path, dir_fd=directory)


class Publication:
    """Validate a local file location and publish a complete sibling file."""

    def __init__(self, root: Path, destination: str | Path) -> None:
        validate_relative_path(destination)
        self.root = root
        self.target = root / destination

    def validate_paths(self) -> os.stat_result | None:
        current = self.root
        try:
            for part in self.target.relative_to(current).parts:
                if not stat.S_ISDIR(current.lstat().st_mode):
                    msg = "Unsafe destination parent"
                    raise ValueError(msg)
                current /= part
            info = current.lstat()
        except FileNotFoundError:
            return None
        if not stat.S_ISREG(info.st_mode):
            msg = "Destination must be a regular file"
            raise ValueError(msg)
        return info

    @contextmanager
    def staging_path(self, *, file_mode: int | None = None) -> Iterator[Path]:
        self.validate_paths()
        parent = self.target.parent
        parent.mkdir(parents=True, exist_ok=True)
        stage = parent / f".{uuid4()}.stage"
        with ExitStack() as stack:
            # Pin the directory for cleanup even if a parent is renamed mid-write.
            directory = None
            if os.open in os.supports_dir_fd:
                directory = os.open(
                    parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
                )
                stack.callback(os.close, directory)
            source = stage if directory is None else Path(stage.name)
            destination = self.target if directory is None else Path(self.target.name)
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            fd = os.open(source, flags, 0o600, dir_fd=directory)
            with os.fdopen(fd, "wb"):
                original = os.fstat(fd)
                stack.callback(_discard_stage, source, directory, original)
                yield stage
                self.validate_paths()
                if not os.path.samestat(original, stage.lstat()):
                    msg = "Temporary file changed"
                    raise ValueError(msg)
                if file_mode is not None:
                    # Keep incomplete candidates private. Where supported, set
                    # permissions on the original open file even if paths change.
                    if hasattr(os, "fchmod"):
                        os.fchmod(fd, file_mode)
                    else:
                        stage.chmod(file_mode)
            os.replace(source, destination, src_dir_fd=directory, dst_dir_fd=directory)

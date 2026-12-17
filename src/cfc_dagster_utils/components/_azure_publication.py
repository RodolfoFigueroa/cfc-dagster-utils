import hashlib
import os
import stat
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4


def _discard_stage(path: Path, directory: int | None, original: os.stat_result) -> None:
    with suppress(FileNotFoundError):
        current = os.stat(path, dir_fd=directory, follow_symlinks=False)
        if os.path.samestat(original, current):
            os.unlink(path, dir_fd=directory)


class Publication:
    def __init__(self, root: Path, destination: str) -> None:
        self.root = root
        self.target = root / destination

    def validate_paths(self) -> os.stat_result | None:
        current = self.root
        parts = self.target.relative_to(current).parts
        if ".." in parts:
            msg = "Invalid destination"
            raise ValueError(msg)
        try:
            for part in parts:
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

    def matches(self, size: int, content_md5: bytes) -> bool:
        info = self.validate_paths()
        if info is None or info.st_size != size:
            return False
        with self.target.open("rb") as stream:
            digest = hashlib.file_digest(
                stream, lambda: hashlib.md5(usedforsecurity=False)
            )
        return digest.digest() == content_md5

    @contextmanager
    def staging(self) -> Iterator[BinaryIO]:
        self.validate_paths()
        parent = self.target.parent
        parent.mkdir(parents=True, exist_ok=True)
        stage = parent / f".{uuid4()}.stage"
        with ExitStack() as stack:
            # Pin the directory for cleanup even if a parent is renamed mid-transfer.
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
            with os.fdopen(fd, "wb") as output:
                original = os.fstat(fd)
                stack.callback(_discard_stage, source, directory, original)
                yield output
            self.validate_paths()
            if not os.path.samestat(original, stage.lstat()):
                msg = "Temporary file changed"
                raise ValueError(msg)
            os.replace(source, destination, src_dir_fd=directory, dst_dir_fd=directory)


def case_sensitive(path: Path) -> bool:
    while not path.exists() and path.parent != path:
        path = path.parent
    for parent in (path, *path.parents):
        alternate = parent.with_name(parent.name.swapcase()) if parent.name else parent
        if alternate.name != parent.name:
            return not alternate.exists() or not alternate.samefile(parent)
    return False
